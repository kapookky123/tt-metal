# SDPA optimization learnings — checkpoint

**Purpose.** Capture, in source-verified form, the kernel-level performance optimizations present in
the human-written production TTNN SDPA (flash-attention **prefill**) that are **absent** from an
AI-generated flash-attention op — prioritized by impact, and generalized into op-agnostic patterns
we will turn into runnable `perf-lab` examples.

**Status:** analysis + independent source verification complete. **34 / 36 claims CONFIRMED** against
code; the 2 defects found were corrected (noted inline). No performance *numbers* yet — impact ranks
are mechanism-based hypotheses to be measured by the `perf-lab` flow.

---

## Sources compared

| Side | Location | Notes |
|------|----------|-------|
| AI-generated | `ttnn/ttnn/operations/scaled_dot_product_attention/` on branch `2026_07_10_1401_run1_flash_attention` | pure-Python `ttnn.ProgramDescriptor` + 3 kernels (reader/compute/writer). Fully read. |
| Human production | `ttnn/cpp/ttnn/operations/transformer/sdpa/device/` on `main` | interleaved **prefill** path only (non-ring / non-joint / non-sparse / non-paged) — the path the AI op targets. |
| Helper library | `ttnn/cpp/ttnn/kernel_lib/` (working tree) | behavior of the AI op's `matmul_block` / `reduce` / `eltwise_chain` calls verified from source, not assumed. |

Line references below are to the files as they exist in those trees at checkpoint time.

### Verification method
Two independent fact-checking passes (data-movement/host + compute) re-derived evidence from source
rather than trusting the analysis prose. Each claim received a verdict
(CONFIRMED / WRONG / OVERSTATED / PARTIAL / UNVERIFIABLE). Results:
- Data-movement: 19/20 CONFIRMED. Defect: the "chunk collapses to 1×1 for head_dim ≥ 256"
  quantification was wrong — corrected below (#2).
- Compute: 15/16 CONFIRMED. Defect: labeling the AI SUM reduce "GMPOOL" was imprecise (it is
  matmul-lowered, still FPU) — corrected below (#3 / reduce note). All highest-stakes claims
  (matmul subblock arg order; FPU-not-SFPU) CONFIRMED.

---

## What the AI op ALREADY does well (do NOT chase these)

All verified present:
- **Causal load-skip** — reader + compute both cap the KV loop at the diagonal block
  (`reader.cpp:200-206`, `compute.cpp:115-121`). ~½ KV work under causal.
- **Global-Q flat work distribution** — `num_q_blocks = B·H_q·q_blocks_per_bh`, contiguous per-core
  split (`program_descriptor.py:178, 189-196`); same parallel axis as the human's `total_q_chunks`.
- **Scale applied once to Q** (`compute.cpp:106-110`).
- **In-DST K accumulation**, single K-block for both matmuls (`compute.cpp:93,140,293`).
- **Retain Q across the KV loop** (`InputPolicy::WaitAndRetainOnLastBlock`, `compute.cpp:138`).
- **On-device causal mask generation** (no DRAM mask read for causal), **GQA head addressing**
  (`h_kv = h_q/gqa_factor`), whole-tile contiguous reads, reader-NoC0 / writer-NoC1 split.
- **Reduction runs on the FPU** (not SFPU) — same engine class as the human path (see reduce note).

---

## Prioritized gap list (SDPA-specific, verified)

### TIER 1 — HIGH impact

**1. K/V store-and-forward across cores (redundant-DRAM-read elimination)**  ⭐ headline
- **Human:** for non-causal / non-chunked / non-sliding cases (gate `if (!is_causal && !is_chunked
  && !has_sliding_window)`, `sdpa_program_factory.cpp:818`), one *injector* core reads each K/V head
  from DRAM **once** and forwards it NoC-to-NoC down a per-head core chain (3 semaphores
  sender/receiver/valid; mid-chain cores re-forward, `reader_interleaved.cpp:390-514`). Upgrades to a
  single **linked row-multicast** when all chains qualify — same physical row, no obstructing core in
  the rectangle, uniform q-count (`program_factory.cpp:1116-1207`, mcast `reader:476-502`).
- **AI:** `semaphores=[]` (`program_descriptor.py:356`). Every Q-block core independently re-reads
  **all** of K/V from DRAM (`reader.cpp:218-247`). `mcast_pipe` explicitly rejected in `op_design.md:126`.
- **Why:** redundant K/V DRAM traffic scales with Q-chunks-per-head and (GQA) `gqa_factor` — an order
  of magnitude for long sequences. Prefill is DRAM-bandwidth-bound → the single biggest win.

**2. Matmul output-subblock sizing (SRC-register operand reuse)**
- **Human:** `determine_largest_subblock_size` picks the largest output subblock fitting the DST
  budget (`dst_size = fp32_dest_acc_en ? 4 : 8`) for each matmul (`program_factory.cpp:366-370,421-422`,
  `sdpa_subblock_utils.hpp:15-47`); work-chunk size is config-driven (default 32,
  `program_factory.cpp:183-186`).
- **AI:** `MatmulBlockShape::of(q_cnt, kv_cnt, 1, 1, Dt, 1)` (QK) and `of(q_cnt, Dt, 1, 1, kv_cnt, 1)`
  (PV) → **1×1 output subblocks, always, regardless of shape** (`compute.cpp:140,293`). Arg order
  verified: `of(in0_num_subblocks, in1_num_subblocks, out_subblock_h, out_subblock_w, in0_block_k,
  num_k_blocks)` (`matmul_block_helpers.hpp:157-166`) — the two `1`s ARE `sb_h`/`sb_w`.
- **Why it matters (mechanism — corrected):** the dominant lever is **SRC-register operand reuse**
  inside each block-matmul call, NOT per-tile `tile_regs` handshake amortization (my first draft's
  framing). Within one `ckernel::matmul_block` (`reuse_a = ct_dim ≥ rt_dim`,
  `llk_unpack_AB_matmul.h:46,322`), a **wide** output subblock (`out_subblock_w`) loads one A row-tile
  into SRC **once** and reuses it across all `sb_w` B column-tiles; a **tall** subblock
  (`out_subblock_h`) reuses one B tile across `sb_h` A rows. A `1×1` subblock reuses nothing — every
  output tile re-loads both operands into SRC. So the human's largest-DST-fitting subblock amortizes
  the SRC operand load over the whole block, while the AI's fixed `1×1` re-fetches operands per tile.
  Isolated on-device (Blackhole, single-K-tile matmul, sharded L1) in the `matmul_output_subblock`
  perf-lab example: an 8-tile subblock is **~1.46×** the `1×1` baseline (a 4-tile `2×2` is 1.40×), the
  win governed by subblock *size* with wide/tall symmetric. NOTE: an earlier draft attributed this to
  MATH↔PACK handshake amortization + DEST double-buffering measured via a raw `matmul_tiles` loop —
  that measurement never exercised block operand reuse and is superseded by the `matmul_block` result.
- **CORRECTION (defect found):** an earlier draft said the L1-budget fitter "collapses chunks to 1×1
  for head_dim ≥ 256". **Wrong.** The fitter (`MAX_CHUNK=4`, `program_descriptor.py:44,134-174`) keeps
  chunk C=4 (bf16) / C=3 (fp32) at D=256 and only reaches the C=1 floor near **D=1024**; the `D>=256`
  code comment refers to the *un-mitigated* footprint. The always-1×1 **output subblock** (independent
  of chunk size) is the real, confirmed defect.

**3. Packer-L1-accumulation for the running-output update**
- **Human:** `mul_block_bcast_cols<...,pack_accumulate=true>` uses `llk_pack_reconfig_l1_acc(1)` to add
  `prev_out · correction` **directly onto the output tiles in L1** via the PACK engine — no read-back
  into DST (`compute_common.hpp:1863-1864`, impl `424,446-450`).
- **AI:** O-update is `eltwise_chain(o_run·corr) → DestReuseBinary(+pv) → pack o_new` **then an explicit
  `copy(o_new → o_run)`** every K-block (`compute.cpp:297-324`) — a full DST round-trip **plus** a real
  data copy (`copy` = `CopyTile→PackTile`, `eltwise_convenience.hpp:180-182`), over the widest tensor
  (`q·D`), every block.

### TIER 2 — MEDIUM-HIGH impact

**4. Fused streaming running-reduction (fewer passes, swap-not-copy, deferred reduce)**
- **Human:** (a) fuses the block row-max reduce with the eltwise-max against the running max in one
  `reduce_c` call (`do_eltwise_max`, `compute_common.hpp:1800-1801`); (b) fuses sub+exp+partial-row-sum
  in one pass — the running sum is built during the exp pass via packer L1-acc
  (`sub_exp_block_bcast_cols_inplace`, `1813`, impl `344-358`); (c) **defers the cross-column reduce
  out of the K-loop** (one `matmul_reduce` after the loop, `1878`); (d) ping-pongs running max/sum/out
  by `std::swap` — **no copy** (`1868-1870`).
- **AI:** each is a separate pass — `reduce<MAX>` then a separate `binary_sfpu<BinaryMax>`; `exp` then a
  separate `reduce<SUM>` **every block**; and a 3× explicit `copy` commit (m/l/o) each block
  (`compute.cpp:161-238, 322-329`). ~2× the DST acquire/release passes per K-block + per-block copies.

**5. Zigzag load balancing for skewed (causal) work**
- **Human:** `use_zigzag_balancing = is_causal` (`program_factory.cpp:478`); under causal with even
  chunk count, work is handed out in **paired light+heavy chunks** (`346-359`) so each core's summed KV
  work is ~equal. Same remap applied in reader/writer/compute (`reader:295-296`, `writer:150-151`,
  `sdpa.cpp:195,273`; logic in `q_chunk_remapping.hpp`).
- **AI:** plain contiguous Q-block assignment. With causal skip, low-index Q-blocks are cheap and
  high-index expensive → the last cores carry ~2× the work and set the critical path. Causal-only gap.

### TIER 3 — MEDIUM / lower

**6. Hoist invariant operand generation (precompute-once mask palette)**
- **Human:** a 1–4 tile mask *palette* generated **once** in the writer and left permanently fronted
  (`writer_interleaved.cpp:100-109`, `dataflow_common.hpp:627-653`, count `program_factory.cpp:80-91`);
  only the diagonal tile is stamped, below-diagonal blocks get **no** mask op; zero DRAM mask traffic
  for causal.
- **AI:** regenerates a full `[q×kv]` mask block **byte-by-byte** (1024-element scalar loops per tile,
  `reader.cpp:50-70`) for **every** (Q,KV) block on **every** core, and does a mask-**add** even for
  all-valid below-diagonal blocks (adds an all-zero tile, `compute.cpp:143-158`).

**7. Sub-block read/write overlap** — human interleaves Q reads per subblock (`use_q_subblock_push`,
`reader:207,581-596`), tunes outstanding reads via `barrier_threshold`
(`dataflow_common.hpp:20-23`), and drains output per row-group (`dataflow_common.hpp:1597-1641`).
AI reads whole Q up front, one barrier per block, drains per whole Q-block. Mostly covered by the
existing `double_buffer` perf-lab example — treat as an extension, not a new build.

**8. Micro / niche (LOW):** no-clamp approx exp + packer-ReLU-zero (`compute_common.hpp:301-302`) vs AI
default exact `Exp<>`; first-column-only reciprocal via `VectorMode::C` (`267,246-248`) vs AI full-tile
`Recip`; transpose-on-read via stride swap (`dataflow_common.hpp:160-161`); MLA V-as-K-subslice
(`skip_src_cols`, `reader:218`). Model-specific or second-order.

### Reduce-engine note (correction carried from an earlier draft)
The AI's `ckl::reduce<SUM,REDUCE_ROW>` compiles to `reduce_tile`; for bf16/fp32
`is_sfpu_reduce_path()` is **false** unless the format is Int32 (`reduce_helpers_common.hpp:22-24`), so
it runs on the **FPU**, not the SFPU. The human final row-sum (`matmul_reduce`) is **also** FPU
(`compute_common.hpp:1878,1084`). **There is no FPU-vs-SFPU gap.** (Mechanism nuance: the AI SUM path
is matmul-lowered via `reduce_swaps_operands`, MAX is GMPOOL — both FPU.) The only genuine reduction
difference is the *deferred + fused partial-sum* in gap #4.

---

## Generalized patterns → perf-lab examples (op-agnostic)

Each gap abstracted so a future optimizer matches it by **symptom**, not by recognizing SDPA. Examples
must use a neutral carrier workload and name no production op (perf-lab hard rule).

| # | Generic pattern | Symptom it matches | A/B | Tier | New vs extend |
|---|-----------------|--------------------|-----|------|----------------|
| 1 | **Cross-core input reuse** ("read once, share many") | read-redundancy > 1; same input re-read from DRAM by N cores; DRAM-bound | each-core-DRAM-read vs read-once + row/2D multicast | T3 | **BUILT** (`shared_input_reuse`; crossover 0.80× → 1.19× as cores 4→100 on BH) |
| 2 | **Matmul output-subblock sizing** (SRC operand reuse) | `matmul_block` with `out_subblock=1×1`; operands re-loaded into SRC per output tile | 1×1 (no reuse) vs wide 1×N (reuse A) / tall N×1 (reuse B) / largest-DST-fitting subblock | T2 | **BUILT** (`matmul_output_subblock`; ~1.46× @ 8-tile subblock on BH) |
| 3 | **Accumulate-onto-L1 with the packer** | accumulation loop with per-iter DST round-trip + copy | copy/add/copy-through-DST vs `pack` + `acc_to_l1` | T2 | **BUILT** (`pack_l1_accumulate`; 2.28× on BH) |
| 4 | **Fused streaming running-reduction** (3 levers: fuse reduce+combine; swap-not-copy; defer final reduce) | accumulation loop with separate reduce/combine passes + per-iter copies + full reduce every iter | unfused/copy/per-iter-reduce vs fused/swap/deferred | T2/T3 | new (family: `compute_fusion`) |
| 5 | **Load balancing for skewed work** | variable/monotonic per-unit cost + contiguous `split_work_to_cores` | contiguous vs paired/zigzag assignment; measure max-core time | T2 | new (work-distribution) |
| 6 | **Hoist invariant operand generation** (precompute-once palette) | per-iteration scalar regeneration of an index-determined (data-independent) operand; adding an all-zero operand | regenerate-per-iter vs generate-once-and-index (+ skip no-op) | T3 | new |

Pairs with the perf-signal skills: `/dram-bytes-per-tile` measures #1's redundancy; `/core-occupancy`
measures #5's imbalance.

### Build order
1 → 2 → 3 → 4 → 5 → 6. (Tier-1 first: biggest and cleanest to isolate. #4 is a 3-lever cluster; #5
needs a multi-core harness; #6 is small.)

---

## Caveats for the build phase
- **No numbers yet.** Impact ranks are mechanism hypotheses; perf-lab produces the measured `ns` deltas.
- **Dead-code warning:** the human's fused single-SFPU correction helper (`correction_block` /
  `fused_max_sub_exp_add_tile`, `compute_common.hpp:676-744`) **exists but has no caller anywhere in the
  tree** — including the streaming v2 path. Do not cite it as production precedent when building #4;
  the live standard path uses the `reduce_c` + `sub_exp_block` fusions instead.
- **Keep artifacts clean:** examples must be self-contained reconstructions with a neutral carrier
  workload — no attention/Q/K/V/softmax vocabulary, no file paths to production ops.
