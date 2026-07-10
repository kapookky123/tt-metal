# matmul_output_subblock — filling the DEST accumulator in a tiled matmul

**Difficulty:** ⭐⭐ T2  ·  **Concept(s):** matmul output-subblock size → per-subblock MATH↔PACK handshake amortization (vs. DEST double-buffering)
**First profiled on:** `bh-qb-11-special-dnijemcevic-for-reservation-42432` · BH · Blackhole · 2026-07-10

> Reading order: [`../master.md`](../master.md) → **this file** → run the CLI, and read the code only if you need to.

## The problem
You wrote a tiled matmul `C = A @ B` the obvious way: for each output tile, acquire the DEST
registers, run the K contraction into DEST, pack the one tile out, release. That is one
`tile_regs_acquire / commit / wait / release` handshake **per output tile** — and that handshake
is a MATH↔PACK synchronization, not free. A blocked matmul can instead compute a whole `sb_h × sb_w`
**output subblock** per handshake, doing the same FMAs but paying the sync far fewer times. How
much does the output-subblock size actually buy, and is bigger always better?

## What this isolates — and how
- **Concept:** the output-subblock size `sb_h × sb_w` — how many output tiles share one DEST
  acquire/commit/wait/release + pack cycle. Same matmul, same FMAs; only the grouping changes.
- **Isolation setup:** *pure compute* row of the rule. A, B and C are all sharded in L1 on a
  **single Tensix core** — there is no DRAM in the fast path — so the measured delta is purely the
  per-subblock DEST-handshake cost that a larger subblock amortizes. The K contraction accumulates
  in a 32-bit DEST (`fp32_dest_acc_en=True`, the correct mode for bf16 with Kt>1), which caps a
  subblock at **4 tiles**; the output is packed row-major (`pack_tile<true>`) so every variant
  produces the identical, correct C.
- **Why it's kernel-level:** the subblock size is a compile-time choice in the compute kernel, not
  a model or input decision.

## The methods being compared
| Variant | What it does | Why it should differ |
|---|---|---|
| `subblock_1x1` *(baseline)* | one output tile per DEST handshake | pays the MATH↔PACK sync once per tile |
| `subblock_1x2`, `subblock_2x1` | 2-tile subblock (half the fp32 DEST) | half the handshakes, and DEST still has room to double-buffer MATH↔PACK |
| `subblock_2x2` | 4-tile subblock (fills the fp32 DEST) | fewest handshakes, but fills DEST → loses MATH↔PACK double-buffering |

A **microbench** (`skip_matmul`, FMAs compiled out) measures the pure handshake scaffolding.

## CLI — measure your own shapes/params
```bash
python -m ttnn.operations.examples.matmul_output_subblock [--mt 16] [--nt 16] [--kt-sweep 1,2,4,8] [--iters 50] [--trials 10]
```

| Flag | Type | Default | Meaning |
|---|---|---|---|
| `--mt` / `--nt` | int | 16 | output size in tiles (M, N) |
| `--kt-sweep` | csv | `1,2,4,8` | contraction depths Kt to sweep (FMAs per handshake ≈ Kt) |
| `--iters` | int | 50 | in-kernel repeat (steady-state) |
| `--trials` | int | 10 | profiled rounds; report shows median |

## Measured result
*Illustrative — see the **First profiled on** stamp; re-run the CLI for your box.* Each cell is
ns/op and (× vs 1×1). fp32 DEST holds 4 tiles.

```
matmul_output_subblock  box=bh-qb-11…  arch=Blackhole  cores=1  single-core sharded-L1  M=16t N=16t  iters=50
  Kt |    1x1    |    1x2    |    2x1    |    2x2
   1 | 1.00x     | 1.28x     | 1.28x     | 1.39x
   2 | 1.00x     | 1.08x     | 1.08x     | 0.84x   <- 2x2 fills DEST and LOSES; half-DEST 1x2/2x1 win
   4 | 1.00x     | 1.04x     | 1.04x     | 1.06x
   8 | 1.00x     | 1.02x     | 1.02x     | 1.03x
  microbench (no FMA) | 1.33x | 1.32x | 1.58x     <- pure handshake amortization, monotonic
```

**Reading of the result:** grouping output tiles per DEST handshake amortizes the MATH↔PACK sync —
with the FMAs removed it is monotonic and worth up to **1.58×**. But in a real matmul the win is
**bounded and shape-dependent**: the handshake is only a slice of the total, so once there is real
FMA work per handshake the payoff shrinks, and a subblock that *fills* the fp32 DEST (`2x2` = 4
tiles) can lose the MATH↔PACK double-buffering and fall **behind** a half-DEST subblock — at Kt=2,
`2x2` is 0.84× (slower than 1×1) while `1x2`/`2x1` are 1.08×. By Kt≥4 the matmul is FMA-bound and
the subblock choice barely moves the number. The lesson: fill *most* of the accumulator, but
leaving a little headroom for MATH↔PACK overlap can beat filling it completely — and the whole
lever only matters when the contraction is short (small Kt), which is exactly the regime of
attention-style score/context matmuls.

## Run the predefined sweep (regenerates `report.md`)
```bash
scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/examples/test_matmul_output_subblock.py::test_matmul_output_subblock_device_perf
```
Correctness (every variant computes the identical C):
```bash
scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/examples/test_matmul_output_subblock.py::test_matmul_output_subblock_correctness
```
