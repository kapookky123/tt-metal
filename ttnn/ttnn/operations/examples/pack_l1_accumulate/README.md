# pack_l1_accumulate — accumulating a running buffer with the packer

**Difficulty:** ⭐⭐ T2  ·  **Concept(s):** packer L1-accumulation vs. read-modify-write through DEST, in an accumulation loop
**First profiled on:** `bh-qb-11-special-dnijemcevic-for-reservation-42432` · BH · Blackhole · 2026-07-10

> Reading order: [`../master.md`](../master.md) → **this file** → run the CLI, and read the code only if you need to.

## The problem
Many kernels build a **running buffer** by folding a stream of results onto it — `acc += X[b]` for
`b = 0..B-1` (a running sum, a flash-attention output rescale-and-accumulate, a reduction tree). The
buffer lives in **L1**, not a DEST register: a real accumulation loop uses DEST for other per-step
work (a matmul that produces the block, an exp, a reduce), so you can't camp the running value in
DEST across steps — it must round-trip. The obvious way is read-modify-write: unpack the running
buffer, add the new block on the math engine, pack the result back. That routes the running value
through the unpacker **and** the math engine on **every** step (here expressed with the
`eltwise_chain` helper — `ckl::add<cb_out, cb_in, cb_out>` — one self-contained L1→DEST→L1 step per
block). The Tensix packer can instead do the accumulate itself: pack the new block with
L1-accumulation on, and the packer reads the resident tile, adds, and writes it back — the running
value never touches the unpacker or the math add.

## What this isolates — and how
- **Concept:** the accumulate mechanism inside the loop — the L1↔DEST↔L1 round-trip vs. the
  packer's L1-accumulation (`pack_reconfig_l1_acc(1)`), with the accumulator resident in L1 both ways.
- **Isolation setup:** *pure compute* row of the rule. The input blocks and the accumulator are all
  sharded in L1 on a **single Tensix core** — no DRAM in the fast path — and both variants stream the
  resident input block-by-block, so the measured delta is purely the per-step cost of routing the
  running value through unpack+math versus letting the packer accumulate in place. Accumulation is in
  **fp32** for both variants, so the output is the identical, correct sum.
- **Why it's kernel-level:** the choice of pack-with-L1-acc vs. an explicit add is entirely the
  compute-kernel author's.

## The methods being compared
| Variant | What it does | Why it should differ |
|---|---|---|
| `rmw` *(baseline)* | `ckl::add<cb_out, cb_in, cb_out>` — the `eltwise_chain` helper's L1→DEST→L1 round-trip, one self-contained step per block | unpacks the running buffer **and** the new block into DEST, adds on the math engine, packs back — acquiring/releasing DEST every step (nothing retained in DEST) |
| `pack_l1_acc` | copy `X[b]` into DEST, then `pack_tile<true>` with `pack_reconfig_l1_acc(1)` onto `acc` | the packer reads `acc` in L1, adds DEST, writes back — the running value skips the unpacker + math add |

Both keep `acc` in fp32 and produce the identical running sum; only the combine path differs. The
`rmw` baseline uses a **helper** (`ckl::add`) in its plain streaming mode precisely because that mode
does the honest round-trip — it holds nothing in DEST between steps. `pack_l1_acc` stays **raw**: no
kernel-lib helper exposes packer L1-accumulation, and it must use `pack_tile<true>` to the tile's
absolute offset in the held reserved region (a sequential `pack_tile` would advance the write pointer
past the running value and not accumulate).

## CLI — measure your own shapes/params
```bash
python -m ttnn.operations.examples.pack_l1_accumulate [--blocks 64] [--tiles-per-block 4] [--iters 100] [--trials 10]
```

| Flag | Type | Default | Meaning |
|---|---|---|---|
| `--blocks` | int | 64 | accumulation steps (blocks summed) |
| `--tiles-per-block` | int | 4 | tiles per block (≤4 — fp32 DEST capacity) |
| `--iters` | int | 100 | in-kernel repeat (steady-state) |
| `--trials` | int | 10 | profiled rounds; report shows median |

## Measured result
*Illustrative — see the **First profiled on** stamp; re-run the CLI for your box.*

```
pack_l1_accumulate  box=bh-qb-11…  arch=Blackhole  cores=1  single-core sharded-L1  blocks=64  tiles/block=4  iters=100
  method          ns/op        vs rmw
  rmw          1957281.2        (base)
  pack_l1_acc   956795.4         2.05x
```

**Reading of the result:** letting the packer accumulate the running buffer in place is **2.05×**
faster than the L1↔DEST↔L1 round-trip here. `rmw` pays, every step, an unpack of the running buffer,
a math add, and a pack back to L1; `pack_l1_acc` replaces all of that with a single pack that folds
DEST onto the resident tile. The win scales with the number of accumulation steps and shrinks if
there is heavy independent math per step (which hides the unpack/add). This is the mechanism behind
an in-place running-output update in a streaming reduction / online-softmax loop — where the
accumulator lives in L1 (DEST is busy with the per-step work) and must be updated in place.

## Run the predefined sweep (regenerates `report.md`)
```bash
scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/examples/test_pack_l1_accumulate.py::test_pack_l1_accumulate_device_perf
```
Correctness (both variants compute the identical fp32 sum):
```bash
scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/examples/test_pack_l1_accumulate.py::test_pack_l1_accumulate_correctness
```
