# shared_input_reuse — read once, share many (DRAM-read amortization via multicast)

**Difficulty:** ⭐⭐⭐ T3  ·  **Concept(s):** redundant-DRAM-read elimination via NoC multicast + semaphore handshake
**First profiled on:** `bh-qb-11-special-dnijemcevic-for-reservation-42432` · BH · Blackhole · 2026-07-10

> Reading order: [`../master.md`](../master.md) → **this file** → run the CLI, and read the code only if you need to.

## The problem
A grid of worker cores all need the **same** input block `X` to do their work (the reader line of a
multicast, grid-filling copies, or — in attention — the K/V block that every query core consumes). The
obvious way is to let each core read `X` from DRAM itself. With `N` cores that is `N × X` of DRAM read
traffic for one block's worth of unique data — the same bytes fetched `N` times. When enough cores do
this at once, the DRAM interface saturates and every core's read slows down.

## What this isolates — and how
- **Concept:** how the cores obtain a shared input — each reads it from DRAM, vs. one core reads it once
  and NoC-multicasts it to the rest.
- **Isolation setup:** *DRAM-read / NoC-contention* row of the rule — compute is trivial (each worker
  just writes its copy of `X` to its own DRAM output slice), the input is DRAM interleaved, and the
  variable is the core count. So the measured delta is the read strategy.
- **Why it's kernel-level:** whether to re-read from DRAM per core or read-once-and-broadcast is a
  dataflow-kernel decision (multicast + a two-semaphore handshake), not a model choice.

## The methods being compared
| Variant | What it does | Why it should differ |
|---|---|---|
| `per_core_dram` *(baseline)* | every worker core reads `X` from DRAM itself | `N × X` DRAM traffic; contends for the DRAM interface at scale |
| `mcast` | one dedicated sender core reads `X` once, then `noc_async_write_multicast`es it to the whole worker rectangle (receivers signal ready via a semaphore; sender broadcasts the data then a `valid` flag) | DRAM sees `X` once; the copies travel core-to-core over the NoC |

The sender sits at `(0,0)`, outside the worker rectangle (cols 1.., rows 0..), so the multicast target
is a clean rectangle. The sender produces no output slice.

## CLI — measure your own shapes/params
```bash
python -m ttnn.operations.examples.shared_input_reuse [--cores 4,20,50,100] [--tiles 32] [--trials 10]
```

| Flag | Type | Default | Meaning |
|---|---|---|---|
| `--cores` | csv | `4,20,50,100` | worker-core counts to sweep (tiled into 2D rectangles) |
| `--tiles` | int | 32 | tiles in the shared block `X` |
| `--trials` | int | 10 | profiled rounds; report shows median |

## Measured result
*Illustrative — see the **First profiled on** stamp; re-run the CLI for your box.* `X` = 32 tiles.

```
shared_input_reuse  box=bh-qb-11…  arch=Blackhole  T=32 tiles
  cores | per_core_dram ns | mcast ns | mcast vs dram
      4 |          4690    |   5860   | 0.80x   (DRAM not saturated -> mcast handshake loses)
     20 |         12653    |  12908   | 0.98x   (breakeven)
     50 |         27127    |  23919   | 1.13x
    100 |         49853    |  41717   | 1.20x   (DRAM-bound -> read-once + broadcast wins)
```

**Reading of the result:** there is a **crossover**. At low core count the per-core DRAM read is
*faster* — DRAM is not saturated, so amortizing the reads buys nothing, while the multicast's
read-then-broadcast critical path and semaphore handshake add latency (mcast is 0.80× at 4 cores).
As more cores hammer DRAM for the same bytes the workload becomes bandwidth-bound; reading `X` once and
broadcasting it then replaces `N−1` DRAM reads with a single NoC fan-out, and mcast pulls ahead —
0.98× at 20, 1.13× at 50, 1.20× at 100, still climbing. The lesson is not "sharing always wins" but
"share a re-read input **once you are DRAM-bound**" — the full-grid regime of, e.g., an attention K/V
block consumed by many query cores. (Two further levers, not isolated here: overlapping the sender's
DRAM read with its broadcast, and reusing the block across many rounds — both push the crossover left.)

## Run the predefined sweep (regenerates `report.md`)
```bash
scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/examples/test_shared_input_reuse.py::test_shared_input_reuse_device_perf
```
Correctness (both variants leave N identical copies of X):
```bash
scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/examples/test_shared_input_reuse.py::test_shared_input_reuse_correctness
```
