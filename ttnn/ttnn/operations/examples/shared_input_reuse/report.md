# shared_input_reuse — device report

- box: `bh-qb-11-special-dnijemcevic-for-reservation-42432`
- arch: Arch.BLACKHOLE
- shared block: T=32 tiles (bf16); placement=single row; rounds=10x5
- metric: DEVICE KERNEL DURATION [ns], median over rounds (±% = pstdev/median)
- takeaway: there is a CROSSOVER. At low core count the per-core DRAM read wins - DRAM is not
  saturated, so amortizing reads buys nothing while the mcast read-then-broadcast critical path
  and semaphore handshake add latency (mcast < 1.0x). Once enough cores hammer DRAM for the same
  bytes it becomes bandwidth-bound, and reading once + NoC-broadcasting to the rest wins, the
  advantage growing with core count. This is the full-grid regime where sharing a re-read input
  (e.g. an attention K/V block reused across many query cores) pays off.

| cores | per_core_dram ns (±%) | mcast ns (±%) | mcast vs dram |
|-------|-----------------------|---------------|---------------|
| 4 | 4692.0 (±0.3) | 5862.1 (±0.1) | 0.80x |
| 20 | 12660.5 (±0.5) | 12911.5 (±0.1) | 0.98x |
| 50 | 27164.4 (±0.4) | 23882.8 (±0.3) | 1.14x |
| 100 | 49758.0 (±0.2) | 41739.7 (±0.2) | 1.19x |
