# matmul_output_subblock — device report

- box: `bh-qb-11-special-dnijemcevic-for-reservation-42432`
- arch: Arch.BLACKHOLE
- shape: M=16 N=16 tiles, Kt swept; kernel_iters=50; rounds=10x5
- output tiles: 256; fp32 DEST capacity = 4 tiles (2x2 fills it, 1x2/2x1 fill half)
- metric: DEVICE KERNEL DURATION [ns], median over rounds; each cell shows ns and (xN vs 1x1)
- takeaway: the win from grouping output tiles per DEST handshake is real but bounded and
  shape-dependent. It is largest with the FMAs removed (microbench) and at tiny Kt; a subblock
  that FILLS the fp32 DEST (2x2) can lose the MATH<->PACK double-buffering and underperform a
  half-DEST subblock (1x2/2x1) once real FMA work is present. Small-K matmuls benefit most.

| Kt | 1x1 | 1x2 | 2x1 | 2x2 |
|----|-------|-------|-------|-------|
| 1 | 515753 (1.00x) | 402532 (1.28x) | 402913 (1.28x) | 371314 (1.39x) |
| 2 | 793708 (1.00x) | 732270 (1.08x) | 732495 (1.08x) | 950487 (0.84x) |
| 4 | 1456602 (1.00x) | 1395693 (1.04x) | 1396112 (1.04x) | 1368046 (1.06x) |
| 8 | 2783795 (1.00x) | 2723054 (1.02x) | 2723295 (1.02x) | 2694783 (1.03x) |
| microbench (no FMA) | 471274 (1.00x) | 355646 (1.33x) | 356023 (1.32x) | 298295 (1.58x) |
