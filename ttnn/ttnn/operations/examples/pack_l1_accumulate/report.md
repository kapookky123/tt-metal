# pack_l1_accumulate — device report

- box: `bh-qb-11-special-dnijemcevic-for-reservation-42432`
- arch: Arch.BLACKHOLE
- shape: 64 blocks x 4 tiles (fp32); kernel_iters=100; rounds=10x5
- accumulation steps per launch: 6400
- metric: DEVICE KERNEL DURATION [ns], median over rounds (±% = pstdev/median)
- takeaway: letting the PACK engine accumulate the running buffer in place (pack_reconfig_l1_acc)
  avoids routing the running value through the unpacker + math add every step. The win is the
  per-step cost of that avoided unpack+add, over the accumulation loop.

| method | ns/op | ±% | vs rmw |
|--------|-------|----|--------|
| rmw | 2184420.1 | 0.0 | 1.00x |
| pack_l1_acc | 959319.4 | 0.0 | 2.28x |
