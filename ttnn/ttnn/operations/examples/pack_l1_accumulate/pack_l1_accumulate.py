# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Single-core compute-only benchmark: accumulating a running buffer in L1.

A running buffer `acc[T tiles]` is built by adding a stream of `B` input blocks onto it:
`acc = X[0] + X[1] + ... + X[B-1]`. Each accumulation step has to combine the incoming block
with the value already sitting in L1. There are two kernel-author ways to do that combine:

  rmw (baseline): read-modify-write through DEST. `add_tiles(acc, X[b])` unpacks BOTH the running
                  buffer and the new block into the math engine, adds, and packs the result back
                  to `acc` (an in-place pop -> reserve -> pack -> push). The running value makes a
                  full round trip through the unpacker + math engine every block.

  pack_l1_acc (optimized): the PACK engine accumulates. The new block is copied into DEST, then
                  packed with L1-accumulation enabled (`pack_reconfig_l1_acc(1)`), so the packer
                  reads the existing `acc` tile in L1, adds the DEST tile, and writes it back — in
                  one pack. The running value never goes through the unpacker or the math add.

Everything is sharded in L1 on a single Tensix core (no DRAM in the fast path), so the measured
delta is pure compute: the per-step cost of routing the running value through unpack+math (rmw)
versus letting the packer do the accumulate in place. Accumulation is in fp32 for both variants,
so the output is the identical, correct sum. See README.md.
"""

import ttnn

TILE = 32
CB_IN = 0  # input blocks, sharded L1 (resident): B*T tiles, block b tile t at index b*T+t
CB_OUT = 16  # running accumulator, sharded L1 (fp32)

# Baseline first: rmw routes the running value through unpack+math every step; pack_l1_acc lets
# the packer accumulate it in place.
VARIANTS = ("rmw", "pack_l1_acc")
_METHOD = {"rmw": 0, "pack_l1_acc": 1}

_ACCUMULATE_KERNEL = r"""
#include <cstdint>
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#include "api/dataflow/circular_buffer.h"

// acc[T] = sum over B blocks of X[b][T].  method 0 = read-modify-write through DEST (add_tiles),
// method 1 = packer L1-accumulation (copy block to DEST, pack with l1_acc onto acc in place).
void kernel_main() {
    constexpr uint32_t T = get_compile_time_arg_val(0);
    constexpr uint32_t B = get_compile_time_arg_val(1);
    constexpr uint32_t method = get_compile_time_arg_val(2);
    constexpr uint32_t kernel_iters = get_compile_time_arg_val(3);
    constexpr uint32_t cb_in = 0, cb_out = 16;

    // Sharded input is already resident in L1 — mark it available once.
    cb_reserve_back(cb_in, B * T); cb_push_back(cb_in, B * T);
    compute_kernel_hw_startup(cb_in, cb_in, cb_out);
    cb_wait_front(cb_in, B * T);

    for (uint32_t iter = 0; iter < kernel_iters; ++iter) {
        if constexpr (method == 1) {
            // ---- packer L1-accumulation: acc kept reserved, accumulated in place ----
            // acc stays RESERVED (not pushed) for the whole loop; every block packs to the same
            // absolute offsets with pack_tile<true> so L1-acc lands on top of the running value
            // (sequential pack_tile would advance the write pointer past it and NOT accumulate).
            cb_reserve_back(cb_out, T);
            copy_tile_init(cb_in);
            // block 0: initialise acc = X[0] (L1-acc OFF).
            tile_regs_acquire();
            for (uint32_t t = 0; t < T; ++t) { copy_tile(cb_in, t, t); }
            tile_regs_commit(); tile_regs_wait();
            for (uint32_t t = 0; t < T; ++t) { pack_tile<true>(t, cb_out, t); }
            tile_regs_release();
            // blocks 1..B-1: acc += X[b] via the packer (no unpack/add of acc).
            for (uint32_t b = 1; b < B; ++b) {
                tile_regs_acquire();
                for (uint32_t t = 0; t < T; ++t) { copy_tile(cb_in, b * T + t, t); }
                tile_regs_commit(); tile_regs_wait();
                pack_reconfig_l1_acc(1);
                for (uint32_t t = 0; t < T; ++t) { pack_tile<true>(t, cb_out, t); }
                pack_reconfig_l1_acc(0);
                tile_regs_release();
            }
            cb_push_back(cb_out, T);
        } else {
            // ---- read-modify-write: acc round-trips through unpack + math add every block ----
            cb_reserve_back(cb_out, T);
            copy_tile_init(cb_in);
            tile_regs_acquire();
            for (uint32_t t = 0; t < T; ++t) { copy_tile(cb_in, t, t); }
            tile_regs_commit(); tile_regs_wait();
            for (uint32_t t = 0; t < T; ++t) { pack_tile(t, cb_out, t); }
            tile_regs_release();
            cb_push_back(cb_out, T);
            for (uint32_t b = 1; b < B; ++b) {
                cb_wait_front(cb_out, T);
                add_tiles_init(cb_out, cb_in);
                tile_regs_acquire();
                for (uint32_t t = 0; t < T; ++t) { add_tiles(cb_out, cb_in, t, b * T + t, t); }
                tile_regs_commit(); tile_regs_wait();
                cb_pop_front(cb_out, T);       // free the old running buffer (already unpacked)
                cb_reserve_back(cb_out, T);
                for (uint32_t t = 0; t < T; ++t) { pack_tile(t, cb_out, t); }
                cb_push_back(cb_out, T);
                tile_regs_release();
            }
        }
        // Drain acc between in-kernel iterations so the next pass starts clean.
        if (iter + 1 < kernel_iters) { cb_wait_front(cb_out, T); cb_pop_front(cb_out, T); }
    }
    cb_pop_front(cb_in, B * T);
}
"""


def _single_core():
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])


def create_sharded_memory_config(h_tiles, w_tiles):
    """The whole [h_tiles x w_tiles] tile matrix as one shard on a single core (tiles row-major)."""
    return ttnn.create_sharded_memory_config(
        shape=(h_tiles * TILE, w_tiles * TILE),
        core_grid=_single_core(),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def validate(x, variant):
    if variant not in VARIANTS:
        raise ValueError(f"pack_l1_accumulate: variant must be one of {VARIANTS}, got {variant!r}")
    if x.layout != ttnn.TILE_LAYOUT or x.dtype != ttnn.float32:
        raise ValueError("pack_l1_accumulate: input must be float32 TILE_LAYOUT (fp32 accumulation)")


def create_program_descriptor(x, acc, *, variant, num_blocks, tiles_per_block, kernel_iters):
    validate(x, variant)
    compute = ttnn.KernelDescriptor(
        kernel_source=_ACCUMULATE_KERNEL,
        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=_single_core(),
        compile_time_args=[tiles_per_block, num_blocks, _METHOD[variant], kernel_iters],
        config=ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True),
    )
    cbs = [
        ttnn.cb_descriptor_from_sharded_tensor(CB_IN, x),
        ttnn.cb_descriptor_from_sharded_tensor(CB_OUT, acc),
    ]
    return ttnn.ProgramDescriptor(kernels=[compute], semaphores=[], cbs=cbs)


def pack_l1_accumulate(x, *, variant="pack_l1_acc", num_blocks, tiles_per_block, kernel_iters=1):
    """acc = sum of `num_blocks` blocks (each `tiles_per_block` tiles) of the sharded input `x`
    (shape [num_blocks*32, tiles_per_block*32]). Output is the identical, correct sum for both
    variants; only the accumulate mechanism differs."""
    if kernel_iters < 1:
        raise ValueError("pack_l1_accumulate: kernel_iters must be >= 1")
    validate(x, variant)
    acc = ttnn.allocate_tensor_on_device(
        ttnn.Shape([TILE, tiles_per_block * TILE]),
        ttnn.float32,
        ttnn.TILE_LAYOUT,
        x.device(),
        create_sharded_memory_config(1, tiles_per_block),
    )
    descriptor = create_program_descriptor(
        x, acc, variant=variant, num_blocks=num_blocks, tiles_per_block=tiles_per_block, kernel_iters=kernel_iters
    )
    return ttnn.generic_op([x, acc], descriptor)
