# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Single-core compute-only benchmark: matmul OUTPUT SUBBLOCK sizing.

A blocked tiled matmul `C[M,N] = A[M,K] @ B[K,N]` accumulates its K contraction in the
DEST register file and packs the result out subblock by subblock. Each output subblock costs
one `tile_regs_acquire / commit / wait / release` cycle (the MATH<->PACK handshake) plus the
pack. The output-subblock size — how many output tiles (`sb_h x sb_w`) share one DEST cycle —
is a pure kernel-author knob:

  subblock_1x1 (baseline): one output tile per DEST cycle. For an Mt x Nt output that is
                           Mt*Nt acquire/release cycles — the handshake overhead is paid
                           once per tile.
  subblock_2x2           : a 2x2 = 4-tile output subblock per DEST cycle -> Mt*Nt/4 cycles.
                           The K-accumulation FMAs are identical; only the number of
                           acquire/release/pack handshakes changes.

Everything lives in sharded L1 on one Tensix core — A, B and C are all resident, there is no
DRAM movement, so the measured delta is pure compute: the per-subblock DEST-handshake overhead
that a larger subblock amortizes.

The K contraction is accumulated in a 32-bit DEST (`fp32_dest_acc_en=True`), which is the
correct mode for a bf16 matmul with Kt>1 (bf16 K-accumulation would round every step). That
caps a DEST subblock at 4 tiles, so 2x2 is the largest square that fits — the "fill the
accumulator" endpoint. The kernels are byte-identical across variants except the compile-time
`sb_h`/`sb_w`, and the output is packed row-major (`pack_tile<true>` to the tile's absolute
C position) so every variant produces the identical, correct C.

See README.md for the mechanism, the ns numbers, and the CLI.
"""

import ttnn

TILE = 32
CB_A = 0  # A, sharded L1 (resident)
CB_B = 1  # B, sharded L1 (resident)
CB_C = 16  # C, sharded L1 (output)

# Baseline first: 1x1 is the trap (one DEST handshake per output tile). The rest group more
# output tiles per handshake; 2x2 fills the whole 4-tile fp32 DEST, 1x2/2x1 fill half of it
# (which leaves DEST room for MATH<->PACK double-buffering — a shape knob, not just a size one).
VARIANTS = ("subblock_1x1", "subblock_1x2", "subblock_2x1", "subblock_2x2")

# variant -> (out_subblock_h, out_subblock_w) in tiles. sb_h*sb_w must fit the fp32 DEST (4).
SUBBLOCK = {
    "subblock_1x1": (1, 1),
    "subblock_1x2": (1, 2),
    "subblock_2x1": (2, 1),
    "subblock_2x2": (2, 2),
}

# fp32 DEST holds 4 tiles (half-sync). A subblock must fit: sb_h * sb_w <= DST_TILES.
DST_TILES = 4

_MATMUL_KERNEL = r"""
#include <cstdint>
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"

// C[M,N] = A[M,K] @ B[K,N], single K-block: the whole Kt contraction accumulates in DEST.
// The output is tiled into sb_h x sb_w subblocks; each subblock is one DEST acquire/release
// cycle. Larger subblocks pay fewer MATH<->PACK handshakes for the same FMAs. Output is
// packed row-major via pack_tile<true> so C is correct regardless of the subblock size.
void kernel_main() {
    constexpr uint32_t Mt = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t Kt = get_compile_time_arg_val(2);
    constexpr uint32_t sb_h = get_compile_time_arg_val(3);
    constexpr uint32_t sb_w = get_compile_time_arg_val(4);
    constexpr uint32_t kernel_iters = get_compile_time_arg_val(5);
    constexpr uint32_t cb_a = 0, cb_b = 1, cb_c = 16;
    constexpr uint32_t Msb = Mt / sb_h;
    constexpr uint32_t Nsb = Nt / sb_w;

    // Sharded inputs are already resident in L1 — mark them available once.
    cb_reserve_back(cb_a, Mt * Kt); cb_push_back(cb_a, Mt * Kt);
    cb_reserve_back(cb_b, Kt * Nt); cb_push_back(cb_b, Kt * Nt);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_a, cb_b, cb_c);
    matmul_init(cb_a, cb_b);

    cb_wait_front(cb_a, Mt * Kt);
    cb_wait_front(cb_b, Kt * Nt);

    for (uint32_t iter = 0; iter < kernel_iters; ++iter) {
        cb_reserve_back(cb_c, Mt * Nt);
        for (uint32_t msb = 0; msb < Msb; ++msb) {
            for (uint32_t nsb = 0; nsb < Nsb; ++nsb) {
                // tile_regs_acquire zeroes DEST, so the Kt matmul_tiles accumulate cleanly.
                tile_regs_acquire();
                for (uint32_t h = 0; h < sb_h; ++h) {
                    for (uint32_t w = 0; w < sb_w; ++w) {
                        const uint32_t m = msb * sb_h + h;
                        const uint32_t n = nsb * sb_w + w;
                        const uint32_t dst = h * sb_w + w;
#ifndef MOS_SKIP_MATMUL
                        for (uint32_t k = 0; k < Kt; ++k) {
                            matmul_tiles(cb_a, cb_b, m * Kt + k, k * Nt + n, dst);
                        }
#else
                        (void)m; (void)n;  // microbench: skip the FMAs, keep the DEST-handshake scaffolding
#endif
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t h = 0; h < sb_h; ++h) {
                    for (uint32_t w = 0; w < sb_w; ++w) {
                        const uint32_t m = msb * sb_h + h;
                        const uint32_t n = nsb * sb_w + w;
                        const uint32_t dst = h * sb_w + w;
                        pack_tile<true>(dst, cb_c, m * Nt + n);  // row-major C position
                    }
                }
                tile_regs_release();
            }
        }
        cb_push_back(cb_c, Mt * Nt);
        if (iter + 1 < kernel_iters) { cb_wait_front(cb_c, Mt * Nt); cb_pop_front(cb_c, Mt * Nt); }
    }
    cb_pop_front(cb_a, Mt * Kt);
    cb_pop_front(cb_b, Kt * Nt);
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


def validate(a, b, variant):
    if variant not in VARIANTS:
        raise ValueError(f"matmul_output_subblock: variant must be one of {VARIANTS}, got {variant!r}")
    for name, t in (("A", a), ("B", b)):
        if t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT:
            raise ValueError(f"matmul_output_subblock: {name} must be bfloat16 TILE_LAYOUT")
    if list(a.shape)[1] != list(b.shape)[0]:
        raise ValueError(f"matmul_output_subblock: inner dims must match, got A={a.shape} B={b.shape}")
    sb_h, sb_w = SUBBLOCK[variant]
    if sb_h * sb_w > DST_TILES:
        raise ValueError(f"matmul_output_subblock: subblock {sb_h}x{sb_w} exceeds fp32 DEST budget {DST_TILES}")
    Mt, Kt = (list(a.shape)[0] // TILE, list(a.shape)[1] // TILE)
    Nt = list(b.shape)[1] // TILE
    if Mt % sb_h or Nt % sb_w:
        raise ValueError(f"matmul_output_subblock: Mt={Mt},Nt={Nt} must divide subblock {sb_h}x{sb_w}")


def create_program_descriptor(a, b, c, *, variant, kernel_iters, skip_matmul=False):
    """Build the descriptor. `skip_matmul=True` compiles out the FMAs but keeps the per-subblock
    DEST acquire/commit/wait/release + pack scaffolding — a microbench that isolates the handshake
    overhead the subblock size amortizes (output is meaningless in this mode)."""
    validate(a, b, variant)
    sb_h, sb_w = SUBBLOCK[variant]
    Mt, Kt = (list(a.shape)[0] // TILE, list(a.shape)[1] // TILE)
    Nt = list(b.shape)[1] // TILE

    compute = ttnn.KernelDescriptor(
        kernel_source=_MATMUL_KERNEL,
        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=_single_core(),
        compile_time_args=[Mt, Nt, Kt, sb_h, sb_w, kernel_iters],
        defines=[("MOS_SKIP_MATMUL", "1")] if skip_matmul else [],
        # fp32 DEST accumulation is the correct mode for a bf16 matmul with Kt>1; HiFi2 avoids
        # the HiFi4+fp32_dest_acc bf16 K-accumulator corruption note.
        config=ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi2),
    )
    cbs = [
        ttnn.cb_descriptor_from_sharded_tensor(CB_A, a),
        ttnn.cb_descriptor_from_sharded_tensor(CB_B, b),
        ttnn.cb_descriptor_from_sharded_tensor(CB_C, c),
    ]
    return ttnn.ProgramDescriptor(kernels=[compute], semaphores=[], cbs=cbs)


def matmul_output_subblock(a, b, *, variant="subblock_2x2", kernel_iters=1):
    """C = A @ B on one core, all operands sharded in L1. `variant` sets the output-subblock
    size (see VARIANTS / SUBBLOCK). Output is the identical, correct C for every variant."""
    if kernel_iters < 1:
        raise ValueError("matmul_output_subblock: kernel_iters must be >= 1")
    validate(a, b, variant)
    Mt = list(a.shape)[0] // TILE
    Nt = list(b.shape)[1] // TILE
    c = ttnn.allocate_tensor_on_device(
        ttnn.Shape([Mt * TILE, Nt * TILE]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        a.device(),
        create_sharded_memory_config(Mt, Nt),
    )
    descriptor = create_program_descriptor(a, b, c, variant=variant, kernel_iters=kernel_iters)
    return ttnn.generic_op([a, b, c], descriptor)
