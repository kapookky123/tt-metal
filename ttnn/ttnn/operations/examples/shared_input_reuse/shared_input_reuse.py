# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Multi-core data-movement benchmark: reusing a shared input across cores ("read once, share many").

A 2D rectangle of `N` worker cores each need the SAME input block `X` (`T` tiles) to do their work
(here the work is trivial — each core writes its copy of `X` to its own DRAM output slice). There are
two kernel-author ways to get `X` onto all `N` cores:

  per_core_dram (baseline): every core reads `X` from DRAM itself. That is `N x T` tiles of DRAM
                 read traffic for one tile's worth of unique data — the same bytes fetched N times.

  mcast (optimized): ONE core reads `X` from DRAM once (`T` tiles), then NoC-multicasts it to the
                 other `N-1` cores (a semaphore handshake: receivers signal ready, sender broadcasts
                 the data then a 'valid' flag). DRAM sees `X` once; the copies travel core-to-core.

The concept is DRAM-read amortization / NoC contention, so compute is trivial and the input is DRAM
interleaved on a multi-core grid — the measured delta is the read strategy. The workers form a
rectangle (cols 1..); the sender sits at (0,0) outside it, so the multicast target is one clean
contiguous rectangle. See README.md.
"""

import ttnn

TILE = 32
CB_IN = 0  # staging buffer for X (T tiles), on every core
SEM_SENDER = 0  # receivers -> sender: "I am ready to receive"
SEM_RECV = 1  # sender -> receivers: "the data is valid"

VARIANTS = ("per_core_dram", "mcast")

# Baseline: every core reads X from DRAM and writes it to its own output slice.
_PER_CORE_KERNEL = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    uint32_t in_addr = get_arg_val<uint32_t>(0);
    uint32_t out_addr = get_arg_val<uint32_t>(1);
    uint32_t my_index = get_arg_val<uint32_t>(2);
    constexpr uint32_t T = get_compile_time_arg_val(0);
    constexpr uint32_t cb_in = 0;
    constexpr auto in_args = TensorAccessorArgs<1>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();

    const uint32_t tile_bytes = get_tile_size(cb_in);
    const auto in_acc = TensorAccessor(in_args, in_addr, tile_bytes);
    const auto out_acc = TensorAccessor(out_args, out_addr, tile_bytes);
    const uint32_t l1 = get_write_ptr(cb_in);

    // Read the shared block X (tiles 0..T-1) from DRAM.
    for (uint32_t t = 0; t < T; ++t) { noc_async_read_tile(t, in_acc, l1 + t * tile_bytes); }
    noc_async_read_barrier();
    // Write my copy to output tiles [my_index*T .. +T).
    for (uint32_t t = 0; t < T; ++t) { noc_async_write_tile(my_index * T + t, out_acc, l1 + t * tile_bytes); }
    noc_async_write_barrier();
}
"""

# Mcast sender (one dedicated core, outside the worker rectangle): read X from DRAM once, then
# broadcast it to the worker rectangle. Produces no output slice of its own.
_MCAST_SENDER_KERNEL = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    uint32_t in_addr = get_arg_val<uint32_t>(0);
    uint32_t num_recv = get_arg_val<uint32_t>(1);
    uint32_t rx_start_x = get_arg_val<uint32_t>(2);
    uint32_t rx_start_y = get_arg_val<uint32_t>(3);
    uint32_t rx_end_x = get_arg_val<uint32_t>(4);
    uint32_t rx_end_y = get_arg_val<uint32_t>(5);
    uint32_t sender_sem = get_semaphore(get_arg_val<uint32_t>(6));
    uint32_t recv_sem = get_semaphore(get_arg_val<uint32_t>(7));
    constexpr uint32_t T = get_compile_time_arg_val(0);
    constexpr uint32_t cb_in = 0;
    constexpr auto in_args = TensorAccessorArgs<1>();

    const uint32_t tile_bytes = get_tile_size(cb_in);
    const auto in_acc = TensorAccessor(in_args, in_addr, tile_bytes);
    const uint32_t l1 = get_write_ptr(cb_in);
    const uint32_t block_bytes = T * tile_bytes;

    // Read the shared block X from DRAM once.
    for (uint32_t t = 0; t < T; ++t) { noc_async_read_tile(t, in_acc, l1 + t * tile_bytes); }
    noc_async_read_barrier();

    volatile tt_l1_ptr uint32_t* sender_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sender_sem);
    volatile tt_l1_ptr uint32_t* recv_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv_sem);

    // Wait for every receiver to signal readiness, then reset the counter.
    noc_semaphore_wait(sender_sem_ptr, num_recv);
    noc_semaphore_set(sender_sem_ptr, 0);

    // Multicast X to the worker rectangle (their identical cb_in L1 address), then the 'valid' flag.
    uint64_t data_mcast = get_noc_multicast_addr(rx_start_x, rx_start_y, rx_end_x, rx_end_y, l1);
    noc_async_write_multicast(l1, data_mcast, block_bytes, num_recv);
    noc_semaphore_set(recv_sem_ptr, VALID);
    uint64_t sem_mcast = get_noc_multicast_addr(rx_start_x, rx_start_y, rx_end_x, rx_end_y, recv_sem);
    noc_semaphore_set_multicast(recv_sem, sem_mcast, num_recv);
    noc_async_write_barrier();
}
"""

# Mcast receiver (the other cores): ack readiness, wait for the broadcast, write out.
_MCAST_RECEIVER_KERNEL = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    uint32_t out_addr = get_arg_val<uint32_t>(0);
    uint32_t my_index = get_arg_val<uint32_t>(1);
    uint32_t sender_x = get_arg_val<uint32_t>(2);
    uint32_t sender_y = get_arg_val<uint32_t>(3);
    uint32_t sender_sem = get_semaphore(get_arg_val<uint32_t>(4));
    uint32_t recv_sem = get_semaphore(get_arg_val<uint32_t>(5));
    constexpr uint32_t T = get_compile_time_arg_val(0);
    constexpr uint32_t cb_in = 0;
    constexpr auto out_args = TensorAccessorArgs<1>();

    const uint32_t tile_bytes = get_tile_size(cb_in);
    const auto out_acc = TensorAccessor(out_args, out_addr, tile_bytes);
    const uint32_t l1 = get_write_ptr(cb_in);

    volatile tt_l1_ptr uint32_t* recv_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv_sem);
    noc_semaphore_set(recv_sem_ptr, INVALID);

    // Tell the sender I am ready (increment its counter), then wait for the broadcast to land.
    uint64_t remote_sender = get_noc_addr(sender_x, sender_y, sender_sem);
    noc_semaphore_inc(remote_sender, 1);
    noc_semaphore_wait(recv_sem_ptr, VALID);

    // X is now in my cb_in — write my copy out.
    for (uint32_t t = 0; t < T; ++t) { noc_async_write_tile(my_index * T + t, out_acc, l1 + t * tile_bytes); }
    noc_async_write_barrier();
}
"""


def _layout(device, n):
    """N worker cores as a full rectangle at cols 1..cols, rows 0..rows-1; the sender sits at (0,0),
    OUTSIDE the worker rectangle, so the multicast target is a clean rectangle. Returns
    (sender, workers, rows, cols)."""
    grid = device.compute_with_storage_grid_size()
    gx, gy = grid.x, grid.y
    if n < 1 or n > (gx - 1) * gy:
        raise ValueError(f"shared_input_reuse: num_cores must be in [1, {(gx-1)*gy}], got {n}")
    cols = rows = 0
    for c in range(min(n, gx - 1), 0, -1):  # widest full rectangle that tiles exactly
        if n % c == 0 and (n // c) <= gy:
            cols, rows = c, n // c
            break
    if cols == 0:
        raise ValueError(f"shared_input_reuse: cannot tile {n} cores into a rectangle on this grid")
    workers = [(x, y) for y in range(rows) for x in range(1, cols + 1)]
    return (0, 0), workers, rows, cols


def _crs(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in cores])


def create_program_descriptor(x_in, output, *, variant, num_cores):
    if variant not in VARIANTS:
        raise ValueError(f"shared_input_reuse: variant must be one of {VARIANTS}, got {variant!r}")
    device = x_in.device()
    sender, workers, rows, cols = _layout(device, num_cores)
    T = x_in.buffer_num_pages()
    tile_bytes = x_in.buffer_aligned_page_size()
    worker_crs = _crs(workers)

    def _cb(core_ranges):
        return ttnn.CBDescriptor(
            total_size=T * tile_bytes,
            core_ranges=core_ranges,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=CB_IN, data_format=x_in.dtype, page_size=tile_bytes)
            ],
        )

    in_ct = ttnn.TensorAccessorArgs(x_in).get_compile_time_args()
    out_ct = ttnn.TensorAccessorArgs(output).get_compile_time_args()
    in_addr, out_addr = x_in.buffer_address(), output.buffer_address()

    if variant == "per_core_dram":
        rt = ttnn.RuntimeArgs()
        for i, (cx, cy) in enumerate(workers):
            rt[cx][cy] = [in_addr, out_addr, i]
        kernel = ttnn.KernelDescriptor(
            kernel_source=_PER_CORE_KERNEL,
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=worker_crs,
            compile_time_args=[T, *in_ct, *out_ct],
            runtime_args=rt,
            config=ttnn.ReaderConfigDescriptor(),
        )
        return ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=[_cb(worker_crs)])

    # mcast: sender at (0,0) broadcasts to the whole worker rectangle (cols 1..cols, rows 0..rows-1).
    if num_cores < 2:
        raise ValueError("shared_input_reuse: mcast needs num_cores >= 2")
    all_crs = _crs([sender] + workers)
    sender_phys = device.worker_core_from_logical_core(ttnn.CoreCoord(*sender))
    rx_start = device.worker_core_from_logical_core(ttnn.CoreCoord(1, 0))
    rx_end = device.worker_core_from_logical_core(ttnn.CoreCoord(cols, rows - 1))
    num_recv = rows * cols

    semaphores = [
        ttnn.SemaphoreDescriptor(id=SEM_SENDER, core_ranges=all_crs, initial_value=0),
        ttnn.SemaphoreDescriptor(id=SEM_RECV, core_ranges=all_crs, initial_value=0),
    ]

    # Sender reads X and broadcasts; it produces no output slice.
    sender_rt = ttnn.RuntimeArgs()
    sender_rt[sender[0]][sender[1]] = [
        in_addr,
        num_recv,
        rx_start.x,
        rx_start.y,
        rx_end.x,
        rx_end.y,
        SEM_SENDER,
        SEM_RECV,
    ]
    sender_kernel = ttnn.KernelDescriptor(
        kernel_source=_MCAST_SENDER_KERNEL,
        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=_crs([sender]),
        compile_time_args=[T, *in_ct],
        runtime_args=sender_rt,
        config=ttnn.ReaderConfigDescriptor(),
    )

    recv_rt = ttnn.RuntimeArgs()
    for i, (cx, cy) in enumerate(workers):
        recv_rt[cx][cy] = [out_addr, i, sender_phys.x, sender_phys.y, SEM_SENDER, SEM_RECV]
    recv_kernel = ttnn.KernelDescriptor(
        kernel_source=_MCAST_RECEIVER_KERNEL,
        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=worker_crs,
        compile_time_args=[T, *out_ct],
        runtime_args=recv_rt,
        config=ttnn.ReaderConfigDescriptor(),
    )
    return ttnn.ProgramDescriptor(kernels=[sender_kernel, recv_kernel], semaphores=semaphores, cbs=[_cb(all_crs)])


def shared_input_reuse(x_in, output, *, variant="mcast", num_cores):
    """N worker cores (a 2D rectangle) each get the shared block `x_in` and write it to their output
    slice; for `mcast` a dedicated sender core reads `x_in` once and broadcasts it. `output` must hold
    num_cores copies. Output is num_cores copies of x_in for both variants; only how the workers
    obtain x_in differs. The sender writes no output — its slice does not exist."""
    descriptor = create_program_descriptor(x_in, output, variant=variant, num_cores=num_cores)
    return ttnn.generic_op([x_in, output], descriptor)
