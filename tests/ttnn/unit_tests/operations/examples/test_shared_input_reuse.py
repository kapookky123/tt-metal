# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the `shared_input_reuse` data-movement example.

N cores in a row each need the same input block X. `per_core_dram` has every core read X from DRAM
(N x T tiles of traffic for one tile's worth of unique data); `mcast` reads X once and NoC-multicasts
it to the rest. Same result (N copies of X). See
ttnn/ttnn/operations/examples/shared_input_reuse/README.md.

    scripts/run_safe_pytest.sh --run-all \\
        tests/ttnn/unit_tests/operations/examples/test_shared_input_reuse.py::test_shared_input_reuse_correctness
    scripts/run_safe_pytest.sh --run-all \\
        tests/ttnn/unit_tests/operations/examples/test_shared_input_reuse.py::test_shared_input_reuse_device_perf
"""

import os

os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "1")
os.environ.setdefault("TT_METAL_PROFILER_MID_RUN_DUMP", "1")
os.environ.setdefault("TT_METAL_PROFILER_CPP_POST_PROCESS", "1")

import socket
import statistics
from pathlib import Path

import pytest
import torch

import ttnn
from ttnn.operations.examples.shared_input_reuse import shared_input_reuse, VARIANTS
from ttnn.operations.examples.shared_input_reuse.shared_input_reuse import create_program_descriptor

from loguru import logger
from tests.ttnn.utils_for_testing import assert_with_pcc

TILE = 32

T_TILES = int(os.environ.get("SIR_T", "32"))  # tiles in the shared block X
# Worker counts as 2D rectangles (sender is a separate core). The read-once+mcast win needs the
# DRAM-bound regime, so sweep up toward the full grid.
CORES_SWEEP = tuple(int(x) for x in os.environ.get("SIR_CORES", "4,20,50,100").split(","))
N_WARMUP = 3
N_PROFILE_ITERS = int(os.environ.get("SIR_TRIALS", "10"))
_INNER = 5
REPORT_PATH = os.environ.get(
    "SIR_REPORT",
    str(Path(__file__).resolve().parents[5] / "ttnn/ttnn/operations/examples/shared_input_reuse/report.md"),
)
PCC = 0.9999
_DURATION_KEY = "DEVICE KERNEL DURATION [ns]"


def _grid_x(device):
    return device.compute_with_storage_grid_size().x


def _make_input(device):
    torch.manual_seed(0)
    x = torch.randn(TILE, T_TILES * TILE, dtype=torch.float32) * 0.5
    tt_x = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    return tt_x, x


def _make_output(device, n):
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape([n * TILE, T_TILES * TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )


def _read_kernel_ns(device):
    ttnn.ReadDeviceProfiler(device)
    per_chip = ttnn.get_latest_programs_perf_data()
    total, found = 0.0, False
    for programs in (per_chip or {}).values():
        for program in programs:
            results = getattr(program, "program_analyses_results", None) or {}
            entry = results.get(_DURATION_KEY)
            if entry is None:
                continue
            total += float(entry.duration)
            found = True
    return total if found else None


def _measure_ns(device, run_fn):
    for _ in range(N_WARMUP):
        run_fn()
    ttnn.synchronize_device(device)
    _read_kernel_ns(device)
    samples = []
    for _ in range(N_PROFILE_ITERS):
        for _ in range(_INNER):
            run_fn()
        total = _read_kernel_ns(device)
        if total is None:
            return None, None
        samples.append(total / _INNER)
    med = statistics.median(samples)
    return med, (statistics.pstdev(samples) / med * 100.0 if med else float("nan"))


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("num_cores", [4, 20])
def test_shared_input_reuse_correctness(device, variant, num_cores):
    """Both variants leave num_cores identical copies of X in the output (4 = 1 row, 20 = 2D rect)."""
    n = num_cores
    if variant == "mcast" and n < 2:
        pytest.skip("mcast needs >= 2 cores")
    tt_x, x = _make_input(device)
    tt_out = _make_output(device, n)
    out = ttnn.to_torch(shared_input_reuse(tt_x, tt_out, variant=variant, num_cores=n)).to(torch.float32)
    expected = x.repeat(n, 1)
    assert list(out.shape) == list(expected.shape), f"{out.shape} != {expected.shape}"
    assert_with_pcc(expected, out, PCC)


def test_shared_input_reuse_device_perf(device):
    """Device kernel duration: per-core DRAM read vs read-once + multicast, across core count."""
    arch = os.environ.get("ARCH_NAME", str(device.arch()))
    box = socket.gethostname()
    grid = device.compute_with_storage_grid_size()
    max_workers = (grid.x - 1) * grid.y  # sender occupies col 0; workers fill cols 1.. on each row
    core_counts = [c for c in CORES_SWEEP if 2 <= c <= max_workers]

    tt_x, _ = _make_input(device)
    ns = {}  # (n, variant) -> (median, std)
    for n in core_counts:
        tt_out = _make_output(device, n)
        for variant in VARIANTS:
            desc = create_program_descriptor(tt_x, tt_out, variant=variant, num_cores=n)
            run_fn = lambda x=tt_x, o=tt_out, d=desc: ttnn.generic_op([x, o], d)
            med, std = _measure_ns(device, run_fn)
            assert med is not None, f"profiler produced no data for n={n} {variant}"
            ns[(n, variant)] = (med, std)
        ttnn.deallocate(tt_out)

    def ratio(n):
        b = ns[(n, "per_core_dram")][0]
        m = ns[(n, "mcast")][0]
        return b / m if m else float("nan")

    lines = [
        "",
        "=== shared_input_reuse device perf (multi-core DRAM read vs read-once+multicast) ===",
        f"    box={box}  arch={arch}  placement=single row  T={T_TILES} tiles  rounds={N_PROFILE_ITERS}x{_INNER}",
        f"    baseline reads N*T tiles from DRAM; mcast reads T once + NoC-broadcasts to N-1 cores",
        f"    {'cores':>5}  {'per_core_dram ns':>17}  {'mcast ns':>12}  {'mcast vs dram':>13}",
    ]
    for n in core_counts:
        (b, bs) = ns[(n, "per_core_dram")]
        (m, msd) = ns[(n, "mcast")]
        lines.append(f"    {n:>5}  {b:>13.1f} ±{bs:>3.1f}  {m:>8.1f} ±{msd:>3.1f}  {ratio(n):>12.2f}x")
    logger.info("\n".join(lines))

    md = [
        "# shared_input_reuse — device report",
        "",
        f"- box: `{box}`",
        f"- arch: {arch}",
        f"- shared block: T={T_TILES} tiles (bf16); placement=single row; rounds={N_PROFILE_ITERS}x{_INNER}",
        "- metric: DEVICE KERNEL DURATION [ns], median over rounds (±% = pstdev/median)",
        "- takeaway: there is a CROSSOVER. At low core count the per-core DRAM read wins - DRAM is not",
        "  saturated, so amortizing reads buys nothing while the mcast read-then-broadcast critical path",
        "  and semaphore handshake add latency (mcast < 1.0x). Once enough cores hammer DRAM for the same",
        "  bytes it becomes bandwidth-bound, and reading once + NoC-broadcasting to the rest wins, the",
        "  advantage growing with core count. This is the full-grid regime where sharing a re-read input",
        "  (e.g. an attention K/V block reused across many query cores) pays off.",
        "",
        "| cores | per_core_dram ns (±%) | mcast ns (±%) | mcast vs dram |",
        "|-------|-----------------------|---------------|---------------|",
    ]
    for n in core_counts:
        (b, bs) = ns[(n, "per_core_dram")]
        (m, msd) = ns[(n, "mcast")]
        md.append(f"| {n} | {b:.1f} (±{bs:.1f}) | {m:.1f} (±{msd:.1f}) | {ratio(n):.2f}x |")
    try:
        Path(REPORT_PATH).write_text("\n".join(md) + "\n")
        logger.info(f"[shared_input_reuse] wrote {REPORT_PATH}")
    except OSError as e:
        logger.warning(f"[shared_input_reuse] could not write report: {e}")
