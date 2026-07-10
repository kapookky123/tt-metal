# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the `matmul_output_subblock` compute example.

A single-core, sharded-L1 matmul isolates ONE kernel-author knob: the output-subblock size
(how many output tiles share one DEST acquire/commit/wait/release + pack handshake). 1x1 pays
the handshake once per output tile; 2x2 fills the 4-tile fp32 DEST accumulator and pays it once
per four tiles. Same FMAs, same correct C. See
ttnn/ttnn/operations/examples/matmul_output_subblock/README.md.

    # every variant produces the identical, correct C = A @ B
    scripts/run_safe_pytest.sh --run-all \\
        tests/ttnn/unit_tests/operations/examples/test_matmul_output_subblock.py::test_matmul_output_subblock_correctness

    # device kernel duration, 1x1 vs 2x2 (in-process profiler)
    scripts/run_safe_pytest.sh --run-all \\
        tests/ttnn/unit_tests/operations/examples/test_matmul_output_subblock.py::test_matmul_output_subblock_device_perf
"""

import os

# Enable the on-device profiler IN-PROCESS (all three, before the device opens). Module-scoped
# via setdefault so it neither perturbs other examples nor overrides an outer tracy run.
os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "1")
os.environ.setdefault("TT_METAL_PROFILER_MID_RUN_DUMP", "1")
os.environ.setdefault("TT_METAL_PROFILER_CPP_POST_PROCESS", "1")

import socket
from pathlib import Path

import pytest
import torch

import ttnn
from ttnn.operations.examples.matmul_output_subblock import (
    matmul_output_subblock,
    create_sharded_memory_config,
    VARIANTS,
    SUBBLOCK,
)
from ttnn.operations.examples.matmul_output_subblock.matmul_output_subblock import create_program_descriptor

from loguru import logger
from tests.ttnn.utils_for_testing import assert_with_pcc

TILE = 32

# Defaults sized for meaningful (tens-of-us) device time on one core; env-overridable so the
# CLI can measure the caller's own shape through the same in-process path.
MT = int(os.environ.get("MOS_MT", "16"))  # output tile rows
NT = int(os.environ.get("MOS_NT", "16"))  # output tile cols
KT = int(os.environ.get("MOS_KT", "8"))  # contraction tiles (correctness test)
# The subblock lever amortizes the per-subblock MATH<->PACK handshake, so its win grows as the
# FMA work per handshake shrinks -> sweep the contraction depth Kt (small Kt = handshake-bound,
# the SDPA QK^T/PV regime; large Kt = FMA-bound).
KT_SWEEP = tuple(int(x) for x in os.environ.get("MOS_KT_SWEEP", "1,2,4,8").split(","))
KERNEL_ITERS = int(os.environ.get("MOS_ITERS", "50"))  # in-kernel repeat (steady-state)
N_WARMUP = 3
N_PROFILE_ITERS = int(os.environ.get("MOS_TRIALS", "10"))
VARIANT_LIST = tuple(os.environ.get("MOS_VARIANTS", ",".join(VARIANTS)).split(","))
REPORT_PATH = os.environ.get(
    "MOS_REPORT",
    str(Path(__file__).resolve().parents[5] / "ttnn/ttnn/operations/examples/matmul_output_subblock/report.md"),
)
PCC = 0.99
_DURATION_KEY = "DEVICE KERNEL DURATION [ns]"


def _make_inputs(device, kt=KT):
    torch.manual_seed(0)
    a = torch.randn(MT * TILE, kt * TILE, dtype=torch.float32) * 0.1
    b = torch.randn(kt * TILE, NT * TILE, dtype=torch.float32) * 0.1
    tt_a = ttnn.from_torch(
        a,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=create_sharded_memory_config(MT, kt),
    )
    tt_b = ttnn.from_torch(
        b,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=create_sharded_memory_config(kt, NT),
    )
    return tt_a, tt_b, a, b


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


import statistics

_INNER = 5  # launches averaged per round


def _measure_ns(device, run_fn):
    """Median ns/op over N_PROFILE_ITERS rounds (each round = mean of _INNER launches), plus std%."""
    for _ in range(N_WARMUP):
        run_fn()
    ttnn.synchronize_device(device)
    _read_kernel_ns(device)  # flush warmup window
    samples = []
    for _ in range(N_PROFILE_ITERS):
        for _ in range(_INNER):
            run_fn()
        total = _read_kernel_ns(device)
        if total is None:
            return None, None
        samples.append(total / _INNER)
    med = statistics.median(samples)
    std_pct = (statistics.pstdev(samples) / med * 100.0) if med else float("nan")
    return med, std_pct


@pytest.mark.parametrize("variant", VARIANTS)
def test_matmul_output_subblock_correctness(device, variant):
    """Every subblock variant computes the identical, correct C = A @ B."""
    tt_a, tt_b, a, b = _make_inputs(device)
    expected = a @ b
    out = ttnn.to_torch(matmul_output_subblock(tt_a, tt_b, variant=variant, kernel_iters=1)).to(torch.float32)
    assert list(out.shape) == list(expected.shape), f"{out.shape} != {expected.shape}"
    assert_with_pcc(expected, out, PCC)


def test_matmul_output_subblock_device_perf(device):
    """Device kernel duration: 1x1 vs 2x2 output subblock across contraction depth Kt.

    The subblock size amortizes the per-subblock MATH<->PACK handshake, so its win is a function
    of how much FMA work each handshake wraps (~Kt). Small Kt = handshake-bound (big win, the
    SDPA regime); large Kt = FMA-bound (win vanishes). Perf is evidence, not a pass/fail.
    """
    arch = os.environ.get("ARCH_NAME", str(device.arch()))
    box = socket.gethostname()

    ns = {}  # (kt, variant) -> (median_ns, std_pct)
    mb = {}  # variant -> (median_ns, std_pct)  microbench (FMAs compiled out)
    for kt in KT_SWEEP:
        # Allocate A/B/C ONCE per Kt and reuse across trials (a fresh sharded-L1 output per call
        # would pile up on the single bank and OOM). generic_op overwrites C in place each launch.
        tt_a, tt_b, _, _ = _make_inputs(device, kt=kt)
        tt_c = ttnn.allocate_tensor_on_device(
            ttnn.Shape([MT * TILE, NT * TILE]),
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
            device,
            create_sharded_memory_config(MT, NT),
        )
        for variant in VARIANT_LIST:
            desc = create_program_descriptor(tt_a, tt_b, tt_c, variant=variant, kernel_iters=KERNEL_ITERS)
            run_fn = lambda a=tt_a, b=tt_b, c=tt_c, d=desc: ttnn.generic_op([a, b, c], d)
            med, std = _measure_ns(device, run_fn)
            assert med is not None, f"profiler produced no data for Kt={kt} {variant} (profiler-enabled build?)"
            ns[(kt, variant)] = (med, std)
        # Microbench at the largest Kt only: FMAs compiled out, so the delta is the pure
        # per-subblock DEST-handshake overhead the subblock size amortizes (Kt-independent).
        if kt == KT_SWEEP[-1]:
            for variant in VARIANT_LIST:
                desc = create_program_descriptor(
                    tt_a, tt_b, tt_c, variant=variant, kernel_iters=KERNEL_ITERS, skip_matmul=True
                )
                run_fn = lambda a=tt_a, b=tt_b, c=tt_c, d=desc: ttnn.generic_op([a, b, c], d)
                med, std = _measure_ns(device, run_fn)
                assert med is not None
                mb[variant] = (med, std)
        ttnn.deallocate(tt_a)
        ttnn.deallocate(tt_b)
        ttnn.deallocate(tt_c)

    base_v = "subblock_1x1"

    def cell(kt, v):
        m, s = ns[(kt, v)]
        r = ns[(kt, base_v)][0] / m if m else float("nan")
        return m, s, r

    # console table: rows = Kt, cols = variants (ns + vs-1x1)
    hdr = "    " + f"{'Kt':>4}  " + "  ".join(f"{v.replace('subblock_',''):>14}" for v in VARIANT_LIST)
    lines = [
        "",
        "=== matmul_output_subblock device perf (single-core sharded-L1 matmul) — output-subblock shape vs Kt ===",
        f"    box={box}  arch={arch}  cores=1  placement=single-core sharded-L1  "
        f"M={MT}t N={NT}t  iters={KERNEL_ITERS}  rounds={N_PROFILE_ITERS}x{_INNER}",
        f"    {MT*NT} output tiles; each cell = ns/op (xN vs 1x1). fp32 DEST holds 4 tiles.",
        hdr,
    ]
    for kt in KT_SWEEP:
        cells = []
        for v in VARIANT_LIST:
            m, s, r = cell(kt, v)
            cells.append(f"{m:>8.0f}({r:>4.2f}x)")
        lines.append(f"    {kt:>4}  " + "  ".join(cells))
    if mb:
        cells = []
        for v in VARIANT_LIST:
            m, s = mb[v]
            r = mb[base_v][0] / m if m else float("nan")
            cells.append(f"{m:>8.0f}({r:>4.2f}x)")
        lines += [
            "    -- microbench: FMAs compiled out (pure DEST-handshake scaffolding) --",
            "    skip  " + "  ".join(cells),
        ]
    logger.info("\n".join(lines))

    md = [
        "# matmul_output_subblock — device report",
        "",
        f"- box: `{box}`",
        f"- arch: {arch}",
        f"- shape: M={MT} N={NT} tiles, Kt swept; kernel_iters={KERNEL_ITERS}; rounds={N_PROFILE_ITERS}x{_INNER}",
        f"- output tiles: {MT*NT}; fp32 DEST capacity = 4 tiles (2x2 fills it, 1x2/2x1 fill half)",
        "- metric: DEVICE KERNEL DURATION [ns], median over rounds; each cell shows ns and (xN vs 1x1)",
        "- takeaway: the win from grouping output tiles per DEST handshake is real but bounded and",
        "  shape-dependent. It is largest with the FMAs removed (microbench) and at tiny Kt; a subblock",
        "  that FILLS the fp32 DEST (2x2) can lose the MATH<->PACK double-buffering and underperform a",
        "  half-DEST subblock (1x2/2x1) once real FMA work is present. Small-K matmuls benefit most.",
        "",
        "| Kt | " + " | ".join(v.replace("subblock_", "") for v in VARIANT_LIST) + " |",
        "|----|" + "|".join("-------" for _ in VARIANT_LIST) + "|",
    ]
    for kt in KT_SWEEP:
        row = [f"{ns[(kt,v)][0]:.0f} ({cell(kt,v)[2]:.2f}x)" for v in VARIANT_LIST]
        md.append(f"| {kt} | " + " | ".join(row) + " |")
    if mb:
        row = [f"{mb[v][0]:.0f} ({(mb[base_v][0]/mb[v][0]):.2f}x)" for v in VARIANT_LIST]
        md.append("| microbench (no FMA) | " + " | ".join(row) + " |")
    try:
        Path(REPORT_PATH).write_text("\n".join(md) + "\n")
        logger.info(f"[matmul_output_subblock] wrote {REPORT_PATH}")
    except OSError as e:
        logger.warning(f"[matmul_output_subblock] could not write report: {e}")
