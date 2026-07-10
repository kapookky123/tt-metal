# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the `pack_l1_accumulate` compute example.

A running L1 accumulator is built by adding B input blocks onto it. `rmw` routes the running
value through the unpacker + math add every step; `pack_l1_acc` lets the PACK engine accumulate it
in place (`pack_reconfig_l1_acc`). Same fp32 sum, single core, sharded L1. See
ttnn/ttnn/operations/examples/pack_l1_accumulate/README.md.

    scripts/run_safe_pytest.sh --run-all \\
        tests/ttnn/unit_tests/operations/examples/test_pack_l1_accumulate.py::test_pack_l1_accumulate_correctness
    scripts/run_safe_pytest.sh --run-all \\
        tests/ttnn/unit_tests/operations/examples/test_pack_l1_accumulate.py::test_pack_l1_accumulate_device_perf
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
from ttnn.operations.examples.pack_l1_accumulate import pack_l1_accumulate, create_sharded_memory_config, VARIANTS
from ttnn.operations.examples.pack_l1_accumulate.pack_l1_accumulate import create_program_descriptor

from loguru import logger
from tests.ttnn.utils_for_testing import assert_with_pcc

TILE = 32

# fp32 DEST holds 4 tiles, so tiles_per_block <= 4. Defaults sized for meaningful single-core time.
TILES_PER_BLOCK = int(os.environ.get("PL1_T", "4"))
NUM_BLOCKS = int(os.environ.get("PL1_B", "64"))
KERNEL_ITERS = int(os.environ.get("PL1_ITERS", "100"))
N_WARMUP = 3
N_PROFILE_ITERS = int(os.environ.get("PL1_TRIALS", "10"))
_INNER = 5
VARIANT_LIST = tuple(os.environ.get("PL1_VARIANTS", ",".join(VARIANTS)).split(","))
REPORT_PATH = os.environ.get(
    "PL1_REPORT",
    str(Path(__file__).resolve().parents[5] / "ttnn/ttnn/operations/examples/pack_l1_accumulate/report.md"),
)
PCC = 0.9999
_DURATION_KEY = "DEVICE KERNEL DURATION [ns]"


def _make_input(device, b=NUM_BLOCKS, t=TILES_PER_BLOCK):
    torch.manual_seed(0)
    x = torch.randn(b * TILE, t * TILE, dtype=torch.float32) * 0.1
    tt_x = ttnn.from_torch(
        x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=create_sharded_memory_config(b, t)
    )
    return tt_x, x


def _expected(x, b=NUM_BLOCKS, t=TILES_PER_BLOCK):
    return x.view(b, TILE, t * TILE).sum(0)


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
    """Median ns/op over rounds (each round = mean of _INNER launches), plus std%."""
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
def test_pack_l1_accumulate_correctness(device, variant):
    """Both variants compute the identical, correct fp32 running sum."""
    tt_x, x = _make_input(device)
    expected = _expected(x)
    out = ttnn.to_torch(
        pack_l1_accumulate(
            tt_x, variant=variant, num_blocks=NUM_BLOCKS, tiles_per_block=TILES_PER_BLOCK, kernel_iters=1
        )
    ).to(torch.float32)
    assert list(out.shape) == list(expected.shape), f"{out.shape} != {expected.shape}"
    assert_with_pcc(expected, out, PCC)


def test_pack_l1_accumulate_device_perf(device):
    """Device kernel duration: rmw vs pack_l1_acc (perf is evidence, not a pass/fail)."""
    arch = os.environ.get("ARCH_NAME", str(device.arch()))
    box = socket.gethostname()

    tt_x, _ = _make_input(device)
    tt_acc = ttnn.allocate_tensor_on_device(
        ttnn.Shape([TILE, TILES_PER_BLOCK * TILE]),
        ttnn.float32,
        ttnn.TILE_LAYOUT,
        device,
        create_sharded_memory_config(1, TILES_PER_BLOCK),
    )

    ns = {}
    for variant in VARIANT_LIST:
        desc = create_program_descriptor(
            tt_x,
            tt_acc,
            variant=variant,
            num_blocks=NUM_BLOCKS,
            tiles_per_block=TILES_PER_BLOCK,
            kernel_iters=KERNEL_ITERS,
        )
        run_fn = lambda x=tt_x, a=tt_acc, d=desc: ttnn.generic_op([x, a], d)
        med, std = _measure_ns(device, run_fn)
        assert med is not None, f"profiler produced no data for {variant} (profiler-enabled build?)"
        ns[variant] = (med, std)

    base = ns.get("rmw", next(iter(ns.values())))[0]
    steps = NUM_BLOCKS * KERNEL_ITERS
    lines = [
        "",
        "=== pack_l1_accumulate device perf (single-core sharded-L1 running sum) — accumulate mechanism ===",
        f"    box={box}  arch={arch}  cores=1  placement=single-core sharded-L1  "
        f"blocks={NUM_BLOCKS}  tiles/block={TILES_PER_BLOCK}  iters={KERNEL_ITERS}  rounds={N_PROFILE_ITERS}x{_INNER}",
        f"    {'method':<14}  {'ns/op':>12}  {'±%':>5}  {'vs rmw':>8}",
    ]
    for variant in VARIANT_LIST:
        m, s = ns[variant]
        tag = "  (base)" if variant == "rmw" else f"  {base/m:5.2f}x"
        lines.append(f"    {variant:<14}  {m:>12.1f}  {s:>5.1f}{tag}")
    logger.info("\n".join(lines))

    md = [
        "# pack_l1_accumulate — device report",
        "",
        f"- box: `{box}`",
        f"- arch: {arch}",
        f"- shape: {NUM_BLOCKS} blocks x {TILES_PER_BLOCK} tiles (fp32); kernel_iters={KERNEL_ITERS}; rounds={N_PROFILE_ITERS}x{_INNER}",
        f"- accumulation steps per launch: {steps}",
        "- metric: DEVICE KERNEL DURATION [ns], median over rounds (±% = pstdev/median)",
        "- takeaway: letting the PACK engine accumulate the running buffer in place (pack_reconfig_l1_acc)",
        "  avoids routing the running value through the unpacker + math add every step. The win is the",
        "  per-step cost of that avoided unpack+add, over the accumulation loop.",
        "",
        "| method | ns/op | ±% | vs rmw |",
        "|--------|-------|----|--------|",
    ]
    for variant in VARIANT_LIST:
        m, s = ns[variant]
        md.append(f"| {variant} | {m:.1f} | {s:.1f} | {base/m:.2f}x |")
    try:
        Path(REPORT_PATH).write_text("\n".join(md) + "\n")
        logger.info(f"[pack_l1_accumulate] wrote {REPORT_PATH}")
    except OSError as e:
        logger.warning(f"[pack_l1_accumulate] could not write report: {e}")
