# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""CLI: measure L1-accumulate vs read-modify-write on YOUR accumulation loop.

    python -m ttnn.operations.examples.pack_l1_accumulate [--blocks 64] [--tiles-per-block 4]
                                                          [--iters 100] [--trials 10]

Runs the device-perf test through scripts/run_safe_pytest.sh (device lock, in-process profiler,
post-run reset) and prints the rmw vs pack_l1_acc table. Run from the repo root with the env active.
"""

import argparse
import os
import subprocess
import sys

_TEST = "tests/ttnn/unit_tests/operations/examples/test_pack_l1_accumulate.py::test_pack_l1_accumulate_device_perf"


def main():
    ap = argparse.ArgumentParser(prog="python -m ttnn.operations.examples.pack_l1_accumulate")
    ap.add_argument("--blocks", type=int, default=64, help="accumulation steps (blocks summed). Default 64.")
    ap.add_argument("--tiles-per-block", type=int, default=4, help="tiles per block (<=4, fp32 DEST). Default 4.")
    ap.add_argument("--iters", type=int, default=100, help="in-kernel repeat (steady-state). Default 100.")
    ap.add_argument("--trials", type=int, default=10, help="profiled rounds (median). Default 10.")
    args = ap.parse_args()

    env = dict(
        os.environ,
        PL1_B=str(args.blocks),
        PL1_T=str(args.tiles_per_block),
        PL1_ITERS=str(args.iters),
        PL1_TRIALS=str(args.trials),
    )
    cmd = ["scripts/run_safe_pytest.sh", "--run-all", _TEST]
    print(f"[pack_l1_accumulate] blocks={args.blocks} tiles/block={args.tiles_per_block} iters={args.iters}")
    print(f"[pack_l1_accumulate] {' '.join(cmd)}")
    return subprocess.call(cmd, env=env)


if __name__ == "__main__":
    sys.exit(main())
