# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""CLI: measure per-core DRAM read vs read-once+multicast on YOUR core count / block size.

    python -m ttnn.operations.examples.shared_input_reuse [--cores 4,20,50,100] [--tiles 32] [--trials 10]

Runs the device-perf test through scripts/run_safe_pytest.sh (device lock, in-process profiler,
post-run reset) and prints the per-core-count table. Run from the repo root with the env active.
"""

import argparse
import os
import subprocess
import sys

_TEST = "tests/ttnn/unit_tests/operations/examples/test_shared_input_reuse.py::test_shared_input_reuse_device_perf"


def main():
    ap = argparse.ArgumentParser(prog="python -m ttnn.operations.examples.shared_input_reuse")
    ap.add_argument("--cores", default="4,20,50,100", help="comma list of worker-core counts. Default 4,20,50,100.")
    ap.add_argument("--tiles", type=int, default=32, help="tiles in the shared block X. Default 32.")
    ap.add_argument("--trials", type=int, default=10, help="profiled rounds (median). Default 10.")
    args = ap.parse_args()

    env = dict(os.environ, SIR_CORES=args.cores, SIR_T=str(args.tiles), SIR_TRIALS=str(args.trials))
    cmd = ["scripts/run_safe_pytest.sh", "--run-all", _TEST]
    print(f"[shared_input_reuse] cores={args.cores} tiles={args.tiles}")
    print(f"[shared_input_reuse] {' '.join(cmd)}")
    return subprocess.call(cmd, env=env)


if __name__ == "__main__":
    sys.exit(main())
