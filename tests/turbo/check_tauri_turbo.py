#!/usr/bin/env python3
"""Check a so3lr/tauri/turbo run made with SO3LR_TURBO_DEV24_CHECK=1.

The bridge evaluated the FP64 turbo path beside the single-precision engine on
every force call and printed the running maxima of the differences
(SO3LR_TURBO_DEV24_CHECK lines). Limits: those of so3lr/tauri against the FP64
pair (force 3e-3 eV/A, per-atom energy 1e-4 eV), charges and Hirshfeld ratios
1e-3, molecule energy 1e-4 eV x the largest molecule's atoms. Every image must
have finished its run (SO3LR_MD marker in its log).
"""
import argparse
import re
import sys
from pathlib import Path

LIMITS = {"force": 3e-3, "atomic_energy": 1e-4, "charge": 1e-3, "hirshfeld": 1e-3}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--tags", nargs="+", required=True)
    parser.add_argument("--min-calls", type=int, default=100)
    args = parser.parse_args()
    stdout = (args.out / "universe.stdout").read_text(errors="replace")
    if "SO3LR_TURBO_DEV34_ENGINE precision=fp32" not in stdout:
        sys.exit("FAIL: the run did not use the single-precision turbo engine")
    rows = [dict(item.split("=", 1) for item in line.split()[1:])
            for line in stdout.splitlines() if line.startswith("SO3LR_TURBO_DEV24_CHECK ")]
    if not rows:
        sys.exit("FAIL: no SO3LR_TURBO_DEV24_CHECK lines (was SO3LR_TURBO_DEV24_CHECK=1 set?)")
    last = rows[-1]
    calls = int(last.pop("calls"))
    worst = {key: float(value) for key, value in last.items()}
    atoms = 0
    for tag in args.tags:
        log = args.out / f"{tag}.log"
        text = log.read_text(errors="replace") if log.exists() else ""
        if "SO3LR_MD" not in text:
            sys.exit(f"FAIL: image {tag} did not finish")
        match = re.search(r"^\s*(\d+) atoms", text, re.M)
        atoms = max(atoms, int(match.group(1)) if match else 0)
    limits = dict(LIMITS, image_energy=1e-4 * max(atoms, 1))
    failed = [key for key, limit in limits.items() if not worst.get(key, float("inf")) <= limit]
    for key, limit in limits.items():
        print(f"  {key:14s} {worst.get(key, float('nan')):.3e}  (limit {limit:.1e})")
    print(f"  calls {calls}, images {len(args.tags)}, largest molecule {atoms} atoms")
    if calls < args.min_calls or failed:
        sys.exit(f"FAIL: calls={calls} over limits: {failed}")
    print("check_tauri_turbo=PASS")


if __name__ == "__main__":
    main()
