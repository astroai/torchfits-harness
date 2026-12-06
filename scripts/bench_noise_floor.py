#!/usr/bin/env python3
"""Measure a per-case noise floor: the same build against itself.

Runs ``bench_ab.py`` ``--runs`` times (default 2, independent sessions), each
with two copies of one subject (``a`` and ``b``) interleaved, then records
every same-build difference per case into one floor CSV (max |effect| per
case and scope):

- ``within``: ``b`` vs ``a`` inside each run (two processes, one session),
  the floor for paired comparisons such as the PR gate;
- ``across``: ``a`` vs ``a`` and ``b`` vs ``b`` between each pair of runs
  (two sessions), the floor for comparing two separate runs.

The CSV is what ``bench-compare --noise-floor`` and ``bench-gate`` read.
Measure it on the machine class that runs the comparisons: a floor from a
laptop does not transfer to a CI runner. ``--merge`` adds sessions to an
existing file.

    pixi run bench-noise-floor --subject dist/torchfits-*.whl --suite standard \\
        -o benchmarks/baselines/gate-noise-floor-$(uname -s | tr A-Z a-z)-$(uname -m).csv

``scorecard`` and ``bench-gate`` load the file named for the host that
measured the run (``benchmarks.bench_stats.platform_floor_path``).
"""

from __future__ import annotations

import argparse
import itertools
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--subject", default="installed", help="Wheel, pip spec or 'installed'"
    )
    p.add_argument("-o", "--output", type=Path, required=True)
    p.add_argument("--runs", type=int, default=2)
    p.add_argument("--suite", default="gate")
    p.add_argument("--merge", action="store_true", help="Merge into an existing file")
    p.add_argument("--output-dir", type=Path, default=Path("benchmarks_results"))
    p.add_argument(
        "bench_args",
        nargs=argparse.REMAINDER,
        help="Extra bench_ab.py arguments after '--'",
    )
    args = p.parse_args()
    extra = [a for a in args.bench_args if a != "--"]
    if args.output.exists() and not args.merge:
        args.output.unlink()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    runs = []
    for i in range(1, args.runs + 1):
        run_id = f"noise_{args.suite}_{stamp}_{i}"
        cmd = [
            sys.executable,
            str(ROOT / "benchmarks" / "bench_ab.py"),
            "--suite",
            args.suite,
            "--run-id",
            run_id,
            "--output-dir",
            str(args.output_dir),
            "--subject",
            f"a={args.subject}",
            "--subject",
            f"b={args.subject}",
            *extra,
        ]
        subprocess.run(cmd, cwd=ROOT, check=True)
        runs.append(str(args.output_dir / run_id))

    compare = [sys.executable, str(ROOT / "scripts" / "bench_compare.py")]
    tail = ["--show", "0", "--write-noise-floor", str(args.output)]
    for run in runs:
        subprocess.run(
            [*compare, run, "--base-subject", "a", "--cand-subject", "b", *tail],
            cwd=ROOT,
            check=True,
        )
    for r1, r2 in itertools.combinations(runs, 2):
        for s in ("a", "b"):
            subprocess.run(
                [*compare, r1, r2, "--base-subject", s, "--cand-subject", s, *tail],
                cwd=ROOT,
                check=True,
            )
    print(f"[bench-noise-floor] wrote {args.output} from {len(runs)} runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
