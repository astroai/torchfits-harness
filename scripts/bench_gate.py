#!/usr/bin/env python3
"""PR performance gate: a candidate torchfits wheel against a baseline.

Runs the bounded ``gate`` suite of ``benchmarks/bench_ab.py`` and fails only
on cases the candidate loses beyond the noise floor (or fails to run while the
baseline runs). Two baseline forms:

- a build (default): ``--baseline torchfits`` (the latest PyPI release), a pip
  spec such as ``torchfits==1.3.3``, or a wheel path. Both builds run
  interleaved in one session, each in its own venv, so time-of-day drift
  cancels.
- a published run: ``--baseline-results <run dir or results.csv>``. Only the
  candidate is timed; the comparison is across sessions, so it is noisier
  and the measured cross-run floor matters more.

Examples::

    pixi run bench-gate --candidate dist/torchfits-1.4.0-*.whl
    pixi run bench-gate --candidate dist/x.whl --baseline torchfits==1.3.3
    pixi run bench-gate --candidate installed --baseline-results benchmarks/baselines/gate-1.3.3

Writes ``<output-dir>/<run-id>/gate.md`` and ``gate_verdicts.csv``, and
appends the report to ``$GITHUB_STEP_SUMMARY`` when set. Exit 1 on a loss.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FLOOR = ROOT / "benchmarks" / "baselines" / "gate-noise-floor-linux-x86_64.csv"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--candidate",
        required=True,
        help="Candidate: wheel path, pip spec, or 'installed' (this env)",
    )
    p.add_argument(
        "--baseline",
        default="torchfits",
        help="Baseline build: pip spec (default: latest PyPI torchfits) or wheel",
    )
    p.add_argument(
        "--baseline-results",
        default="",
        help="Compare against a published bench-ab run instead of a build",
    )
    p.add_argument(
        "--noise-floor",
        type=Path,
        default=DEFAULT_FLOOR,
        help="Per-case floor CSV ('none' for the flat --min-effect)",
    )
    p.add_argument("--floor-scale", type=float, default=1.5)
    p.add_argument("--min-effect", type=float, default=0.05)
    p.add_argument("--suite", default="gate")
    p.add_argument("--filter", default="")
    p.add_argument(
        "--total-budget", type=float, default=240.0, help="Seconds of timing"
    )
    p.add_argument("--case-budget", type=float, default=12.0)
    p.add_argument("--run-id", default="")
    p.add_argument("--output-dir", type=Path, default=Path("benchmarks_results"))
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    run_id = args.run_id or f"gate_{time.strftime('%Y%m%d_%H%M%S')}"
    bench = [
        sys.executable,
        str(ROOT / "benchmarks" / "bench_ab.py"),
        "--suite",
        args.suite,
        "--run-id",
        run_id,
        "--output-dir",
        str(args.output_dir),
        "--total-budget",
        str(args.total_budget),
        "--case-budget",
        str(args.case_budget),
        "--min-rounds",
        "8",
    ]
    if args.filter:
        bench += ["--filter", args.filter]
    if args.baseline_results:
        bench += ["--subject", f"candidate={args.candidate}"]
    else:
        bench += [
            "--subject",
            f"baseline={args.baseline}",
            "--subject",
            f"candidate={args.candidate}",
        ]
    print("[bench-gate] " + " ".join(bench[1:]), flush=True)
    rc = subprocess.run(bench, cwd=ROOT).returncode
    if rc != 0:
        print(f"[bench-gate] bench-ab failed with exit {rc}", flush=True)
        return rc

    run_dir = args.output_dir / run_id
    compare = [sys.executable, str(ROOT / "scripts" / "bench_compare.py")]
    if args.baseline_results:
        compare += [args.baseline_results, str(run_dir), "--cand-subject", "candidate"]
    else:
        compare += [
            str(run_dir),
            "--base-subject",
            "baseline",
            "--cand-subject",
            "candidate",
        ]
    if str(args.noise_floor) != "none" and args.noise_floor.is_file():
        compare += ["--noise-floor", str(args.noise_floor)]
    compare += [
        "--floor-scale",
        str(args.floor_scale),
        "--min-effect",
        str(args.min_effect),
        "--show",
        "40",
        "--markdown",
        str(run_dir / "gate.md"),
        "--csv",
        str(run_dir / "gate_verdicts.csv"),
        "--fail-on-loss",
    ]
    rc = subprocess.run(compare, cwd=ROOT).returncode
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    report = run_dir / "gate.md"
    if summary and report.is_file():
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write("# torchfits performance gate\n\n")
            fh.write(("FAILED" if rc else "PASSED") + f" ({run_id})\n\n")
            fh.write(report.read_text(encoding="utf-8"))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
