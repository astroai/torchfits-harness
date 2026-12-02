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

A case that loses (or errors) is re-timed in a fresh confirmation session
(only the failing cases, 12+ rounds); the gate fails only on cases that lose
in both sessions, so a one-off burst of load cannot fail it.

Writes ``<output-dir>/<run-id>/gate.md`` and ``gate_verdicts.csv`` (and
``<run-id>_confirm/`` when confirming), and appends the report to
``$GITHUB_STEP_SUMMARY`` when set. Exit 1 on a confirmed loss.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.bench_stats import resolve_floor_arg  # noqa: E402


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
        default=None,
        help="Per-case floor CSV (default: this platform's; 'none' for the "
        "flat --min-effect)",
    )
    p.add_argument("--floor-scale", type=float, default=1.5)
    p.add_argument("--min-effect", type=float, default=0.05)
    p.add_argument("--suite", default="gate")
    p.add_argument("--filter", default="")
    p.add_argument(
        "--total-budget", type=float, default=240.0, help="Seconds of timing"
    )
    p.add_argument("--case-budget", type=float, default=12.0)
    p.add_argument(
        "--no-confirm",
        dest="confirm",
        action="store_false",
        help="Fail on first-session losses without a confirmation session",
    )
    p.add_argument("--run-id", default="")
    p.add_argument("--output-dir", type=Path, default=Path("benchmarks_results"))
    args = p.parse_args()
    args.noise_floor = resolve_floor_arg(args.noise_floor)
    return args


def _bench(
    args: argparse.Namespace, run_id: str, *, case_filter: str, confirm: bool
) -> int:
    cmd = [
        sys.executable,
        str(ROOT / "benchmarks" / "bench_ab.py"),
        "--suite",
        args.suite,
        "--run-id",
        run_id,
        "--output-dir",
        str(args.output_dir),
        "--case-budget",
        str(args.case_budget),
        "--min-rounds",
        "12" if confirm else "8",
    ]
    if not confirm:
        cmd += ["--total-budget", str(args.total_budget)]
    if case_filter:
        cmd += ["--filter", case_filter]
    if args.baseline_results:
        cmd += ["--subject", f"candidate={args.candidate}"]
    else:
        cmd += ["--subject", f"baseline={args.baseline}"]
        cmd += ["--subject", f"candidate={args.candidate}"]
    print("[bench-gate] " + " ".join(cmd[1:]), flush=True)
    return subprocess.run(cmd, cwd=ROOT).returncode


def _compare(args: argparse.Namespace, run_dir: Path) -> set[str]:
    """Compare one gate run; write gate.md/gate_verdicts.csv; return failing cases."""
    cmd = [sys.executable, str(ROOT / "scripts" / "bench_compare.py")]
    if args.baseline_results:
        cmd += [args.baseline_results, str(run_dir), "--cand-subject", "candidate"]
    else:
        cmd += [
            str(run_dir),
            "--base-subject",
            "baseline",
            "--cand-subject",
            "candidate",
        ]
    if args.noise_floor is not None:
        cmd += ["--noise-floor", str(args.noise_floor)]
    cmd += [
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
    ]
    subprocess.run(cmd, cwd=ROOT, check=True)
    with (run_dir / "gate_verdicts.csv").open(encoding="utf-8", newline="") as fh:
        return {
            r["case_id"]
            for r in csv.DictReader(fh)
            if r.get("verdict") in ("loss", "error")
        }


def main() -> int:
    args = _parse_args()
    run_id = args.run_id or f"gate_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = args.output_dir / run_id
    rc = _bench(args, run_id, case_filter=args.filter, confirm=False)
    if rc != 0:
        print(f"[bench-gate] bench-ab failed with exit {rc}", flush=True)
        return rc
    failing = _compare(args, run_dir)
    report = (run_dir / "gate.md").read_text(encoding="utf-8")
    confirmed: set[str] = set()
    if failing and args.confirm:
        # A loss must reproduce in a fresh session that times only the
        # failing cases with more rounds; one-off contention does not.
        names = "|".join(re.escape(c) for c in sorted(failing))
        print(f"[bench-gate] confirming {len(failing)} case(s): {names}", flush=True)
        confirm_dir = args.output_dir / f"{run_id}_confirm"
        rc = _bench(args, confirm_dir.name, case_filter=f"^({names})$", confirm=True)
        if rc != 0:
            print(f"[bench-gate] confirmation bench-ab failed with exit {rc}")
            return rc
        confirmed = failing & _compare(args, confirm_dir)
        report += "\n## Confirmation session\n\n"
        report += (confirm_dir / "gate.md").read_text(encoding="utf-8")
    elif failing:
        confirmed = failing
    if confirmed:
        verdict = (
            f"FAIL: {len(confirmed)} case(s) lost beyond the noise floor or "
            f"errored{' in both sessions' if args.confirm else ''}: "
            + ", ".join(sorted(confirmed))
        )
    elif failing:
        verdict = (
            "PASS: no loss beyond the noise floor reproduced "
            f"(not confirmed: {', '.join(sorted(failing))})"
        )
    else:
        verdict = "PASS: no loss beyond the noise floor"
    report += f"\n**{verdict}**\n"
    (run_dir / "gate.md").write_text(report, encoding="utf-8")
    print(verdict, flush=True)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(f"# torchfits performance gate ({run_id})\n\n")
            fh.write(report)
    return 1 if confirmed else 0


if __name__ == "__main__":
    raise SystemExit(main())
