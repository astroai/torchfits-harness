#!/usr/bin/env python3
"""Interleaved, adaptive A/B benchmark runner.

Runs a case matrix (``benchmarks/ab_cases.py``) for one or more torchfits
subjects and, optionally, the astropy and fitsio comparators, in one session:

- every subject gets its own worker process; a wheel or pip spec is installed
  into its own venv (``--system-site-packages`` over this env, ``pip
  --no-deps``), so two torchfits builds run side by side without touching
  this env's subject, the lock, or ``PYTHONPATH``; every comparator library
  gets its own worker process too;
- each case warms every arm up, then runs rounds; a round times one batch per
  arm, and the arm order rotates by one every round (A B C / B C A / C A B),
  so drift hits every arm alike and, with three arms or more, no arm ever
  runs two batches back to back. Every batch then follows another process's
  batch: on hosts where a process that has just slept runs slower (CANFAR:
  25-45 % over a 10 ms batch), no arm is favoured. (One shared comparator
  worker with the order reversed each round left the middle comparators
  always warm and the subjects cold.)
- sampling is adaptive: rounds continue until the 95 % CI half-width of every
  arm's median is below ``--ci-target``, or the case budget or round cap is
  reached (at least ``--min-rounds`` always run);
- every sample is kept (``samples.csv.gz``, with its round number) so
  ``bench-compare`` can bootstrap paired CIs.

Output: ``<output-dir>/<run-id>/results.csv`` (one row per case and arm, the
``bench_all`` columns plus ``subject``, ``n_samples``, ``ci_lo_s``...),
``samples.csv.gz``, ``meta.json`` and, when cases report per-call metrics
(the remote suite: bytes over the network, requests, cache hit rate),
``metrics.csv`` (median per case, arm and metric). An arm whose factory
raises ``SkipArm`` is written with status ``SKIPPED`` and its reason.

Examples::

    pixi run bench-ab                                   # installed subject, gate suite
    pixi run bench-ab --suite standard --peers          # + astropy, fitsio
    pixi run bench-ab --subject base=torchfits==1.3.3 --subject cand=dist/torchfits.whl
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.ab_cases import Case, make_fixtures, suite_cases, suite_names  # noqa: E402
from benchmarks.bench_contract import make_run_id  # noqa: E402
from benchmarks.bench_stats import median_ci, rel_halfwidth  # noqa: E402
from benchmarks.config import DEFAULT_OUTPUT_DIR  # noqa: E402

AB_COLUMNS = [
    "run_id",
    "suite",
    "domain",
    "case_id",
    "case_label",
    "operation",
    "library",
    "method",
    "mode",
    "mmap_target",
    "subject",
    "status",
    "skip_reason",
    "time_s",
    "min_s",
    "ci_lo_s",
    "ci_hi_s",
    "ci_rel",
    "n_samples",
    "n_rounds",
    "host",
]

PEER_LIBRARIES = (
    "astropy",
    "fitsio",
    "cfitsio",
    "fpack",
    "funpack",
    "fitsverify",
    "imcopy",
)


def peer_libraries(case: Case) -> list[str]:
    """The comparator arms of a case: every impl except torchfits."""
    return [lib for lib in case.impls if lib != "torchfits"]


SUBJECTS_DIRNAME = "_subjects"


# --------------------------------------------------------------------------
# Subjects
# --------------------------------------------------------------------------


@dataclass
class Subject:
    name: str
    spec: str
    python: str
    info: dict[str, Any] = field(default_factory=dict)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text)[:60]


def ensure_subject(name: str, spec: str, subjects_dir: Path) -> Subject:
    """Return a :class:`Subject` whose interpreter imports the requested build.

    ``installed`` uses this env's torchfits. A wheel, path or pip spec goes
    into a venv under ``subjects_dir`` that sees this env's site-packages
    (numpy, torch, astropy...) but shadows torchfits with its own copy. Wheels
    are cached by content hash; pip specs are reinstalled every run.
    """
    if spec == "installed":
        return Subject(name, spec, sys.executable, {"source": "this env"})
    path = Path(spec).expanduser()
    info: dict[str, Any] = {}
    if path.exists():
        path = path.resolve()
        digest = _sha256(path) if path.is_file() else _slug(str(path))
        info.update({"source": str(path), "sha256": digest})
        venv = subjects_dir / f"{_slug(name)}-{digest[:12]}"
        install = str(path)
        cached = (venv / ".installed").exists()
    else:
        info["source"] = f"pip:{spec}"
        venv = subjects_dir / f"{_slug(name)}-{_slug(spec)}"
        install = spec
        # An exact release (torchfits==1.2.3) never changes: reuse its venv.
        pinned = re.fullmatch(r"torchfits==[0-9][0-9A-Za-z.+-]*", spec.strip())
        cached = bool(pinned) and (venv / ".installed").exists()
    py = venv / "bin" / "python"
    if not py.exists():
        subprocess.run(
            [
                sys.executable,
                "-m",
                "venv",
                "--system-site-packages",
                "--without-pip",
                str(venv),
            ],
            check=True,
        )
    if not cached:
        print(f"[bench-ab] installing subject {name}: {install}", flush=True)
        subprocess.run(
            [
                str(py),
                "-m",
                "pip",
                "install",
                "--no-deps",
                "--force-reinstall",
                "--quiet",
                "--disable-pip-version-check",
                install,
            ],
            check=True,
        )
        info.update(_match_torch(py, venv))
        if path.exists() or re.fullmatch(r"torchfits==[0-9][0-9A-Za-z.+-]*", spec):
            (venv / ".installed").write_text(install + "\n")
    where = subprocess.run(
        [str(py), "-c", "import torchfits; print(torchfits.__file__)"],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "KMP_DUPLICATE_LIB_OK": "TRUE"},
    ).stdout.strip()
    if not Path(where).resolve().is_relative_to(venv.resolve()):
        raise SystemExit(
            f"subject {name}: {py} imports torchfits from {where}, not from its venv"
        )
    return Subject(name, spec, str(py), info)


#: Where a subject venv gets the torch its release was built for (CPU wheels).
TORCH_INDEX = os.environ.get(
    "TORCHFITS_BENCH_TORCH_INDEX", "https://download.pytorch.org/whl/cpu"
)


def _match_torch(py: Path, venv: Path) -> dict[str, Any]:
    """Give a subject venv the torch its torchfits release requires.

    Releases before 1.3 pin the torch minor they were compiled against (1.0
    to 1.2: ``torch>=2.13,<2.14``) and refuse to import under another one.
    When this env's torch does not satisfy the installed release's
    ``Requires-Dist: torch``, the matching CPU wheel is installed into the
    subject venv only (``--no-deps``; torch's pure-Python dependencies come
    from this env), so this env's torch is untouched. ``meta.json`` records
    which torch each subject ran with.
    """
    probe = (
        "import importlib.metadata as m, json\n"
        "req=[r for r in (m.requires('torchfits') or []) "
        "if r.split(';')[0].strip().startswith('torch') and 'extra' not in r]\n"
        "print(json.dumps([r.split(';')[0].strip() for r in req]))"
    )
    env = {**os.environ, "KMP_DUPLICATE_LIB_OK": "TRUE"}
    reqs = json.loads(
        subprocess.run(
            [str(py), "-c", probe], check=True, capture_output=True, text=True, env=env
        ).stdout
    )
    torch_req = next((r for r in reqs if re.match(r"torch\b(?!-)", r)), "")
    if not torch_req:
        return {}
    from packaging.requirements import Requirement

    req = Requirement(torch_req)
    import importlib.metadata as md

    have = md.version("torch").split("+")[0]
    if req.specifier.contains(have, prereleases=True):
        return {"torch_requirement": torch_req}
    print(
        f"[bench-ab] {venv.name}: needs {torch_req}, this env has torch {have}; "
        f"installing the CPU wheel into the subject venv from {TORCH_INDEX}",
        flush=True,
    )
    subprocess.run(
        [
            str(py),
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--quiet",
            "--disable-pip-version-check",
            "--index-url",
            TORCH_INDEX,
            f"torch{req.specifier}",
        ],
        check=True,
    )
    return {"torch_requirement": torch_req, "torch_installed_in_venv": True}


def parse_subjects(values: list[str]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for raw in values or ["installed=installed"]:
        if "=" in raw:
            name, spec = raw.split("=", 1)
        else:
            name, spec = (raw if raw == "installed" else f"s{len(out) + 1}"), raw
        if not name or any(n == name for n, _ in out):
            raise SystemExit(f"--subject names must be unique and non-empty: {raw!r}")
        out.append((name, spec))
    return out


# --------------------------------------------------------------------------
# Workers
# --------------------------------------------------------------------------


class Worker:
    def __init__(
        self, label: str, python: str, fixtures: Path, libs: list[str], log: IO[str]
    ):
        self.label = label
        env = {**os.environ, "KMP_DUPLICATE_LIB_OK": "TRUE"}
        self.proc = subprocess.Popen(
            [python, "-m", "benchmarks.ab_worker", str(fixtures), ",".join(libs)],
            cwd=ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            text=True,
            bufsize=1,
            env=env,
        )

    def call(self, **req: Any) -> dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"worker {self.label} exited (see its log)")
        return json.loads(line)

    def close(self) -> None:
        try:
            self.call(op="quit")
        except Exception:
            pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()


@dataclass
class Arm:
    subject: str  # torchfits subject name, or "" for a comparator
    library: str
    worker: Worker
    samples: list[float] = field(default_factory=list)
    rounds: list[int] = field(default_factory=list)
    error: str = ""
    skip: str = ""
    batch: int = 1
    metrics: list[dict[str, float]] = field(default_factory=list)

    @property
    def label(self) -> str:
        return self.subject or self.library


# --------------------------------------------------------------------------
# Schedule
# --------------------------------------------------------------------------


def _batch_size(per_call_s: float, args: argparse.Namespace) -> int:
    est = max(per_call_s, 1e-7)
    return int(min(args.max_batch, max(1, math.ceil(args.batch_s / est))))


def run_case(
    case: Case,
    arms: list[Arm],
    *,
    args: argparse.Namespace,
    budget_s: float,
    case_index: int,
) -> int:
    """Warm up, then run alternating rounds until converged or out of budget."""
    for arm in arms:
        r = arm.worker.call(
            op="prepare", case=case.case_id, lib=arm.library, warmup=args.warmup
        )
        if not r.get("ok"):
            if r.get("skip"):
                arm.skip = str(r["skip"])
            else:
                arm.error = str(r.get("error"))
            continue
        arm.batch = _batch_size(float(r["est_s"]), args)
    live = [a for a in arms if not a.error and not a.skip]
    # Fixed per-case base order (rotated by case index) so no arm always leads.
    k = case_index % max(1, len(live))
    base = live[k:] + live[:k]
    t0 = time.perf_counter()
    rnd = 0
    while live:
        shift = rnd % len(base) if base else 0
        order = base[shift:] + base[:shift]
        for arm in order:
            r = arm.worker.call(
                op="time", case=case.case_id, lib=arm.library, n=arm.batch
            )
            if not r.get("ok"):
                arm.error = str(r.get("error"))
                continue
            arm.samples.extend(r["samples"])
            arm.rounds.extend([rnd] * len(r["samples"]))
            arm.metrics.extend(r.get("metrics", []))
        live = [a for a in live if not a.error]
        base = [a for a in base if not a.error]
        for arm in live:
            # Re-size batches from measured medians: the warmup estimate
            # includes first-call costs.
            med = sorted(arm.samples)[len(arm.samples) // 2]
            arm.batch = _batch_size(med, args)
        rnd += 1
        if rnd < args.min_rounds:
            continue
        elapsed = time.perf_counter() - t0
        if elapsed >= budget_s or rnd >= args.max_rounds:
            break
        if all(
            rel_halfwidth(a.samples) <= args.ci_target
            or len(a.samples) >= args.max_samples
            for a in live
        ):
            break
    for arm in arms:
        if not arm.error and not arm.skip:
            arm.worker.call(op="release", case=case.case_id, lib=arm.library)
    return rnd


def _row(
    run_id: str, suite: str, case: Case, arm: Arm, n_rounds: int, host: str
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "run_id": run_id,
        "suite": f"ab:{suite}",
        "domain": case.domain,
        "case_id": case.case_id,
        "case_label": case.label,
        "operation": case.operation,
        "library": arm.library,
        "method": arm.library,
        "mode": "default",
        "mmap_target": "auto",
        "subject": arm.subject,
        "host": host,
    }
    if arm.skip:
        row.update(status="SKIPPED", skip_reason=arm.skip)
        return row
    if arm.error or not arm.samples:
        row.update(status="ERROR", skip_reason=arm.error or "no samples")
        return row
    med, lo, hi = median_ci(arm.samples)
    row.update(
        status="OK",
        skip_reason="",
        time_s=f"{med:.9g}",
        min_s=f"{min(arm.samples):.9g}",
        ci_lo_s=f"{lo:.9g}",
        ci_hi_s=f"{hi:.9g}",
        ci_rel=f"{(hi - lo) / 2 / med:.4f}",
        n_samples=len(arm.samples),
        n_rounds=n_rounds,
    )
    return row


METRIC_COLUMNS = [
    "case_id",
    "subject",
    "library",
    "metric",
    "median",
    "min",
    "max",
    "n",
]


def _metric_rows(case: Case, arm: Arm) -> list[dict[str, Any]]:
    """Median, min and max per metric over an arm's timed calls."""
    out = []
    keys = sorted({k for m in arm.metrics for k in m})
    for k in keys:
        vals = sorted(float(m[k]) for m in arm.metrics if k in m)
        out.append(
            {
                "case_id": case.case_id,
                "subject": arm.subject,
                "library": arm.library,
                "metric": k,
                "median": f"{vals[len(vals) // 2]:.6g}",
                "min": f"{vals[0]:.6g}",
                "max": f"{vals[-1]:.6g}",
                "n": len(vals),
            }
        )
    return out


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--suite", default="gate", choices=suite_names())
    p.add_argument("--filter", default="", help="Regex on case_id")
    p.add_argument(
        "--subject",
        action="append",
        default=[],
        metavar="NAME=SPEC",
        help=(
            "A torchfits subject: SPEC is 'installed' (this env), a wheel or "
            "directory path, or a pip spec such as torchfits==1.3.3. Repeat "
            "for interleaved subjects (default: installed=installed)"
        ),
    )
    p.add_argument(
        "--peers",
        action="store_true",
        help=(
            "Also time the comparators (astropy, fitsio, CFITSIO direct and, "
            "for the cli cases, fpack/funpack/fitsverify/imcopy; the remote "
            "suite's workflows), each in its own worker process"
        ),
    )
    p.add_argument(
        "--ci-target",
        type=float,
        default=0.02,
        help="Relative 95%% CI half-width of each median",
    )
    p.add_argument("--case-budget", type=float, default=6.0, help="Seconds per case")
    p.add_argument(
        "--total-budget",
        type=float,
        default=0.0,
        help="Seconds for the whole matrix; shrinks case budgets to fit (0: off)",
    )
    p.add_argument("--min-rounds", type=int, default=6)
    p.add_argument("--max-rounds", type=int, default=400)
    p.add_argument("--max-samples", type=int, default=4000, help="Per arm and case")
    p.add_argument(
        "--batch-s", type=float, default=0.01, help="Target seconds per batch"
    )
    p.add_argument("--max-batch", type=int, default=200)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument(
        "--threads", type=int, default=0, help="torch threads in workers (0: default)"
    )
    p.add_argument("--run-id", default="")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument(
        "--fixtures-dir", type=Path, default=None, help="Reuse fixtures here"
    )
    p.add_argument(
        "--subjects-dir",
        type=Path,
        default=None,
        help=f"Subject venvs (default: <output-dir>/{SUBJECTS_DIRNAME})",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    cases = suite_cases(args.suite, args.filter)
    if not cases:
        raise SystemExit(f"no cases in suite {args.suite!r} match {args.filter!r}")
    run_id = args.run_id or f"ab_{args.suite}_{make_run_id()}"
    run_dir = args.output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    subjects_dir = args.subjects_dir or (args.output_dir / SUBJECTS_DIRNAME)
    subjects = [
        ensure_subject(name, spec, subjects_dir)
        for name, spec in parse_subjects(args.subject)
    ]
    own_fixtures = args.fixtures_dir is None
    fixtures = args.fixtures_dir or Path(tempfile.mkdtemp(prefix="torchfits_ab_fx_"))
    print(
        f"[bench-ab] run_id={run_id} suite={args.suite} cases={len(cases)}", flush=True
    )
    print(f"[bench-ab] fixtures={fixtures}", flush=True)
    make_fixtures(fixtures, {c.fixture for c in cases})

    if args.threads > 0:
        os.environ["TORCHFITS_BENCH_THREADS"] = str(args.threads)
    log = (run_dir / "workers.log").open("w", encoding="utf-8")
    workers: dict[str, Worker] = {}
    meta: dict[str, Any] = {
        "run_id": run_id,
        "suite": args.suite,
        "settings": {
            k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
        },
        "subjects": {},
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    host = f"{platform.system()}-{platform.machine()}"
    try:
        for s in subjects:
            workers[s.name] = Worker(s.name, s.python, fixtures, ["torchfits"], log)
            hello = workers[s.name].call(op="hello")
            meta["subjects"][s.name] = {"spec": s.spec, **s.info, **hello["versions"]}
            print(
                f"[bench-ab] subject {s.name}: torchfits "
                f"{hello['versions'].get('torchfits')} "
                f"({hello['versions'].get('torchfits_file')})",
                flush=True,
            )
        from benchmarks.comparators import UNAVAILABLE

        meta["comparators_unavailable"] = UNAVAILABLE
        if args.peers:
            print(
                "[bench-ab] comparators with no driver here: "
                + ", ".join(sorted(UNAVAILABLE)),
                flush=True,
            )
            meta["peers"] = {}
            for lib in sorted({lib for c in cases for lib in peer_libraries(c)}):
                workers[f"peer:{lib}"] = Worker(
                    lib, sys.executable, fixtures, [lib], log
                )
                meta["peers"].update(
                    workers[f"peer:{lib}"].call(op="hello")["versions"]
                )

        rows: list[dict[str, Any]] = []
        metric_rows: list[dict[str, Any]] = []
        sample_path = run_dir / "samples.csv.gz"
        t_start = time.perf_counter()
        with gzip.open(sample_path, "wt", encoding="utf-8", newline="") as sfh:
            sw = csv.writer(sfh, lineterminator="\n")
            sw.writerow(["case_id", "subject", "library", "round", "time_s"])
            for i, case in enumerate(cases):
                arms = [Arm(s.name, "torchfits", workers[s.name]) for s in subjects]
                if args.peers:
                    arms += [
                        Arm("", lib, workers[f"peer:{lib}"])
                        for lib in peer_libraries(case)
                    ]
                budget = args.case_budget
                if args.total_budget > 0:
                    left = args.total_budget - (time.perf_counter() - t_start)
                    budget = max(0.5, min(budget, left / (len(cases) - i)))
                n_rounds = run_case(
                    case, arms, args=args, budget_s=budget, case_index=i
                )
                parts = []
                for arm in arms:
                    rows.append(_row(run_id, args.suite, case, arm, n_rounds, host))
                    for v, r in zip(arm.samples, arm.rounds):
                        sw.writerow(
                            [case.case_id, arm.subject, arm.library, r, f"{v:.9g}"]
                        )
                    if arm.metrics:
                        metric_rows += _metric_rows(case, arm)
                    if arm.skip:
                        parts.append(f"{arm.label}=SKIPPED")
                    elif arm.error:
                        parts.append(f"{arm.label}=ERROR({arm.error[:60]})")
                    else:
                        med = sorted(arm.samples)[len(arm.samples) // 2]
                        parts.append(
                            f"{arm.label}={med * 1e3:.4g}ms±{rel_halfwidth(arm.samples) * 100:.1f}%"
                            f"(n={len(arm.samples)})"
                        )
                print(
                    f"[bench-ab] {i + 1}/{len(cases)} {case.case_id} rounds={n_rounds} "
                    + " ".join(parts),
                    flush=True,
                )
    finally:
        for w in workers.values():
            w.close()
        log.close()
        if own_fixtures:
            shutil.rmtree(fixtures, ignore_errors=True)

    meta["elapsed_s"] = round(time.perf_counter() - t_start, 1)
    with (run_dir / "results.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh, fieldnames=AB_COLUMNS, extrasaction="ignore", lineterminator="\n"
        )
        w.writeheader()
        w.writerows(rows)
    if metric_rows:
        with (run_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=METRIC_COLUMNS, lineterminator="\n")
            w.writeheader()
            w.writerows(metric_rows)
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"[bench-ab] wrote {run_dir / 'results.csv'} ({meta['elapsed_s']} s)",
        flush=True,
    )
    errors = [r for r in rows if r["status"] == "ERROR"]
    return 1 if errors and len(errors) == len(rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
