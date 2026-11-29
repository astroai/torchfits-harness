#!/usr/bin/env python3
"""``pixi run bench-remote``: the remote lane end to end (plan H10).

1. builds the dataset tier (``benchmarks.remote.datasets``),
2. starts the throttled HTTP server, MinIO and the throttling proxy
   (``benchmarks.remote.servers``) with the network profile,
3. runs the ``remote`` suite through ``bench_ab`` (interleaved rounds,
   adaptive CIs, every comparator arm, SKIPPED arms with their reason),
4. gives per-case verdicts with ``bench_compare --peers`` (torchfits vs the
   fastest alternative workflow, against the noise floor), and
5. writes ``remote.md`` next to the run: the verdicts, then per case and arm
   the median time, MB/s, items/s, bytes over the network, requests and the
   cache hit rate, the comparator inventory and, with ``--faults``, the RC-7
   fault matrix.

Examples::

    pixi run bench-remote                         # ci tier, wan profile
    pixi run bench-remote --profile lan --filter 'http_'
    pixi run bench-remote --subject cand=dist/torchfits-*.whl
    pixi run bench-remote --list                  # cases, arms, comparators
    pixi run bench-remote --faults --filter '^$'  # only the fault matrix
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.bench_contract import make_run_id  # noqa: E402
from benchmarks.config import DEFAULT_OUTPUT_DIR  # noqa: E402
from benchmarks.remote import datasets, tools  # noqa: E402
from benchmarks.remote.servers import RemoteStack  # noqa: E402

# Credentials of the host must never reach the local servers' clients.
_SCRUB = (
    "AWS_SESSION_TOKEN",
    "AWS_SECURITY_TOKEN",
    "AWS_PROFILE",
    "AWS_DEFAULT_PROFILE",
)


def _args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--tier", default="ci", choices=sorted(datasets.TIERS))
    p.add_argument("--data-dir", type=Path, default=Path("benchmarks_data/remote"))
    p.add_argument(
        "--profile",
        default="wan",
        help="lan|wan|slow or latency_ms=..,bandwidth_mbps=..",
    )
    p.add_argument("--no-s3", action="store_true", help="Skip MinIO and the S3 cases")
    p.add_argument("--filter", default="", help="Regex on case_id")
    p.add_argument("--subject", action="append", default=[], metavar="NAME=SPEC")
    p.add_argument("--run-id", default="")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--case-budget", type=float, default=20.0)
    p.add_argument("--total-budget", type=float, default=0.0)
    p.add_argument("--min-rounds", type=int, default=6)
    p.add_argument("--max-rounds", type=int, default=40)
    p.add_argument("--ci-target", type=float, default=0.03)
    p.add_argument("--noise-floor", type=Path, default=None)
    p.add_argument(
        "--faults", action="store_true", help="Also run the RC-7 fault matrix"
    )
    p.add_argument(
        "--list", action="store_true", help="List cases and comparators, then exit"
    )
    p.add_argument(
        "--external",
        action="store_true",
        help="Real endpoints from TFH_REMOTE_* (CANFAR, HPC, cloud); start no servers",
    )
    return p.parse_args(argv)


def _list() -> int:
    from benchmarks.remote.cases import describe

    print("| case | operation | arms | task |\n|---|---|---|---|")
    for d in describe():
        print(f"| `{d['case_id']}` | {d['operation']} | {d['arms']} | {d['label']} |")
    print("\n| comparator | version / availability |\n|---|---|")
    for k, v in tools.inventory().items():
        print(f"| {k} | {v} |")
    return 0


def _load_compare() -> Any:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "bench_compare", ROOT / "scripts" / "bench_compare.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _fmt_s(v: float) -> str:
    return f"{v * 1e3:.1f} ms" if v < 10 else f"{v:.2f} s"


def metrics_table(run_dir: Path) -> str:
    """Per case and arm: time, throughput, network bytes, requests, hit rate."""
    results = _read_csv(run_dir / "results.csv")
    metrics: dict[tuple[str, str, str], dict[str, float]] = {}
    for m in _read_csv(run_dir / "metrics.csv"):
        key = (m["case_id"], m["subject"], m["library"])
        metrics.setdefault(key, {})[m["metric"]] = float(m["median"])
    lines = [
        "| case | arm | median | MB/s | items/s | net MB | requests | hit rate | status |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        arm = (
            r["library"]
            if r["library"] != "torchfits"
            else f"torchfits ({r['subject']})"
        )
        if r["status"] != "OK":
            lines.append(
                f"| {r['case_id']} | {arm} |  |  |  |  |  |  | {r['status']}: {r['skip_reason'][:90]} |"
            )
            continue
        t = float(r["time_s"])
        m = metrics.get((r["case_id"], r["subject"], r["library"]), {})
        payload = m.get("payload_bytes", 0.0)
        items = m.get("items", 0.0)
        req = m.get("requests", m.get("connections"))
        hit = m.get("cache_hit_rate")
        lines.append(
            "| "
            + " | ".join(
                [
                    r["case_id"],
                    arm,
                    _fmt_s(t),
                    f"{payload / t / 1e6:.1f}" if payload else "",
                    f"{items / t:.0f}" if items > 1 else "",
                    f"{m['net_bytes'] / 1e6:.2f}" if "net_bytes" in m else "",
                    f"{req:.0f}" if req is not None else "",
                    f"{hit:.2f}" if hit is not None else "",
                    "OK",
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def _fault_matrix(data: Path, work: Path) -> str:
    from benchmarks.remote.faults import render, run_matrix
    from benchmarks.remote.httpserver import RemoteHTTPServer

    srv = RemoteHTTPServer(data).start()  # unthrottled, its own server
    try:
        rel = datasets.load_manifest(data)["files"]["big_f32"]["path"]
        rows = run_matrix(srv.url, data, rel, work)
    finally:
        srv.stop()
    (work / "faults.json").write_text(json.dumps(rows, indent=2) + "\n")
    return render(rows)


def _external_env(data: Path, no_s3: bool) -> None:
    """Real endpoints: the dataset is already there (scripts/remote_lane_upload.sh).

    Reads ``TFH_REMOTE_HTTP`` (an HTTP(S) base URL holding the tier),
    ``TFH_REMOTE_S3_BUCKET`` (+ optional ``TFH_REMOTE_S3_ENDPOINT``,
    ``TFH_REMOTE_S3_PREFIX``; credentials from the standard AWS variables or
    profile chain) and ``TFH_REMOTE_VOS`` (a ``vos:`` container). Cases whose
    source is not configured are SKIPPED with the variable to set.
    """
    os.environ["TFH_REMOTE_EXTERNAL"] = "1"
    os.environ["TFH_REMOTE_DATA"] = str(data)
    os.environ.setdefault("TFH_REMOTE_PROFILE", "external")
    if no_s3:
        os.environ["TFH_REMOTE_S3_SKIP"] = "S3 disabled (--no-s3)"
    elif not os.environ.get("TFH_REMOTE_S3_BUCKET"):
        os.environ["TFH_REMOTE_S3_SKIP"] = "TFH_REMOTE_S3_BUCKET unset"


def main(argv: list[str] | None = None) -> int:
    args = _args(argv)
    if args.list:
        return _list()
    from benchmarks import bench_ab

    data = (args.data_dir / args.tier).resolve()
    print(f"[bench-remote] dataset {args.tier} in {data}", flush=True)
    datasets.build(data, args.tier)
    if not args.external:
        for k in _SCRUB:
            os.environ.pop(k, None)
    run_id = args.run_id or f"remote_{args.tier}_{make_run_id()}"
    run_dir = args.output_dir / run_id
    out: list[str] = [
        f"# Remote lane: {run_id}",
        "",
        f"Tier `{args.tier}`, network profile `{args.profile}`. Every arm runs "
        "interleaved in one session (bench-ab); cold arms empty their caches "
        "before every timed call, warm arms fill them once.",
        "",
    ]
    rc = 0
    stack_cm: Any = (
        contextlib.nullcontext()
        if args.external
        else RemoteStack(data, profile=args.profile, s3=not args.no_s3)
    )
    with stack_cm as stack:
        if stack is not None:
            os.environ.update(stack.env)
        else:
            _external_env(data, args.no_s3)
            out[2] = (
                f"Tier `{args.tier}`, real endpoints (`--external`): network "
                "bytes and requests are not counted."
            )
        print(
            f"[bench-remote] HTTP {os.environ.get('TFH_REMOTE_HTTP', '(none)')}",
            flush=True,
        )
        if os.environ.get("TFH_REMOTE_S3_SKIP"):
            print(
                f"[bench-remote] S3 skipped: {os.environ['TFH_REMOTE_S3_SKIP']}",
                flush=True,
            )
        else:
            print(
                f"[bench-remote] S3 {os.environ.get('TFH_REMOTE_S3_ENDPOINT') or 'AWS default'}",
                flush=True,
            )
        ab = [
            "--suite", "remote",
            "--peers",
            "--run-id", run_id,
            "--output-dir", str(args.output_dir),
            "--fixtures-dir", str(data),
            "--case-budget", str(args.case_budget),
            "--total-budget", str(args.total_budget),
            "--min-rounds", str(args.min_rounds),
            "--max-rounds", str(args.max_rounds),
            "--ci-target", str(args.ci_target),
            "--warmup", "1",
        ]  # fmt: skip
        if args.filter:
            ab += ["--filter", args.filter]
        for s in args.subject:
            ab += ["--subject", s]
        ran = True
        try:
            rc = bench_ab.main(ab)
        except SystemExit as exc:  # no cases match the filter
            if args.faults and "no cases" in str(exc):
                ran = False
                run_dir.mkdir(parents=True, exist_ok=True)
            else:
                raise
        if ran:
            bench_compare = _load_compare()
            cmp_args = [
                str(run_dir),
                "--peers",
                "--markdown", str(run_dir / "verdicts.md"),
                "--csv", str(run_dir / "verdicts.csv"),
                "--show", "50",
            ]  # fmt: skip
            subjects = [s.split("=", 1)[0] for s in args.subject] or ["installed"]
            cmp_args += ["--cand-subject", subjects[-1]]
            if args.noise_floor:
                cmp_args += ["--noise-floor", str(args.noise_floor)]
            try:
                bench_compare.main(cmp_args)
                out += [(run_dir / "verdicts.md").read_text(), ""]
            except SystemExit as exc:
                out += [f"No verdicts: {exc}", ""]
            out += ["## Per arm", "", metrics_table(run_dir), ""]
        if args.faults:
            with tempfile.TemporaryDirectory(prefix="tfh_faults_") as work:
                out += [
                    "## Fault matrix (RC-7)",
                    "",
                    _fault_matrix(data, Path(work)),
                    "",
                ]
    meta = run_dir / "meta.json"
    if meta.is_file():
        m = json.loads(meta.read_text())
        out += ["## Comparators", "", "| arm | version |", "|---|---|"]
        for k, v in sorted((m.get("peers") or {}).items()):
            if k not in ("python", "executable", "platform", "torch", "torch_threads"):
                out.append(f"| {k} | {v} |")
        for k, v in tools.UNAVAILABLE.items():
            out.append(f"| {k} | unavailable: {v} |")
        out.append("")
    report = "\n".join(out)
    (run_dir / "remote.md").write_text(report + "\n", encoding="utf-8")
    print(report)
    print(f"[bench-remote] wrote {run_dir / 'remote.md'}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
