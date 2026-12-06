"""Why does a full table read lose to 1.3.3 on some CANFAR hosts?

The scorecard case table_large_read (200k rows x 8 columns, 8.4 MB, read by
``torchfits.read(..., mode="table", use_cache=False, cache_capacity=0)``)
took 2.60 and 2.62 ms with 1.4.0rc4 (rc4r7) in both CANFAR scorecard
sessions, against 1.71-1.85 ms for 1.3.3; earlier sessions of the candidate
took 1.05-1.38 ms, or 2.41. GitHub runners and macOS show no loss. The
candidate allocates every column in one 8.4 MB block (1.3.3: one allocation
per column, 0.4-1.6 MB each), so whether glibc serves that block from a
fresh mapping (a minor fault per page on every call) or from reused heap
memory depends on the process's allocation history.

Each measurement runs in a fresh process (subject x allocator setting x
repeat): warm-up calls, then ``--calls`` timed calls, each with its minor
and major page faults (getrusage). The process also times a write to a
fresh 8.4 MB buffer (the cost of faulting it in on this host). The host's
transparent hugepage settings, glibc and kernel are recorded.

    python scripts/probe_table.py --subject candidate=python \\
        --subject r133=/path/to/venv/bin/python --out probe.jsonl
"""

from __future__ import annotations

import argparse
import json
import mmap
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

# MALLOC_*_ variables are glibc's own; each setting runs in its own process.
SETTINGS: dict[str, dict[str, str]] = {
    "default": {},
    # Heap only below 32 MB and never trimmed: no fresh pages after warm-up.
    "heap": {
        "MALLOC_MMAP_THRESHOLD_": str(32 << 20),
        "MALLOC_TRIM_THRESHOLD_": str(64 << 20),
    },
    # Every large block mapped fresh on every call: the slow mode, forced.
    "mmap": {"MALLOC_MMAP_THRESHOLD_": str(128 << 10)},
    # glibc >= 2.35: madvise(MADV_HUGEPAGE) on malloc's mappings.
    "thp": {"GLIBC_TUNABLES": "glibc.malloc.hugetlb=1"},
}


def _read(path: str) -> str:
    try:
        return Path(path).read_text().strip()
    except OSError as exc:
        return f"unreadable: {exc}"


def host() -> dict[str, object]:
    try:
        glibc = subprocess.run(
            ["ldd", "--version"], capture_output=True, text=True, check=False
        ).stdout.splitlines()[0]
    except (OSError, IndexError):
        glibc = "unknown"
    return {
        "kernel": platform.release(),
        "machine": platform.machine(),
        "glibc": glibc,
        "thp_enabled": _read("/sys/kernel/mm/transparent_hugepage/enabled"),
        "thp_defrag": _read("/sys/kernel/mm/transparent_hugepage/defrag"),
        "cpu_max": _read("/sys/fs/cgroup/cpu.max"),
        "cpus": os.cpu_count(),
    }


def child(path: str, calls: int, warmup: int) -> dict[str, object]:
    import resource

    import numpy as np
    import torchfits

    def faults() -> tuple[int, int]:
        r = resource.getrusage(resource.RUSAGE_SELF)
        return r.ru_minflt, r.ru_majflt

    def call() -> None:
        torchfits.read(path, hdu=1, mode="table", use_cache=False, cache_capacity=0)

    for _ in range(warmup):
        call()
    times, minflt, majflt = [], [], []
    for _ in range(calls):
        f0 = faults()
        t0 = time.perf_counter()
        call()
        t1 = time.perf_counter()
        f1 = faults()
        times.append(t1 - t0)
        minflt.append(f1[0] - f0[0])
        majflt.append(f1[1] - f0[1])
    # Faulting in 8.4 MB of fresh anonymous memory on this host (its own
    # mapping, so no allocator can hand back pages already resident).
    touch = []
    for _ in range(5):
        m = mmap.mmap(-1, 8_400_000)
        buf = np.frombuffer(m, dtype=np.uint8)
        f0 = faults()
        t0 = time.perf_counter()
        buf[::4096] = 1
        t1 = time.perf_counter()
        touch.append((t1 - t0, faults()[0] - f0[0]))
        del buf
        m.close()
    return {
        "torchfits": torchfits.__version__,
        "times_ms": [round(t * 1e3, 4) for t in times],
        "median_ms": statistics.median(times) * 1e3,
        "min_ms": min(times) * 1e3,
        "minflt_median": statistics.median(minflt),
        "minflt_max": max(minflt),
        "majflt_total": sum(majflt),
        "touch_8mb": [(round(t * 1e3, 4), n) for t, n in touch],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--subject", action="append", default=[], help="LABEL=PYTHON")
    ap.add_argument("--fixtures-dir", default="probe-table-fixtures")
    ap.add_argument("--settings", default=",".join(SETTINGS))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--calls", type=int, default=40)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--out", default="probe_table.jsonl")
    ap.add_argument("--child", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.child:
        print(json.dumps(child(args.child, args.calls, args.warmup)))
        return 0

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from benchmarks.ab_cases import fixture_path, make_fixtures

    root = Path(args.fixtures_dir)
    make_fixtures(root, {"table_200k"})
    table = str(fixture_path(root, "table_200k"))
    subjects = [s.split("=", 1) for s in args.subject] or [
        ["candidate", sys.executable]
    ]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        f.write(
            json.dumps(
                {"host": host(), "table": table, "bytes": os.path.getsize(table)}
            )
            + "\n"
        )
    rc = 0
    # Interleave subjects and settings within each repeat, so a host-level
    # speed shift lands on every arm alike.
    for rep in range(args.repeats):
        for setting in args.settings.split(","):
            for label, python in subjects:
                env = {
                    k: v for k, v in os.environ.items() if not k.startswith("MALLOC_")
                }
                env.pop("GLIBC_TUNABLES", None)
                env.update(SETTINGS[setting])
                r = subprocess.run(
                    [
                        python,
                        __file__,
                        "--child",
                        table,
                        "--calls",
                        str(args.calls),
                        "--warmup",
                        str(args.warmup),
                    ],
                    capture_output=True,
                    text=True,
                    env=env,
                    check=False,
                )
                row: dict[str, object] = {
                    "subject": label,
                    "setting": setting,
                    "repeat": rep,
                }
                if r.returncode != 0:
                    row["error"] = r.stderr[-2000:]
                    rc = 1
                else:
                    row.update(json.loads(r.stdout.strip().splitlines()[-1]))
                with out.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                print(
                    f"{label:10s} {setting:8s} rep {rep}: "
                    + (
                        f"median {row['median_ms']:.3f} ms, min {row['min_ms']:.3f} ms, "
                        f"{row['minflt_median']:.0f} minor faults/call"
                        if "error" not in row
                        else "ERROR " + str(row["error"])[-300:]
                    ),
                    flush=True,
                )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
