"""Decompose a filtered table read for one torchfits install (a CANFAR probe).

Times, on the scorecard's ``table_200k`` fixture: ``where MAG > 25`` with
``mmap=True`` and ``mmap=False``, and the plain one-column read it filters,
with the minor page faults each call takes (``getrusage``). The mmap read is
also timed as bench_ab's workers time it (``_ab``: batches of 7 calls after a
``gc.collect()``), in batches after a 10 ms idle gap (``_gap``), and plain
and A/B-style again once the A/B case registry is imported (``_reg``), to
tell the host from the harness's timing pattern. Run it under two installs in one session to see which part of a
filtered read differs between them on a given host:

    python scripts/probe_where.py --fixtures DIR [--repeat N] [--out FILE] [--label NAME]

With ``--suite keep`` it times instead ``where`` on 200k- and 1M-row tables
of eight mixed columns at about 6%, 50% and 93% keep, on a float64 and an
int32 column (``keep_<rows>_<dtype>_<keep>``): how the native scan's cost
follows the hit rate.

Prints and appends JSON lines: subject label, torchfits version, pool
setting, operation, median ms, minor faults per call.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.ab_cases import FIXTURES, fixture_path  # noqa: E402


def _timed(fn, n: int) -> tuple[float, float]:
    for _ in range(10):
        fn()
    times = []
    f0 = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
    for _ in range(n):
        a = time.perf_counter()
        fn()
        times.append(time.perf_counter() - a)
    faults = resource.getrusage(resource.RUSAGE_SELF).ru_minflt - f0
    return statistics.median(times) * 1e3, faults / n


def _timed_ab(fn, n: int, batch: int = 7, gap_s: float = 0.0) -> tuple[float, float]:
    """bench_ab's pattern: gc.collect(), gc off, a short batch, repeat.

    With ``gap_s`` the batches are separated by an idle sleep instead of the
    collection: the pool's threads go idle without the GC's memory traffic.
    """
    import gc

    fn()
    times = []
    f0 = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
    while len(times) < n:
        if gap_s:
            time.sleep(gap_s)
        else:
            gc.collect()
        gc.disable()
        try:
            for _ in range(batch):
                a = time.perf_counter()
                fn()
                times.append(time.perf_counter() - a)
        finally:
            gc.enable()
    faults = resource.getrusage(resource.RUSAGE_SELF).ru_minflt - f0
    return statistics.median(times) * 1e3, faults / len(times)


KEEP_ROWS = (200_000, 1_000_000)
# (column, predicate, label): N(0,1) float64 and Uniform(-1e6, 1e6) int32.
KEEP_PREDICATES = (
    ("X", "X > 1.5", "f8_7pct"),
    ("X", "X > 0.0", "f8_50pct"),
    ("X", "X > -1.5", "f8_93pct"),
    ("I", "I > 900000", "i4_5pct"),
    ("I", "I > 0", "i4_50pct"),
    ("I", "I > -900000", "i4_95pct"),
)


def _keep_table(root: Path, nrows: int) -> Path:
    """Eight mixed columns, seeded; written once and shared by every subject."""
    path = root / f"keep_{nrows}.fits"
    if path.exists():
        return path
    import numpy as np
    from astropy.io import fits

    rng = np.random.default_rng(nrows)
    cols = [
        fits.Column("X", "D", array=rng.standard_normal(nrows)),
        fits.Column(
            "I", "J", array=rng.integers(-1_000_000, 1_000_000, nrows, dtype=np.int32)
        ),
        fits.Column("A", "E", array=rng.standard_normal(nrows).astype(np.float32)),
        fits.Column("B", "K", array=rng.integers(0, 1 << 40, nrows)),
        fits.Column("C", "I", array=rng.integers(-1000, 1000, nrows, dtype=np.int16)),
        fits.Column("D", "D", array=rng.standard_normal(nrows)),
        fits.Column("E", "J", array=rng.integers(0, 100, nrows, dtype=np.int32)),
        fits.Column("F", "E", array=rng.uniform(0, 1, nrows).astype(np.float32)),
    ]
    tmp = path.with_suffix(".tmp")
    fits.BinTableHDU.from_columns(cols).writeto(tmp, overwrite=True)
    tmp.rename(path)
    return path


def _keep_ops(root: Path) -> dict:
    import torchfits

    ops = {}
    for nrows in KEEP_ROWS:
        p = str(_keep_table(root, nrows))
        for col, pred, label in KEEP_PREDICATES:
            ops[f"keep_{nrows // 1000}k_{label}"] = lambda p=p, col=col, pred=pred: (
                torchfits.table.read_torch(
                    p, hdu=1, columns=[col], where=pred, cache_capacity=0, mmap=False
                )
            )
    return ops


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fixtures", type=Path, required=True)
    ap.add_argument("--repeat", type=int, default=300)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--label", default=None, help="subject name (default: version)")
    ap.add_argument("--suite", choices=("where", "keep"), default="where")
    args = ap.parse_args()

    import torchfits

    args.fixtures.mkdir(parents=True, exist_ok=True)

    def emit(op: str, timer, fn) -> None:
        try:
            ms, faults = timer(fn, args.repeat)
        except Exception as exc:  # an install without the keyword
            ms, faults = float("nan"), float("nan")
            print(f"{op}: {type(exc).__name__}: {exc}", file=sys.stderr)
        line = json.dumps(
            {
                "subject": args.label or torchfits.__version__,
                "torchfits": torchfits.__version__,
                "pool": os.environ.get("TORCHFITS_NUM_THREADS", "unset"),
                "op": op,
                "ms": round(ms, 4),
                "minflt_per_call": round(faults, 1),
            }
        )
        print(line, flush=True)
        if args.out:
            with args.out.open("a") as fh:
                fh.write(line + "\n")

    if args.suite == "keep":
        for op, fn in _keep_ops(args.fixtures).items():
            emit(op, _timed, fn)
        return 0

    path = fixture_path(args.fixtures, "table_200k")
    if not path.exists():
        FIXTURES["table_200k"](path)
    p = str(path)
    ops = {
        "where_mmap": lambda: torchfits.table.read_torch(
            p, hdu=1, columns=["MAG"], where="MAG > 25.0", cache_capacity=0, mmap=True
        ),
        "where_nommap": lambda: torchfits.table.read_torch(
            p, hdu=1, columns=["MAG"], where="MAG > 25.0", cache_capacity=0, mmap=False
        ),
        "column_read": lambda: torchfits.read(
            p, hdu=1, mode="table", columns=["MAG"], use_cache=False, cache_capacity=0
        ),
    }
    for op, fn in ops.items():
        emit(op, _timed, fn)
    emit("where_mmap_ab", _timed_ab, ops["where_mmap"])
    emit(
        "where_mmap_gap", lambda fn, n: _timed_ab(fn, n, gap_s=0.01), ops["where_mmap"]
    )
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # as bench_ab's workers
    from benchmarks.ab_cases import registry  # noqa: E402

    registry()
    emit("where_mmap_reg", _timed, ops["where_mmap"])
    emit("where_mmap_reg_ab", _timed_ab, ops["where_mmap"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
