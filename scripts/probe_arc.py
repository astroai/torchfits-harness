"""Time cutouts from a mosaic on a network file system against node scratch (a CANFAR probe).

A float32 mosaic (``--size``, 20480x20480 = 1.6 GB by default) is written
once in every directory of ``--dirs`` and kept. Every arm reads four boxes of
it, each in a fresh process:

  band     full-width rows, 88 MiB contiguous
  w2048    2048x2048 window (16 MiB of a 160 MiB row span)
  w256     256x256 window
  w64      64x64 window

Each child first reads a 64x64 box of a small separate mosaic with the same
arm, untimed, so library start-up costs stay out of the timings. ``cold``
drops the big file's pages from the page cache first
(``posix_fadvise(DONTNEED)``; the resident fraction of the box's byte span
after the drop is recorded, from ``mincore``), ``warm`` reads the box once
untimed and keeps the median of ``--warm`` reads. Arms, among those the
interpreter can import (``--arms`` narrows them):

  tf_once          torchfits.read_subset
  tf_reader        torchfits.open_subset_reader, read_subset, close
  fitsio           fitsio.FITS(path)[0][y1:y2, x1:x2]
  astropy_section  astropy.io.fits ``section``
  astropy_memmap   astropy ``memmap=True`` data slice, copied
  pread_span       one pread of the box's byte span, rows picked out
  pread_span_t8    that span as 8 concurrent preads
  pread_rows       one pread per row
  pread_rows_t8    the per-row preads on 8 threads

Every arm returns a native-endian float32 tensor and is checked against the
mosaic's values. Run it under each install in one session:

    python scripts/probe_arc.py --dirs /arc/projects/x/arcprobe,/scratch/arcprobe \\
        --label candidate --out probe.jsonl [--arms tf_once,tf_reader] [--cold 3] [--warm 5]

Appends one JSON line per measurement and prints the medians.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import json
import math
import mmap
import os
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

CARD = 80
WARMUP = 256  # side of the small mosaic each child reads first
BLOCK = 2880
ARMS = (
    "tf_once",
    "tf_reader",
    "fitsio",
    "astropy_section",
    "astropy_memmap",
    "pread_span",
    "pread_span_t8",
    "pread_rows",
    "pread_rows_t8",
)
NEEDS = {
    "tf_once": "torchfits",
    "tf_reader": "torchfits",
    "fitsio": "fitsio",
    "astropy_section": "astropy",
    "astropy_memmap": "astropy",
}


def boxes(n: int) -> dict[str, tuple[int, int, int, int]]:
    """Half-open (x1, y1, x2, y2) boxes, in separate regions of an n x n mosaic."""
    band_rows = min(n // 4, math.ceil(88 * 2**20 / (4 * n)))
    out = {"band": (0, n // 2, n, n // 2 + band_rows)}
    for name, side, fx, fy in (("w2048", 2048, 0.2, 0.1), ("w256", 256, 0.6, 0.75), ("w64", 64, 0.35, 0.9)):
        s = min(side, n // 8)
        x, y = int(n * fx), int(n * fy)
        out[name] = (x, y, x + s, y + s)
    return out


def value(y: Any, x: Any, n: int) -> Any:
    """Mosaic pixel (y, x): exact in float32."""
    return (y * n + x) % 2**24


def header(n: int) -> bytes:
    cards = ["SIMPLE  =                    T", "BITPIX  =                  -32", "NAXIS   =                    2",
             f"NAXIS1  = {n:20d}", f"NAXIS2  = {n:20d}", "END"]
    raw = "".join(c.ljust(CARD) for c in cards).encode("ascii")
    return raw + b" " * (-len(raw) % BLOCK)


def make_mosaic(d: Path, n: int) -> Path:
    import numpy as np

    path = d / f"mosaic_{n}.fits"
    hdr = header(n)
    want = len(hdr) + 4 * n * n
    want += -want % BLOCK
    if path.exists() and path.stat().st_size == want:
        return path
    d.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    t0 = time.perf_counter()
    with open(tmp, "wb") as f:
        f.write(hdr)
        cols = np.arange(n, dtype=np.int64)
        for y0 in range(0, n, 256):
            rows = np.arange(y0, min(n, y0 + 256), dtype=np.int64)
            f.write(value(rows[:, None], cols[None, :], n).astype(">f4").tobytes())
        f.write(b"\0" * (want - f.tell()))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    print(f"wrote {path} ({want / 2**30:.2f} GiB) in {time.perf_counter() - t0:.1f}s", flush=True)
    return path


# --------------------------------------------------------------------------
# Page cache: drop and count.

_libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long)
_libc.munmap.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
_libc.mincore.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)


def drop(path: Path) -> bool:
    if not hasattr(os, "posix_fadvise"):
        return False
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    return True


def resident(path: Path, start: int, end: int) -> float:
    """Fraction of the pages of bytes [start, end) in the page cache."""
    page = mmap.PAGESIZE
    off = start - start % page
    length = end - off
    fd = os.open(path, os.O_RDONLY)
    try:
        addr = _libc.mmap(None, length, mmap.PROT_READ, mmap.MAP_SHARED, fd, off)
        if addr in (None, ctypes.c_void_p(-1).value):
            return float("nan")
        try:
            npages = (length + page - 1) // page
            vec = (ctypes.c_ubyte * npages)()
            if _libc.mincore(addr, length, vec) != 0:
                return float("nan")
            return sum(v & 1 for v in vec) / npages
        finally:
            _libc.munmap(addr, length)
    finally:
        os.close(fd)


# --------------------------------------------------------------------------
# Arms (run in the child).


def _span(n: int, data_off: int, box: tuple[int, int, int, int]) -> tuple[int, int]:
    x1, y1, x2, y2 = box
    return data_off + 4 * (y1 * n + x1), data_off + 4 * ((y2 - 1) * n + x2)


def _preadinto(fd: int, view: memoryview, off: int) -> None:
    while len(view):
        got = os.preadv(fd, [view], off)
        if got <= 0:
            raise OSError(f"short read at {off}")
        view, off = view[got:], off + got


def arm_fn(arm: str, path: str, n: int, data_off: int, box: tuple[int, int, int, int]) -> Callable[[], Any]:
    import numpy as np
    import torch

    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1

    def native(a: Any) -> Any:
        return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))

    if arm == "tf_once":
        import torchfits

        return lambda: torchfits.read_subset(path, 0, x1, y1, x2, y2)
    if arm == "tf_reader":
        import torchfits

        def tf_reader() -> Any:
            r = torchfits.open_subset_reader(path, 0)
            try:
                return r.read_subset(x1, y1, x2, y2)
            finally:
                r.close()

        return tf_reader
    if arm == "fitsio":
        import fitsio

        def fitsio_arm() -> Any:
            with fitsio.FITS(path) as f:
                return native(f[0][y1:y2, x1:x2])

        return fitsio_arm
    if arm in ("astropy_section", "astropy_memmap"):
        from astropy.io import fits

        def astropy_arm() -> Any:
            with fits.open(path, memmap=arm == "astropy_memmap", lazy_load_hdus=True) as hl:
                if arm == "astropy_section":
                    return native(hl[0].section[y1:y2, x1:x2])
                return native(hl[0].data[y1:y2, x1:x2])

        return astropy_arm

    start, end = _span(n, data_off, box)

    def rows_of(buf: Any) -> Any:
        a = np.frombuffer(buf, dtype=">f4")
        return native(np.lib.stride_tricks.as_strided(a, shape=(h, w), strides=(4 * n, 4)))

    def with_fd(body: Callable[[int], Any]) -> Callable[[], Any]:
        def run() -> Any:
            fd = os.open(path, os.O_RDONLY)
            try:
                return body(fd)
            finally:
                os.close(fd)

        return run

    if arm in ("pread_span", "pread_span_t8"):
        parts = 1 if arm == "pread_span" else 8

        def span(fd: int) -> Any:
            buf = bytearray(end - start)
            mv = memoryview(buf)
            step = -(-len(buf) // parts)
            cuts = [(a, min(len(buf), a + step)) for a in range(0, len(buf), step)]
            if parts == 1:
                _preadinto(fd, mv, start)
            else:
                with ThreadPoolExecutor(parts) as ex:
                    list(ex.map(lambda c: _preadinto(fd, mv[c[0]:c[1]], start + c[0]), cuts))
            return rows_of(buf)

        return with_fd(span)

    threads = 1 if arm == "pread_rows" else 8

    def rows(fd: int) -> Any:
        buf = bytearray(4 * w * h)
        mv = memoryview(buf)
        row = 4 * w

        def some(ys: range) -> None:
            for i in ys:
                _preadinto(fd, mv[i * row:(i + 1) * row], start + 4 * n * i)

        if threads == 1:
            some(range(h))
        else:
            step = -(-h // threads)
            with ThreadPoolExecutor(threads) as ex:
                list(ex.map(some, [range(a, min(h, a + step)) for a in range(0, h, step)]))
        return native(np.frombuffer(buf, dtype=">f4").reshape(h, w))

    return with_fd(rows)


def check(out: Any, n: int, box: tuple[int, int, int, int]) -> None:
    x1, y1, x2, y2 = box
    if tuple(out.shape) != (y2 - y1, x2 - x1):
        raise AssertionError(f"shape {tuple(out.shape)} for box {box}")
    for yy, xx in ((y1, x1), (y2 - 1, x2 - 1), ((y1 + y2) // 2, (x1 + x2) // 2)):
        got = float(out[yy - y1, xx - x1])
        if got != float(value(yy, xx, n)):
            raise AssertionError(f"pixel ({yy}, {xx}) = {got}, want {value(yy, xx, n)}")


def child(args: argparse.Namespace) -> None:
    box = tuple(int(v) for v in args.box.split(","))
    warm_box = (0, 0, 64, 64)
    first = arm_fn(args.one, args.warmup, WARMUP, len(header(WARMUP)), warm_box)
    check(first(), WARMUP, warm_box)  # library start-up, untimed, on another file
    fn = arm_fn(args.one, args.path, args.size, len(header(args.size)), box)
    if args.mode == "cold":
        t0 = time.perf_counter()
        out = fn()
        times = [time.perf_counter() - t0]
    else:
        out = fn()
        times = []
        for _ in range(args.warm):
            t0 = time.perf_counter()
            fn()
            times.append(time.perf_counter() - t0)
    check(out, args.size, box)
    print(json.dumps({"times": times}))


# --------------------------------------------------------------------------
# Orchestration (parent).


def importable(mod: str) -> bool:
    try:
        __import__(mod)
    except ImportError:
        return False
    return True


def fstype(d: Path) -> str:
    try:
        return subprocess.run(["stat", "-f", "-c", "%T", str(d)], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "?"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dirs", default="", help="comma-separated directories for the mosaic")
    p.add_argument("--size", type=int, default=20480)
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--boxes", default="band,w2048,w256,w64")
    p.add_argument("--cold", type=int, default=3)
    p.add_argument("--warm", type=int, default=5)
    p.add_argument("--timeout", type=float, default=900.0)
    p.add_argument("--label", default="installed")
    p.add_argument("--out", default="probe_arc.jsonl")
    p.add_argument("--one", help=argparse.SUPPRESS)
    p.add_argument("--path", help=argparse.SUPPRESS)
    p.add_argument("--box", help=argparse.SUPPRESS)
    p.add_argument("--mode", help=argparse.SUPPRESS)
    p.add_argument("--warmup", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.one:
        child(args)
        return 0

    version = "-"
    if importable("torchfits"):
        import torchfits

        version = torchfits.__version__
    arms = [a for a in args.arms.split(",") if a and importable(NEEDS.get(a, "numpy"))]
    skipped = sorted(set(args.arms.split(",")) - set(arms) - {""})
    if skipped:
        print(f"skipping arms without their library: {skipped}")
    allbox = boxes(args.size)
    rows: list[dict[str, Any]] = []
    rc = 0
    for d in [Path(x) for x in args.dirs.split(",") if x]:
        path = make_mosaic(d, args.size)
        warmup = make_mosaic(d, WARMUP)
        fs = fstype(d)
        data_off = len(header(args.size))
        for bname in args.boxes.split(","):
            box = allbox[bname]
            start, end = _span(args.size, data_off, box)
            for mode, trials in (("cold", args.cold), ("warm", 1)):
                for t in range(trials):
                    order = arms[t % len(arms):] + arms[: t % len(arms)]
                    for arm in order:
                        res_before = float("nan")
                        if mode == "cold":
                            dropped = drop(path)
                            res_before = resident(path, start, end) if dropped else float("nan")
                        cmd = [sys.executable, __file__, "--one", arm, "--path", str(path), "--size", str(args.size),
                               "--box", ",".join(map(str, box)), "--mode", mode, "--warm", str(args.warm),
                               "--warmup", str(warmup)]
                        row = {"label": args.label, "version": version, "dir": str(d), "fstype": fs, "box": bname,
                               "bytes": 4 * (box[2] - box[0]) * (box[3] - box[1]), "span": end - start,
                               "arm": arm, "mode": mode, "trial": t, "resident_before": res_before}
                        try:
                            done = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
                        except subprocess.TimeoutExpired:
                            row.update(status="TIMEOUT", seconds=args.timeout)
                        else:
                            if done.returncode == 0:
                                times = json.loads(done.stdout.strip().splitlines()[-1])["times"]
                                row.update(status="OK", times=times, seconds=statistics.median(times))
                            else:
                                row.update(status="ERROR", error=done.stderr.strip()[-400:])
                                rc = 1
                        rows.append(row)
                        with open(args.out, "a") as f:
                            f.write(json.dumps(row) + "\n")
                        print(f"{fs:8s} {bname:6s} {mode:4s} t{t} {arm:16s} {row['status']:7s} "
                              f"{row.get('seconds', float('nan')):9.4f}s  resident {res_before:.2f}", flush=True)
    print("\nmedian seconds (cold over trials, warm over reads) and MB/s of the box's own bytes")
    keys = sorted({(r["fstype"], r["box"], r["mode"]) for r in rows})
    for fs, b, mode in keys:
        for arm in arms:
            got = [r["seconds"] for r in rows if (r["fstype"], r["box"], r["mode"], r["arm"]) == (fs, b, mode, arm)
                   and r["status"] == "OK"]
            if got:
                s = statistics.median(got)
                nbytes = next(r["bytes"] for r in rows if r["box"] == b)
                print(f"  {fs:8s} {b:6s} {mode:4s} {arm:16s} {s:9.4f}s {nbytes / s / 1e6:9.1f} MB/s")
    return rc


if __name__ == "__main__":
    sys.exit(main())
