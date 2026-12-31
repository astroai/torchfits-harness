"""Decompose one cutout for one torchfits install against fitsio (a CANFAR probe).

On the scorecard's ``cutout_large_64`` window (64x64 of a 2048x2048 float32
image) times, interleaved over rounds:

  read_subset      the public call, as the scorecard times it
  native_open      ``_C.SubsetReader(path, 0[, one_shot])`` then ``close()``
                   (2.0: ``_native.ImageReader(path, 0)``)
  native_cutout    the same with one ``read`` in between
  native_read      one ``read`` from a reader kept open
  checks           the Python argument checks ``read_subset`` runs first
  fitsio_open      ``fitsio.FITS(path)`` then ``close()``
  fitsio_cutout    the scorecard's fitsio arm

and, for ``image_small_int16`` (64x64 int16), ``small_read``
(``torchfits.read``) against ``fitsio_small`` (``fitsio.read``), with the
minor page faults per call (``getrusage``). A build that takes ``one_shot``
(a probe build) is timed under each ``TORCHFITS_SUBSET_ONESHOT`` value in
``--modes``; any other build once. ``sys_*`` time single system calls on the
fixture (stat, lstat, realpath, open+close, fstat, a 256-byte pread, and
mapping the 16 MiB image: map+unmap, with WILLNEED, touching 32 pages): what
the host's kernel (or sandbox) charges for each. Run it under two installs in
one session to see which part of a cutout costs what on a given host:

    python scripts/probe_cutout.py --fixtures DIR [--rounds N] [--out FILE] [--label NAME]

``--loop OP[:MODE] --n N`` runs one operation N times untimed, for
``strace -c``.

Prints and appends JSON lines: subject label, torchfits version, mode,
operation, median microseconds per call, minor faults per call.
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
from typing import Any, Callable

from torchfits_harness import subject_at_least

BOX = (1000, 1000, 1064, 1064)


def _fixtures(d: Path) -> tuple[Path, Path]:
    import numpy as np
    from astropy.io import fits

    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    out = []
    for name, data in (
        (
            "img_large_f32.fits",
            lambda: rng.standard_normal((2048, 2048)).astype(np.float32),
        ),
        (
            "img_small_i16.fits",
            lambda: rng.integers(0, 4000, (64, 64)).astype(np.int16),
        ),
    ):
        p = d / name
        if not p.exists():
            tmp = p.with_suffix(".tmp")
            fits.PrimaryHDU(data()).writeto(tmp, overwrite=True)
            tmp.rename(p)
        out.append(p)
    # torchfits trusts its caches only for files at least 3 s old.
    age = time.time() - max(p.stat().st_mtime for p in out)
    if age < 4:
        time.sleep(4 - age)
    return out[0], out[1]


def _syscall_ops(path: str) -> list[tuple[str, Callable[[], Any]]]:
    import mmap

    size = os.path.getsize(path)
    fd = os.open(path, os.O_RDONLY)
    page = mmap.PAGESIZE

    def mapped(advice: int | None, touch: int) -> Callable[[], None]:
        def run() -> None:
            m = mmap.mmap(fd, size, prot=mmap.PROT_READ)
            if advice is not None:
                m.madvise(advice)
            for i in range(touch):
                m[2880 + i * 8192]
            m.close()

        return run

    ops: list[tuple[str, Callable[[], Any]]] = [
        ("sys_stat", lambda: os.stat(path)),
        ("sys_lstat", lambda: os.lstat(path)),
        ("sys_realpath", lambda: os.path.realpath(path)),
        ("sys_open_close", lambda: os.close(os.open(path, os.O_RDONLY))),
        ("sys_fstat", lambda: os.fstat(fd)),
        ("sys_pread_256", lambda: os.pread(fd, 256, 2880 + 1000 * 8192)),
        ("sys_map_unmap", mapped(None, 0)),
        ("sys_map_touch32", mapped(None, 32)),
    ]
    if hasattr(mmap, "MADV_WILLNEED"):
        ops.append(("sys_map_willneed", mapped(mmap.MADV_WILLNEED, 0)))
    assert page > 0
    return ops


def _batch(fn: Callable[[], Any], n: int) -> tuple[float, float]:
    f0 = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
    a = time.perf_counter_ns()
    for _ in range(n):
        fn()
    t = (time.perf_counter_ns() - a) / n / 1e3
    return t, (resource.getrusage(resource.RUSAGE_SELF).ru_minflt - f0) / n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fixtures", type=Path, required=True)
    ap.add_argument("--rounds", type=int, default=60)
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--modes", default="0,1,2,3")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--label", default=None, help="subject name (default: version)")
    ap.add_argument("--loop", default=None, help="OP[:MODE]: run OP --n times, untimed")
    ap.add_argument("--n", type=int, default=500)
    args = ap.parse_args()

    import fitsio
    import torchfits
    from torchfits._io_engine.device import validate_device
    from torchfits._io_engine import paths

    large, small = _fixtures(args.fixtures)
    path, small_path = str(large), str(small)
    x1, y1, x2, y2 = BOX
    modes: list[str | None] = [None]
    native_args: tuple[Any, ...] = (path, 0)
    if subject_at_least("2.0"):
        from torchfits._native import ImageReader as SubsetReader
    else:
        from torchfits._C import SubsetReader

        try:
            SubsetReader(path, 0, True).close()
            modes = [m for m in args.modes.split(",") if m]
            native_args = (path, 0, True)
        except TypeError:
            pass

    def checks() -> None:
        q = paths.coerce_fits_path(path)
        if subject_at_least("2.0"):
            paths.guard_fits_path(q)
        else:
            paths.guard_fits_path(q, cfitsio_opens=False)
            paths.require_bz2_support(q)
        validate_device("cpu")
        paths.is_remote_read_url(q)

    def native_open() -> None:
        SubsetReader(*native_args).close()

    def native_cutout() -> None:
        r = SubsetReader(*native_args)
        r.read(x1, y1, x2, y2)
        r.close()

    def fitsio_open() -> None:
        fitsio.FITS(path).close()

    def fitsio_cutout() -> None:
        with fitsio.FITS(path) as f:
            f[0][y1:y2, x1:x2]

    def read_subset() -> None:
        torchfits.read_subset(path, 0, x1, y1, x2, y2)

    def small_read() -> None:
        torchfits.read(small_path)

    def fitsio_small() -> None:
        fitsio.read(small_path)

    named = {
        "read_subset": read_subset,
        "native_open": native_open,
        "native_cutout": native_cutout,
        "fitsio_cutout": fitsio_cutout,
        "small_read": small_read,
        "fitsio_small": fitsio_small,
    }
    if args.loop:
        op, _, mode = args.loop.partition(":")
        if mode:
            os.environ["TORCHFITS_SUBSET_ONESHOT"] = mode
        for _ in range(args.n):
            named[op]()
        return 0

    ops: list[tuple[str | None, str, Callable[[], Any]]] = []
    for mode in modes:
        if mode is not None:
            os.environ["TORCHFITS_SUBSET_ONESHOT"] = mode
        kept = SubsetReader(*native_args)

        def native_read(r: Any = kept) -> None:
            r.read(x1, y1, x2, y2)

        ops += [
            (mode, "read_subset", read_subset),
            (mode, "native_open", native_open),
            (mode, "native_cutout", native_cutout),
            (mode, "native_read", native_read),
        ]
    ops += [
        (None, "checks", checks),
        (None, "fitsio_open", fitsio_open),
        (None, "fitsio_cutout", fitsio_cutout),
        (None, "small_read", small_read),
        (None, "fitsio_small", fitsio_small),
    ]
    ops += [(None, name, fn) for name, fn in _syscall_ops(path)]

    samples: dict[int, list[tuple[float, float]]] = {i: [] for i in range(len(ops))}
    for i, (mode, _, fn) in enumerate(ops):
        if mode is not None:
            os.environ["TORCHFITS_SUBSET_ONESHOT"] = mode
        _batch(fn, args.batch)
    for rnd in range(args.rounds):
        # Rotate the order by one each round: no op always follows the same one.
        k = rnd % len(ops)
        for i in list(range(k, len(ops))) + list(range(k)):
            mode, _, fn = ops[i]
            if mode is not None:
                os.environ["TORCHFITS_SUBSET_ONESHOT"] = mode
            samples[i].append(_batch(fn, args.batch))

    label = args.label or torchfits.__version__
    for i, (mode, op, _) in enumerate(ops):
        line = json.dumps(
            {
                "label": label,
                "version": torchfits.__version__,
                "mode": mode,
                "op": op,
                "us": round(statistics.median(t for t, _ in samples[i]), 2),
                "minflt": round(statistics.median(f for _, f in samples[i]), 2),
            }
        )
        print(line)
        if args.out:
            with args.out.open("a") as fh:
                fh.write(line + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
