"""Case registry for the interleaved A/B runner (``bench_ab.py``).

Every case names a fixture, a domain and an operation, and gives one factory
per library. A factory receives the fixture directory and a scratch
directory and returns the zero-argument call that is timed. Factories import
their library lazily: the coordinator builds fixtures without importing
torchfits, and a worker only imports what its arms need.

Fixtures are written with numpy and astropy only, so every torchfits subject
reads byte-identical files.

Suites:

- ``gate``: the bounded PR-gate subset, one or two cases per domain (image
  read small/large/scaled/MEF, cutout, compressed read and write, table read,
  projection, row window and ``where=``, header, dataset loader).
- ``standard``: ``gate`` plus wider dtype, size and table variants.
- ``remote``: the remote lane (``benchmarks/remote/cases.py``): HTTP and
  S3-compatible sources served by ``benchmarks.remote.servers``; its cases
  live in their own registry (their arms are remote workflows, not
  astropy/fitsio) and are merged in by :func:`registry`.

A factory may raise :class:`SkipArm` when its arm cannot run here (a missing
comparator tool, or a torchfits API the subject does not have yet); the arm
is reported ``SKIPPED`` with the reason. The returned call may carry two
untimed hooks: ``call.before()`` runs before every timed call (e.g. empty a
cache for a cold-cache case) and ``call.metrics()`` after it, returning a
dict of numbers for that call (bytes over the network, requests, cache hit
rate...), which ``bench_ab`` writes to ``metrics.csv``; ``call.close()``, when
present, runs once when the case is done.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

Factory = Callable[[Path, Path], Callable[[], Any]]


class SkipArm(Exception):
    """Raised by a factory whose arm cannot run here; the arm is SKIPPED."""


@dataclass(frozen=True)
class Case:
    case_id: str
    domain: str
    operation: str
    fixture: str  # "" for cases that make their own data (writes)
    impls: dict[str, Factory]
    suites: tuple[str, ...] = ("standard",)
    label: str = ""
    extra_fixtures: tuple[str, ...] = field(default_factory=tuple)


# --------------------------------------------------------------------------
# Fixtures (astropy + numpy only)
# --------------------------------------------------------------------------

_SEED = 20261129


def _rng(salt: int) -> np.random.Generator:
    return np.random.default_rng(_SEED + salt)


def _write_image(path: Path, data: np.ndarray, **cards: Any) -> None:
    from astropy.io import fits

    hdu = fits.PrimaryHDU(data)
    for k, v in cards.items():
        hdu.header[k] = v
    hdu.writeto(path, overwrite=True)


def _fx_image(shape: tuple[int, ...], dtype: str, salt: int) -> Callable[[Path], None]:
    def make(path: Path) -> None:
        rng = _rng(salt)
        if np.dtype(dtype).kind == "f":
            data = rng.normal(size=shape).astype(dtype)
        else:
            info = np.iinfo(dtype)
            data = rng.integers(
                max(info.min, -30000), min(info.max, 30000), size=shape
            ).astype(dtype)
        _write_image(path, data)

    return make


def _fx_scaled(path: Path) -> None:
    from astropy.io import fits

    data = _rng(3).integers(-20000, 20000, size=(1024, 1024)).astype(np.int16)
    hdu = fits.PrimaryHDU(data)
    hdu.header["BSCALE"] = 0.5
    hdu.header["BZERO"] = 100.0
    hdu.writeto(path, overwrite=True)


def _fx_mef(path: Path) -> None:
    from astropy.io import fits

    rng = _rng(4)
    hdus: list[Any] = [fits.PrimaryHDU()]
    for i in range(8):
        hdus.append(
            fits.ImageHDU(
                rng.normal(size=(256, 256)).astype(np.float32), name=f"SCI{i}"
            )
        )
    fits.HDUList(hdus).writeto(path, overwrite=True)


def _fx_compressed(
    algo: str, shape: tuple[int, int], dtype: str, salt: int
) -> Callable[[Path], None]:
    def make(path: Path) -> None:
        from astropy.io import fits

        rng = _rng(salt)
        # Smooth-ish data so the codecs have structure to work on.
        yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
        base = 1000.0 + 200.0 * np.sin(xx / 37.0) * np.cos(yy / 53.0)
        data = (base + rng.normal(scale=10.0, size=shape)).astype(dtype)
        fits.HDUList(
            [fits.PrimaryHDU(), fits.CompImageHDU(data, compression_type=algo)]
        ).writeto(path, overwrite=True)

    return make


def _fx_table(nrows: int, salt: int) -> Callable[[Path], None]:
    def make(path: Path) -> None:
        from astropy.io import fits

        rng = _rng(salt)
        cols = [
            fits.Column(name="ID", format="K", array=np.arange(nrows, dtype=np.int64)),
            fits.Column(name="RA", format="D", array=rng.uniform(0, 360, nrows)),
            fits.Column(name="DEC", format="D", array=rng.uniform(-90, 90, nrows)),
            fits.Column(
                name="FLUX", format="E", array=rng.normal(size=nrows).astype("f4")
            ),
            fits.Column(
                name="MAG",
                format="E",
                array=rng.uniform(14, 26, nrows).astype("f4"),
            ),
            fits.Column(
                name="FLAG",
                format="J",
                array=rng.integers(0, 16, nrows).astype("i4"),
            ),
            fits.Column(
                name="CCD", format="I", array=rng.integers(0, 40, nrows).astype("i2")
            ),
            fits.Column(
                name="BAND",
                format="4A",
                array=np.array(["u", "g", "r", "i"])[rng.integers(0, 4, nrows)],
            ),
        ]
        fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols)]).writeto(
            path, overwrite=True
        )

    return make


def _fx_table_narrow(nrows: int, salt: int) -> Callable[[Path], None]:
    """A narrow catalog (4 columns, 13-byte rows, a logical column): the
    shape where per-call and per-column costs show, not bandwidth."""

    def make(path: Path) -> None:
        from astropy.io import fits

        rng = _rng(salt)
        cols = [
            fits.Column(name="ID", format="J", array=np.arange(nrows, dtype=np.int32)),
            fits.Column(
                name="FLUX", format="E", array=rng.normal(size=nrows).astype("f4")
            ),
            fits.Column(name="ERR", format="E", array=rng.random(nrows).astype("f4")),
            fits.Column(name="FLAG", format="L", array=rng.random(nrows) > 0.5),
        ]
        fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols)]).writeto(
            path, overwrite=True
        )

    return make


def _fx_header(path: Path) -> None:
    from astropy.io import fits

    hdu = fits.PrimaryHDU(np.zeros((8, 8), dtype=np.float32))
    for i in range(300):
        hdu.header[f"KEY{i:04d}"] = (i * 1.5, f"card {i}")
    hdu.writeto(path, overwrite=True)


def _fx_stamps(path: Path) -> None:
    # A directory of 64 small images for the dataset loader case.
    path.mkdir(parents=True, exist_ok=True)
    rng = _rng(9)
    for i in range(64):
        _write_image(
            path / f"stamp_{i:03d}.fits", rng.normal(size=(64, 64)).astype("f4")
        )


def _fx_rice_frames(path: Path) -> None:
    # A directory of 16 RICE_1 1024x1024 int16 frames: each read decodes its
    # tiles on torchfits' native pool, inside every DataLoader worker.
    path.mkdir(parents=True, exist_ok=True)
    for i in range(16):
        _fx_compressed("RICE_1", (1024, 1024), "int16", 30 + i)(
            path / f"frame_{i:02d}.fits"
        )


_RICE_TYPES = {"u8": "uint8", "i16": "int16", "i32": "int32", "f32": "float32"}
_RICE_SIZES = (256, 1024, 4096)


def _fx_rice(dtype: str, n: int, content: str, salt: int) -> Callable[[Path], None]:
    """A RICE_1 n x n image for the decoder's per-byte cost. ``dtype`` picks
    the decoder: uint8 (8-bit), int16 (16-bit), int32 and float32 (32-bit;
    CFITSIO quantizes float32 to int32 before RICE). ``smooth`` is sky-like
    (a few bits a pixel); ``noisy`` is uniform over the type's range, near
    full entropy."""

    def make(path: Path) -> None:
        from astropy.io import fits

        rng = _rng(salt)
        if content == "smooth":
            yy, xx = np.mgrid[0:n, 0:n]
            base = 100.0 + 50.0 * np.sin(xx / 37.0) * np.cos(yy / 53.0)
            data = base + rng.normal(scale=4.0, size=(n, n))
        else:
            top = {"uint8": 255, "int16": 32000, "int32": 2**30, "float32": 1e6}[dtype]
            data = rng.uniform(0, top, size=(n, n))
        fits.HDUList(
            [
                fits.PrimaryHDU(),
                fits.CompImageHDU(data.astype(dtype), compression_type="RICE_1"),
            ]
        ).writeto(path, overwrite=True)

    return make


FIXTURES: dict[str, Callable[[Path], None]] = {
    "img_small_i16": _fx_image((64, 64), "int16", 1),
    "img_medium_f32": _fx_image((1024, 1024), "float32", 2),
    "img_large_f32": _fx_image((2048, 2048), "float32", 5),
    "img_medium_u8": _fx_image((1024, 1024), "uint8", 6),
    "img_medium_i16": _fx_image((1024, 1024), "int16", 8),
    "img_cube_f32": _fx_image((16, 256, 256), "float32", 7),
    "img_scaled_i16": _fx_scaled,
    "mef_8x256": _fx_mef,
    "comp_rice_i16": _fx_compressed("RICE_1", (1024, 1024), "int16", 10),
    "comp_gzip2_i32": _fx_compressed("GZIP_2", (512, 512), "int32", 11),
    "comp_hcompress_i16": _fx_compressed("HCOMPRESS_1", (512, 512), "int16", 12),
    "table_1k": _fx_table(1_000, 20),
    "table_200k": _fx_table(200_000, 21),
    "table_narrow_100k": _fx_table_narrow(100_000, 22),
    "header_300": _fx_header,
    "stamps_64": _fx_stamps,
    "rice_frames_16": _fx_rice_frames,
}
for _i, (_t, _n, _c) in enumerate(
    (t, n, c) for t in _RICE_TYPES for n in _RICE_SIZES for c in ("smooth", "noisy")
):
    FIXTURES[f"rice_{_t}_{_n}_{_c}"] = _fx_rice(_RICE_TYPES[_t], _n, _c, 40 + _i)

_DIR_FIXTURES = {"stamps_64", "rice_frames_16"}


def fixture_path(root: Path, name: str) -> Path:
    return root / (name if name in _DIR_FIXTURES else f"{name}.fits")


def make_fixtures(root: Path, names: set[str]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for name in sorted(n for n in names if n):
        path = fixture_path(root, name)
        if path.exists():
            continue
        FIXTURES[name](path)


# --------------------------------------------------------------------------
# Library helpers
# --------------------------------------------------------------------------


def _native(a: np.ndarray) -> np.ndarray:
    if a.dtype.byteorder not in ("=", "|"):
        a = a.astype(a.dtype.newbyteorder("="))
    return np.ascontiguousarray(a)


def _torch(a: np.ndarray) -> Any:
    import torch

    return torch.from_numpy(_native(a))


def _table_torch(rec: Any) -> dict[str, Any]:
    import torch

    out: dict[str, Any] = {}
    for name in rec.dtype.names:
        col = np.asarray(rec[name])
        out[name] = col if col.dtype.kind in "SUO" else torch.from_numpy(_native(col))
    return out


def _cfitsio() -> Any:
    """The CFITSIO-direct driver, or ``SkipArm`` when libcfitsio is missing."""
    from benchmarks.comparators import require

    require("cfitsio")
    from benchmarks import cfitsio_ctypes

    return cfitsio_ctypes


def _gen(fixture: str, hdu: int) -> dict[str, Factory]:
    """Whole-HDU image read with each library, returning a tensor."""

    def tf(d: Path, _t: Path) -> Callable[[], Any]:
        import torchfits

        p = str(fixture_path(d, fixture))
        return lambda: torchfits.read(p, hdu=hdu, use_cache=False)

    def ap(d: Path, _t: Path) -> Callable[[], Any]:
        from astropy.io import fits

        p = fixture_path(d, fixture)

        def call() -> Any:
            with fits.open(p) as hdul:
                return _torch(np.array(hdul[hdu].data))

        return call

    def fi(d: Path, _t: Path) -> Callable[[], Any]:
        import fitsio

        p = str(fixture_path(d, fixture))
        return lambda: _torch(fitsio.read(p, ext=hdu))

    def cf(d: Path, _t: Path) -> Callable[[], Any]:
        cfitsio = _cfitsio()
        p = str(fixture_path(d, fixture))
        return lambda: _torch(cfitsio.read_image(p, hdu))

    return {"torchfits": tf, "astropy": ap, "fitsio": fi, "cfitsio": cf}


def _cutout(
    fixture: str, hdu: int, box: tuple[int, int, int, int]
) -> dict[str, Factory]:
    x1, y1, x2, y2 = box

    def tf(d: Path, _t: Path) -> Callable[[], Any]:
        import torchfits

        p = str(fixture_path(d, fixture))
        return lambda: torchfits.read_subset(p, hdu, x1, y1, x2, y2)

    def ap(d: Path, _t: Path) -> Callable[[], Any]:
        from astropy.io import fits

        p = fixture_path(d, fixture)

        def call() -> Any:
            with fits.open(p) as hdul:
                return _torch(np.array(hdul[hdu].section[y1:y2, x1:x2]))

        return call

    def fi(d: Path, _t: Path) -> Callable[[], Any]:
        import fitsio

        p = str(fixture_path(d, fixture))

        def call() -> Any:
            with fitsio.FITS(p) as f:
                return _torch(f[hdu][y1:y2, x1:x2])

        return call

    def cf(d: Path, _t: Path) -> Callable[[], Any]:
        cfitsio = _cfitsio()
        p = str(fixture_path(d, fixture))
        return lambda: _torch(cfitsio.read_section(p, hdu, box))

    return {"torchfits": tf, "astropy": ap, "fitsio": fi, "cfitsio": cf}


def _write(
    shape: tuple[int, int], dtype: str, compress: str | None
) -> dict[str, Factory]:
    data = _rng(30).integers(0, 4000, size=shape).astype(dtype)

    def tf(_d: Path, t: Path) -> Callable[[], Any]:
        import torch
        import torchfits

        tensor = torch.from_numpy(data.copy())
        p = str(t / "tf_out.fits")
        if compress:
            return lambda: torchfits.write(p, tensor, overwrite=True, compress=compress)
        return lambda: torchfits.write(p, tensor, overwrite=True)

    def ap(_d: Path, t: Path) -> Callable[[], Any]:
        from astropy.io import fits

        p = t / "ap_out.fits"

        def call() -> None:
            if compress:
                fits.HDUList(
                    [
                        fits.PrimaryHDU(),
                        fits.CompImageHDU(data, compression_type=compress),
                    ]
                ).writeto(p, overwrite=True)
            else:
                fits.PrimaryHDU(data).writeto(p, overwrite=True)

        return call

    def fi(_d: Path, t: Path) -> Callable[[], Any]:
        import fitsio

        p = str(t / "fi_out.fits")
        # fitsio takes the CFITSIO codec names as is ("GZIP_2" is not "gzip",
        # which is GZIP_1), so every arm writes with the same codec.
        kw = {"compress": compress} if compress else {}
        return lambda: fitsio.write(p, data, clobber=True, **kw)

    def cf(_d: Path, t: Path) -> Callable[[], Any]:
        cfitsio = _cfitsio()
        p = str(t / "cf_out.fits")
        return lambda: cfitsio.write_image(p, data, compress)

    return {"torchfits": tf, "astropy": ap, "fitsio": fi, "cfitsio": cf}


def _table(
    fixture: str,
    *,
    columns: list[str] | None = None,
    rows: tuple[int, int] | None = None,
    where: tuple[str, str, float] | None = None,
) -> dict[str, Factory]:
    """Table read: full, projection, row window (1-based start, count) or where."""

    def tf(d: Path, _t: Path) -> Callable[[], Any]:
        import torchfits

        p = str(fixture_path(d, fixture))
        kw: dict[str, Any] = {"cache_capacity": 0}
        if where is not None:
            col, op, val = where
            return lambda: torchfits.table.read_torch(
                p, hdu=1, columns=[col], where=f"{col} {op} {val}", **kw
            )
        if columns is not None:
            kw["columns"] = columns
        if rows is not None:
            kw["start_row"], kw["num_rows"] = rows
        return lambda: torchfits.read(p, hdu=1, mode="table", use_cache=False, **kw)

    def _np_filter(values: np.ndarray) -> np.ndarray:
        assert where is not None
        _col, op, val = where
        mask = values > val if op == ">" else values < val
        return values[mask]

    def ap(d: Path, _t: Path) -> Callable[[], Any]:
        from astropy.io import fits

        p = fixture_path(d, fixture)

        def call() -> Any:
            with fits.open(p) as hdul:
                data = hdul[1].data
                if where is not None:
                    return _torch(_np_filter(np.asarray(data[where[0]])))
                if columns is not None:
                    return {c: _torch(np.asarray(data[c])) for c in columns}
                if rows is not None:
                    start = rows[0] - 1
                    return _table_torch(np.asarray(data[start : start + rows[1]]))
                return _table_torch(np.asarray(data))

        return call

    def fi(d: Path, _t: Path) -> Callable[[], Any]:
        import fitsio

        p = str(fixture_path(d, fixture))

        def call() -> Any:
            if where is not None:
                col = fitsio.read(p, ext=1, columns=[where[0]])[where[0]]
                return _torch(_np_filter(np.asarray(col)))
            if columns is not None:
                rec = fitsio.read(p, ext=1, columns=columns)
                return {c: _torch(np.asarray(rec[c])) for c in columns}
            if rows is not None:
                start = rows[0] - 1
                return _table_torch(
                    fitsio.read(p, ext=1, rows=range(start, start + rows[1]))
                )
            return _table_torch(fitsio.read(p, ext=1))

        return call

    def cf(d: Path, _t: Path) -> Callable[[], Any]:
        cfitsio = _cfitsio()
        p = str(fixture_path(d, fixture))

        def call() -> Any:
            if where is not None:
                col, op, val = where
                # CFITSIO's own row filter (fffrow) picks the rows.
                return _torch(cfitsio.read_where(p, 1, col, f"{col} {op} {val}"))
            if columns is not None:
                cols = cfitsio.read_columns(p, 1, columns)
                return {c: _torch(v) for c, v in cols.items()}
            if rows is not None:
                return _table_torch(cfitsio.read_table(p, 1, rows[0], rows[1]))
            return _table_torch(cfitsio.read_table(p, 1))

        return call

    return {"torchfits": tf, "astropy": ap, "fitsio": fi, "cfitsio": cf}


def _header(fixture: str) -> dict[str, Factory]:
    def tf(d: Path, _t: Path) -> Callable[[], Any]:
        import torchfits

        p = str(fixture_path(d, fixture))
        return lambda: torchfits.read_header(p, 0)

    def ap(d: Path, _t: Path) -> Callable[[], Any]:
        from astropy.io import fits

        p = fixture_path(d, fixture)
        return lambda: fits.getheader(p, 0)

    def fi(d: Path, _t: Path) -> Callable[[], Any]:
        import fitsio

        p = str(fixture_path(d, fixture))
        return lambda: fitsio.read_header(p, ext=0)

    def cf(d: Path, _t: Path) -> Callable[[], Any]:
        # The raw card string (ffhdr2str): the floor any header parser builds on.
        cfitsio = _cfitsio()
        p = str(fixture_path(d, fixture))
        return lambda: cfitsio.read_header(p, 0)

    return {"torchfits": tf, "astropy": ap, "fitsio": fi, "cfitsio": cf}


def _peer_read(reader: str, path: str, hdu: int) -> np.ndarray:
    if reader == "astropy":
        from astropy.io import fits

        return np.asarray(fits.getdata(path, hdu))
    if reader == "fitsio":
        import fitsio

        return fitsio.read(path, ext=hdu)
    return _cfitsio().read_image(path, hdu)


class _PeerImages:
    """A map-style dataset of one image per file for the peer loader arms;
    at module level so spawned DataLoader workers can unpickle it."""

    def __init__(self, paths: list[str], reader: str, hdu: int) -> None:
        self.paths, self.reader, self.hdu = paths, reader, hdu

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> Any:
        return _torch(_peer_read(self.reader, self.paths[i], self.hdu))[None]


def _loader(
    fixture: str,
    batch_size: int = 16,
    *,
    num_workers: int = 0,
    hdu: int = 0,
    mmap: bool | str | None = None,
) -> dict[str, Factory]:
    """One epoch over a directory of images through a torch DataLoader.

    With ``num_workers`` the workers persist across epochs, so a call times
    the reads in the workers, not their start-up. ``mmap`` is passed to
    torchfits' dataset; ``None`` keeps its default.
    """

    def _paths(d: Path) -> list[str]:
        return sorted(str(p) for p in fixture_path(d, fixture).glob("*.fits"))

    def _epoch(ds: Any) -> Callable[[], int]:
        from torch.utils.data import DataLoader

        kw: dict[str, Any] = {}
        if num_workers:
            kw = {"num_workers": num_workers, "persistent_workers": True}
        loader = DataLoader(ds, batch_size=batch_size, **kw)

        def call() -> int:
            n = 0
            for _batch in loader:
                n += 1
            return n

        return call

    def tf(d: Path, _t: Path) -> Callable[[], Any]:
        from torchfits.data import FitsImageDataset

        from benchmarks.remote.tf_adapter import takes_kwarg

        kw: dict[str, Any] = {}
        # The peer datasets return the image alone; torchfits' historical
        # items are (image, label 0) unless return_label=False (when the
        # subject has it), as in benchmarks/remote/tf_adapter.py.
        if takes_kwarg(FitsImageDataset, "return_label"):
            kw["return_label"] = False
        if mmap is not None:
            kw["mmap"] = mmap
        return _epoch(FitsImageDataset(_paths(d), hdu=hdu, **kw))

    def _peer(reader: str) -> Factory:
        def factory(d: Path, _t: Path) -> Callable[[], Any]:
            if reader == "cfitsio":
                _cfitsio()
            return _epoch(_PeerImages(_paths(d), reader, hdu))

        return factory

    return {
        "torchfits": tf,
        "astropy": _peer("astropy"),
        "fitsio": _peer("fitsio"),
        "cfitsio": _peer("cfitsio"),
    }


def _run(argv: list[str]) -> None:
    import subprocess

    r = subprocess.run(argv, capture_output=True)
    if r.returncode != 0:
        tail = (r.stderr or r.stdout).decode(errors="replace").strip()[-200:]
        raise RuntimeError(f"{argv[0]} exited {r.returncode}: {tail}")


def _tf_cli(*need: str) -> list[str]:
    """``python -m torchfits.cli`` for this worker's subject.

    ``need`` is a subcommand followed by flags its ``--help`` must list; a
    subject without them (an older release) gets ``SkipArm``.
    """
    import subprocess
    import sys

    base = [sys.executable, "-m", "torchfits.cli"]
    if need:
        r = subprocess.run(base + [need[0], "--help"], capture_output=True, text=True)
        missing = [f for f in need[1:] if f not in r.stdout]
        if r.returncode != 0 or missing:
            raise SkipArm(
                f"this torchfits has no `{need[0]}` "
                + (" ".join(missing) if missing else "subcommand")
            )
    return base


def _out_hook(call: Callable[[], Any], out: Path) -> Callable[[], Any]:
    """Remove ``out`` before every timed call (untimed), so tools that refuse
    to overwrite start from the same state."""

    def before() -> None:
        out.unlink(missing_ok=True)

    call.before = before  # type: ignore[attr-defined]
    return call


def _cli_compress(fixture: str) -> dict[str, Factory]:
    """Tile-compress a whole file with RICE_1 from the command line."""

    def tf(d: Path, t: Path) -> Callable[[], Any]:
        cmd = _tf_cli("compress", "--algorithm")
        src, out = fixture_path(d, fixture), t / "tf.fits.fz"
        argv = cmd + ["compress", "--algorithm", "RICE_1", str(src), "-o", str(out)]
        return _out_hook(lambda: _run(argv), out)

    def fp(d: Path, t: Path) -> Callable[[], Any]:
        from benchmarks.comparators import require

        require("fpack")
        src, out = fixture_path(d, fixture), t / "fp.fits.fz"
        argv = ["fpack", "-r", "-O", str(out), str(src)]
        return _out_hook(lambda: _run(argv), out)

    return {"torchfits": tf, "fpack": fp}


def _cli_decompress(fixture: str) -> dict[str, Factory]:
    def tf(d: Path, t: Path) -> Callable[[], Any]:
        cmd = _tf_cli("decompress")
        src, out = fixture_path(d, fixture), t / "tf.fits"
        argv = cmd + ["decompress", str(src), "-o", str(out)]
        return _out_hook(lambda: _run(argv), out)

    def fu(d: Path, t: Path) -> Callable[[], Any]:
        from benchmarks.comparators import require

        require("funpack")
        src, out = fixture_path(d, fixture), t / "fu.fits"
        argv = ["funpack", "-O", str(out), str(src)]
        return _out_hook(lambda: _run(argv), out)

    return {"torchfits": tf, "funpack": fu}


def _cli_verify(fixture: str) -> dict[str, Factory]:
    """Standard conformance check of a clean file (both must say OK)."""

    def tf(d: Path, _t: Path) -> Callable[[], Any]:
        cmd = _tf_cli("verify", "--strict")
        argv = cmd + ["verify", "--strict", str(fixture_path(d, fixture))]
        return lambda: _run(argv)

    def fv(d: Path, _t: Path) -> Callable[[], Any]:
        from benchmarks.comparators import require

        require("fitsverify")
        argv = ["fitsverify", "-q", str(fixture_path(d, fixture))]
        return lambda: _run(argv)

    return {"torchfits": tf, "fitsverify": fv}


def _cli_cutout(fixture: str, box: tuple[int, int, int, int]) -> dict[str, Factory]:
    x1, y1, x2, y2 = box

    def tf(d: Path, t: Path) -> Callable[[], Any]:
        cmd = _tf_cli("cutout", "--box")
        out = t / "tf_cut.fits"
        argv = cmd + [
            "cutout",
            str(fixture_path(d, fixture)),
            "--box",
            f"{x1},{y1},{x2},{y2}",
            "-o",
            str(out),
        ]
        return _out_hook(lambda: _run(argv), out)

    def ic(d: Path, t: Path) -> Callable[[], Any]:
        from benchmarks.comparators import require

        require("imcopy")
        out = t / "ic_cut.fits"
        # CFITSIO image sections are 1-based and inclusive.
        section = f"{fixture_path(d, fixture)}[{x1 + 1}:{x2},{y1 + 1}:{y2}]"
        argv = ["imcopy", section, str(out)]
        return _out_hook(lambda: _run(argv), out)

    return {"torchfits": tf, "imcopy": ic}


def _cli_header(fixture: str) -> dict[str, Factory]:
    def tf(d: Path, _t: Path) -> Callable[[], Any]:
        cmd = _tf_cli("header")
        argv = cmd + ["header", str(fixture_path(d, fixture))]
        return lambda: _run(argv)

    def ap(d: Path, _t: Path) -> Callable[[], Any]:
        import shutil

        if shutil.which("fitsheader") is None:
            raise SkipArm("astropy's fitsheader script is not on PATH")
        argv = ["fitsheader", str(fixture_path(d, fixture))]
        return lambda: _run(argv)

    return {"torchfits": tf, "astropy": ap}


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------

G = ("gate", "standard")
S = ("standard",)

CASES: list[Case] = [
    # image
    Case(
        "image_small_int16",
        "image",
        "read_full",
        "img_small_i16",
        _gen("img_small_i16", 0),
        G,
        "64x64 int16",
    ),
    Case(
        "image_medium_float32",
        "image",
        "read_full",
        "img_medium_f32",
        _gen("img_medium_f32", 0),
        S,
        "1024x1024 float32",
    ),
    Case(
        "image_large_float32",
        "image",
        "read_full",
        "img_large_f32",
        _gen("img_large_f32", 0),
        G,
        "2048x2048 float32 (16 MB)",
    ),
    Case(
        "image_medium_uint8",
        "image",
        "read_full",
        "img_medium_u8",
        _gen("img_medium_u8", 0),
        S,
        "1024x1024 uint8",
    ),
    Case(
        "image_cube_float32",
        "image",
        "read_full",
        "img_cube_f32",
        _gen("img_cube_f32", 0),
        S,
        "16x256x256 float32 cube",
    ),
    Case(
        "image_scaled_int16",
        "image",
        "read_full",
        "img_scaled_i16",
        _gen("img_scaled_i16", 0),
        G,
        "1024x1024 int16, BSCALE/BZERO",
    ),
    Case(
        "image_mef_ext5",
        "image",
        "read_full",
        "mef_8x256",
        _gen("mef_8x256", 5),
        G,
        "MEF, read extension 5 of 8",
    ),
    Case(
        "image_write_float32",
        "image",
        "write",
        "",
        _write((1024, 1024), "float32", None),
        S,
        "write 1024x1024 float32",
    ),
    # cutout
    Case(
        "cutout_large_64",
        "cutout",
        "cutout",
        "img_large_f32",
        _cutout("img_large_f32", 0, (1000, 1000, 1064, 1064)),
        G,
        "64x64 cutout of 2048x2048 float32",
    ),
    Case(
        "cutout_rice_100",
        "cutout",
        "cutout",
        "comp_rice_i16",
        _cutout("comp_rice_i16", 1, (100, 100, 200, 200)),
        G,
        "100x100 cutout of RICE 1024x1024 int16",
    ),
    # compressed
    Case(
        "compressed_rice_int16",
        "compressed",
        "read_full",
        "comp_rice_i16",
        _gen("comp_rice_i16", 1),
        G,
        "RICE_1 1024x1024 int16",
    ),
    Case(
        "compressed_gzip2_int32",
        "compressed",
        "read_full",
        "comp_gzip2_i32",
        _gen("comp_gzip2_i32", 1),
        G,
        "GZIP_2 512x512 int32",
    ),
    Case(
        "compressed_hcompress_int16",
        "compressed",
        "read_full",
        "comp_hcompress_i16",
        _gen("comp_hcompress_i16", 1),
        S,
        "HCOMPRESS_1 512x512 int16",
    ),
    Case(
        "compressed_write_rice_int16",
        "compressed",
        "write",
        "",
        _write((1024, 1024), "int16", "RICE_1"),
        G,
        "write RICE_1 1024x1024 int16",
    ),
    Case(
        "compressed_write_gzip2_int16",
        "compressed",
        "write",
        "",
        _write((512, 512), "int16", "GZIP_2"),
        S,
        "write GZIP_2 512x512 int16",
    ),
    # table
    Case(
        "table_small_read",
        "table",
        "read_full",
        "table_1k",
        _table("table_1k"),
        G,
        "1k rows x 8 cols",
    ),
    Case(
        "table_large_read",
        "table",
        "read_full",
        "table_200k",
        _table("table_200k"),
        G,
        "200k rows x 8 cols",
    ),
    Case(
        "table_narrow_read",
        "table",
        "read_full",
        "table_narrow_100k",
        _table("table_narrow_100k"),
        S,
        "100k rows x 4 narrow cols",
    ),
    Case(
        "table_large_projection",
        "table",
        "projection",
        "table_200k",
        _table("table_200k", columns=["RA", "MAG"]),
        G,
        "200k rows, 2 of 8 cols",
    ),
    Case(
        "table_large_rows",
        "table",
        "row_slice",
        "table_200k",
        _table("table_200k", rows=(100_001, 1_000)),
        G,
        "1k-row window of 200k",
    ),
    Case(
        "table_large_where",
        "table",
        "where",
        "table_200k",
        _table("table_200k", where=("MAG", ">", 25.0)),
        G,
        "where MAG > 25 (~8% keep) on 200k rows",
    ),
    Case(
        "table_small_projection",
        "table",
        "projection",
        "table_1k",
        _table("table_1k", columns=["ID", "FLUX"]),
        S,
        "1k rows, 2 of 8 cols",
    ),
    # header
    Case(
        "header_300_cards",
        "header",
        "read_header",
        "header_300",
        _header("header_300"),
        G,
        "primary header, 300 cards",
    ),
    # loader
    Case(
        "loader_epoch_64",
        "loader",
        "epoch",
        "stamps_64",
        _loader("stamps_64"),
        G,
        "DataLoader epoch, 64 x 64x64 float32 files",
    ),
    Case(
        "loader_workers_rice",
        "loader",
        "epoch",
        "rice_frames_16",
        _loader("rice_frames_16", 4, num_workers=4, hdu=1),
        S,
        "DataLoader epoch, 4 persistent workers, 16 RICE 1024x1024 int16 files",
    ),
    # cli: the torchfits command line against the CFITSIO tools (each arm is
    # one process: interpreter or binary start-up is part of what users pay)
    Case(
        "cli_compress_rice",
        "cli",
        "compress",
        "img_medium_i16",
        _cli_compress("img_medium_i16"),
        S,
        "compress 1024x1024 int16 to RICE_1 (fpack)",
    ),
    Case(
        "cli_decompress_rice",
        "cli",
        "decompress",
        "comp_rice_i16",
        _cli_decompress("comp_rice_i16"),
        S,
        "expand RICE_1 1024x1024 int16 (funpack)",
    ),
    Case(
        "cli_verify_mef",
        "cli",
        "verify",
        "mef_8x256",
        _cli_verify("mef_8x256"),
        S,
        "standard conformance of a 9-HDU MEF (fitsverify)",
    ),
    Case(
        "cli_cutout_large",
        "cli",
        "cutout",
        "img_large_f32",
        _cli_cutout("img_large_f32", (1000, 1000, 1256, 1256)),
        S,
        "256x256 cutout of 2048x2048 float32 to a file (imcopy)",
    ),
    Case(
        "cli_header_300",
        "cli",
        "read_header",
        "header_300",
        _cli_header("header_300"),
        S,
        "print a 300-card header (astropy fitsheader)",
    ),
]


# The RICE decoder matrix (suite "rice", not in the scorecard): every pixel
# type, size and content above read whole, plus a 100x100 cutout of each
# type's smooth 1024x1024 image.
R = ("rice",)
for _t, _dt in _RICE_TYPES.items():
    for _n in _RICE_SIZES:
        for _c in ("smooth", "noisy"):
            _fx = f"rice_{_t}_{_n}_{_c}"
            CASES.append(
                Case(
                    _fx,
                    "compressed",
                    "read_full",
                    _fx,
                    _gen(_fx, 1),
                    R,
                    f"RICE_1 {_n}x{_n} {_dt}, {_c}",
                )
            )
    CASES.append(
        Case(
            f"rice_{_t}_cutout_100",
            "cutout",
            "cutout",
            f"rice_{_t}_1024_smooth",
            _cutout(f"rice_{_t}_1024_smooth", 1, (400, 400, 500, 500)),
            R,
            f"100x100 cutout of RICE_1 1024x1024 {_dt}, smooth",
        )
    )


# Probes (suite "probe", not in the scorecard): loader_epoch_64 with the
# dataset's mmap set to "auto" (read()'s default) and off, against its
# default (on).
P = ("probe",)
for _m, _v in (("auto", "auto"), ("off", False)):
    CASES.append(
        Case(
            f"loader_epoch_64_mmap_{_m}",
            "loader",
            "epoch",
            "stamps_64",
            _loader("stamps_64", mmap=_v),
            P,
            f"DataLoader epoch, 64 x 64x64 float32 files, dataset mmap={_v!r}",
        )
    )


def registry() -> list[Case]:
    """Every case: the local matrix (``CASES``) plus the remote lane."""
    from benchmarks.remote.cases import REMOTE_CASES

    return CASES + REMOTE_CASES


def suite_cases(suite: str, case_filter: str = "") -> list[Case]:
    import re

    rx = re.compile(case_filter) if case_filter else None
    out = [c for c in registry() if suite in c.suites]
    if rx is not None:
        out = [c for c in out if rx.search(c.case_id)]
    return out


def suite_names() -> list[str]:
    return sorted({s for c in registry() for s in c.suites})
