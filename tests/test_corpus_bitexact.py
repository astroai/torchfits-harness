"""Bit-exact read parity on the corpus (plan §H4, exit gate §0.4).

``test_corpus_parity.py`` checks values with float tolerances against
astropy. This module is the stricter gate: for every corpus file present
(real archive files and the marked synthetic stand-ins of the CI tier; set
``TORCHFITS_CORPUS_TIER=full`` for the whole corpus), every image and every
binary-table column torchfits reads must be **bit-identical** to

* CFITSIO direct (``benchmarks/cfitsio_ctypes.py``: ``ffgpv`` / ``ffgsv`` for
  images, ``ffgcv`` in the TSCAL/TZERO-equivalent type for numeric columns),
* fitsio (another CFITSIO binding; not for ``.gz`` containers), and
* astropy -- exactly for unscaled data; for a ``BSCALE``/``BZERO`` image the
  oracle is astropy's raw integers scaled in double and cast once, which is
  what CFITSIO does (astropy's own float32 scaling rounds differently, see
  ``test_corpus_parity._scaled_float_atol``).

"Bit-identical" means: same shape; for floats the same NaN positions and the
same bit pattern everywhere else (so -0.0 and 0.0 differ); for integers the
same values (a dtype difference that loses nothing, e.g. uint16 vs int32, is
allowed and listed by ``test_dtype_disagreements_are_lossless``); integer
TNULL cells must be torchfits nulls exactly where the raw value is TNULL.

fpack-compressed tables (``ZTABLE``) are compared with their ``funpack``
output, since astropy and fitsio read the compressed bintable as is.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import pyarrow as pa  # noqa: E402
import torchfits  # noqa: E402
import torchfits.table as tf_table  # noqa: E402
from astropy.io import fits  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import cfitsio_ctypes as cf  # noqa: E402
from benchmarks import corpus  # noqa: E402

TIER = os.environ.get("TORCHFITS_CORPUS_TIER", "ci")
SOURCES = [s for s in corpus.sources(tier=TIER) if s["kind"] != "astropy"]
IDS = [s["id"] + ("[synthetic]" if s.get("synthetic") else "") for s in SOURCES]

#: Above this many pixels an image is compared on a central window.
FULL_IMAGE_PIXELS = 16 * 1024**2
#: Rows compared at the start (and end) of each table.
ROWS = 2000
#: HDUs compared per file at most (the CFHT frames have 41).
MAX_HDUS = 12


def _bitexact(got: np.ndarray, ref: np.ndarray, what: str) -> None:
    got = np.asarray(got)
    ref = np.asarray(ref)
    assert got.shape == ref.shape, f"{what}: shape {got.shape} != {ref.shape}"
    if got.dtype.kind in "iub" and ref.dtype.kind in "iub":
        np.testing.assert_array_equal(
            got.astype(object), ref.astype(object), err_msg=what
        )
        return
    if got.dtype.kind == "c" or ref.dtype.kind == "c":
        _bitexact(got.real, ref.real, what + " (real)")
        _bitexact(got.imag, ref.imag, what + " (imag)")
        return
    # float32 -> float64 is exact, so the comparison is bitwise either way.
    g = got.astype(np.float64)
    r = ref.astype(np.float64)
    gnan, rnan = np.isnan(g), np.isnan(r)
    np.testing.assert_array_equal(gnan, rnan, err_msg=f"{what}: NaN positions")
    gb = g.view(np.uint64)[~gnan]
    rb = r.view(np.uint64)[~rnan]
    bad = np.flatnonzero(gb != rb)
    assert bad.size == 0, (
        f"{what}: {bad.size} values differ in bits, first at flat index "
        f"{bad[0]}: {g[~gnan][bad[0]]!r} vs {r[~rnan][bad[0]]!r}"
    )


def _file(source: dict[str, Any], tmp_path: Path) -> tuple[Path, Path]:
    """(file torchfits reads, file the oracles read)."""
    path = corpus.require(source)
    if isinstance(path, list):
        pytest.skip("multi-file source")
    path = Path(path)
    if "compressed_table" not in corpus.families(source):
        return path, path
    funpack = shutil.which("funpack")
    if funpack is None:
        pytest.skip("funpack not on PATH")
    ref = tmp_path / "funpacked.fits"
    subprocess.run([funpack, "-O", str(ref), str(path)], check=True)
    return path, ref


def _is_gz(path: Path) -> bool:
    return path.suffix == ".gz"


def _hdu_indices(hdul: Any) -> list[int]:
    n = len(hdul)
    if n <= MAX_HDUS:
        return list(range(n))
    step = max(1, n // MAX_HDUS)
    return sorted(set(range(0, n, step)) | {n - 1})


# --------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------


def _window(shape: tuple[int, ...]) -> tuple[int, int, int, int] | None:
    if int(np.prod(shape)) <= FULL_IMAGE_PIXELS or len(shape) != 2:
        return None
    y0 = max(0, shape[0] // 2 - 256)
    x0 = max(0, shape[1] // 2 - 256)
    return x0, y0, min(shape[1], x0 + 512), min(shape[0], y0 + 512)


def _astropy_oracle(hdu: Any, tf_dtype: np.dtype) -> np.ndarray:
    """astropy's pixels, scaled the CFITSIO way when the HDU is scaled."""
    scale = float(hdu.header.get("BSCALE", 1.0) or 1.0)
    zero = float(hdu.header.get("BZERO", 0.0) or 0.0)
    raw = np.asarray(hdu.data)
    if scale == 1.0 and zero == 0.0:
        return raw
    if tf_dtype.kind in "iu" and scale == 1.0 and zero == int(zero):
        # The unsigned-integer convention (BZERO = 2**(BITPIX-1)): exact.
        return (raw.astype(np.int64) + int(zero)).astype(tf_dtype)
    scaled = raw.astype(np.float64) * scale + zero
    return scaled.astype(tf_dtype)


@pytest.mark.parametrize("source", SOURCES, ids=IDS)
def test_image_pixels_bitexact(source: dict[str, Any], tmp_path: Path) -> None:
    path, ref = _file(source, tmp_path)
    fitsio = pytest.importorskip("fitsio")
    compared = 0
    with fits.open(ref) as hdul:
        for index in _hdu_indices(hdul):
            hdu = hdul[index]
            if isinstance(hdu, (fits.BinTableHDU, fits.TableHDU, fits.GroupsHDU)):
                continue
            if not hdu.header.get("NAXIS", 0) or hdu.data is None:
                continue
            shape = tuple(int(v) for v in hdu.shape)
            box = _window(shape)
            where = f"{source['id']} hdu {index}"
            if box is None:
                got = torchfits.read_tensor(str(path), index).numpy()
                direct = cf.read_image(ref, index)
            else:
                got = torchfits.read_subset(str(path), index, *box).numpy()
                direct = cf.read_section(ref, index, box)
            _bitexact(got, direct, f"{where} vs CFITSIO direct")
            if not _is_gz(ref):
                fi = fitsio.read(str(ref), ext=index)
                if box is not None:
                    x0, y0, x1, y1 = box
                    fi = fi[y0:y1, x0:x1]
                _bitexact(got, fi, f"{where} vs fitsio")
            with fits.open(ref, do_not_scale_image_data=True) as raw_hdul:
                raw = raw_hdul[index]
                if box is not None:
                    x0, y0, x1, y1 = box
                    raw = fits.ImageHDU(raw.section[y0:y1, x0:x1], header=raw.header)
                ap = _astropy_oracle(raw, got.dtype)
            _bitexact(got, ap, f"{where} vs astropy (raw, scaled in double)")
            compared += 1
    if not compared:
        pytest.skip("no image HDU")


@pytest.mark.parametrize("source", SOURCES, ids=IDS)
def test_random_groups_bitexact(source: dict[str, Any], tmp_path: Path) -> None:
    path, ref = _file(source, tmp_path)
    with fits.open(ref) as hdul:
        if not isinstance(hdul[0], fits.GroupsHDU):
            pytest.skip("no random-groups primary")
        expected = hdul[0].data
        got = torchfits.read(str(path), hdu=0)
        _bitexact(np.asarray(got.data), np.asarray(expected.data), "random-groups data")
        names = list(expected.parnames)
        assert [n.upper() for n in got.parnames] == [n.upper() for n in names]
        for name in dict.fromkeys(names):
            # astropy sums repeated names (DATE, DATE) in double, as CFITSIO does.
            _bitexact(
                np.asarray(got.par(name)),
                np.asarray(expected.par(name)),
                f"random-groups parameter {name}",
            )


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------


def _arrow_numpy(column: Any) -> tuple[np.ndarray, np.ndarray]:
    """(values, null mask) of a torchfits Arrow column; vectors as 2-D."""
    if isinstance(column, pa.ChunkedArray):
        column = column.combine_chunks()
    if pa.types.is_fixed_size_list(column.type):
        width = column.type.list_size
        values = column.flatten().to_numpy(zero_copy_only=False)
        return values.reshape(len(column), width), np.asarray(
            column.is_null().to_numpy(zero_copy_only=False)
        )
    mask = np.asarray(column.is_null().to_numpy(zero_copy_only=False))
    if column.null_count and (
        pa.types.is_integer(column.type) or pa.types.is_boolean(column.type)
    ):
        column = column.fill_null(0)
    return column.to_numpy(zero_copy_only=False), mask


def _tnull(header: Any, col_index: int) -> int | None:
    v = header.get(f"TNULL{col_index}")
    return int(v) if v is not None else None


def _windows(nrows: int) -> list[tuple[int, int]]:
    out = [(0, min(ROWS, nrows))]
    if nrows > ROWS:
        out.append((max(ROWS, nrows - ROWS), nrows))
    return out


@pytest.mark.parametrize("source", SOURCES, ids=IDS)
def test_table_columns_bitexact(source: dict[str, Any], tmp_path: Path) -> None:
    path, ref = _file(source, tmp_path)
    fitsio = pytest.importorskip("fitsio")
    compared = 0
    with fits.open(ref, memmap=True) as hdul:
        for index in _hdu_indices(hdul):
            hdu = hdul[index]
            if not isinstance(hdu, fits.BinTableHDU):
                continue
            nrows = int(hdu.header["NAXIS2"])
            assert torchfits.read_nrows(str(path), index) == nrows
            names = list(hdu.columns.names)
            formats = [str(f) for f in hdu.columns.formats]
            for start, stop in _windows(nrows):
                if stop <= start:
                    continue
                arrow = tf_table.read(str(path), hdu=index, row_slice=(start, stop))
                fi = None
                if not _is_gz(ref):
                    fi = fitsio.read(str(ref), ext=index, rows=np.arange(start, stop))
                with cf.File(ref) as f:
                    f.move(index)
                    for col_index, (name, fmt) in enumerate(
                        zip(names, formats), start=1
                    ):
                        if "P" in fmt or "Q" in fmt:
                            continue  # variable-length: test_vla_columns_exact
                        where = (
                            f"{source['id']} hdu {index} col {name} rows {start}:{stop}"
                        )
                        got, nulls = _arrow_numpy(arrow[name])
                        direct = f.read_column_scaled(name, start + 1, stop - start)
                        tnull = _tnull(hdu.header, col_index)
                        if direct is not None:
                            if (
                                tnull is not None
                                and direct.dtype.kind in "iu"
                                and direct.ndim == 1
                            ):
                                # Raw sentinel cells are nulls in torchfits.
                                np.testing.assert_array_equal(
                                    nulls, direct == tnull, err_msg=where + " TNULL"
                                )
                                direct = np.where(direct == tnull, 0, direct)
                                got = np.where(nulls, 0, got)
                            else:
                                # Vector cells keep TNULL sentinels as values.
                                assert not nulls.any(), where + ": unexpected nulls"
                            _bitexact(got, direct, where + " vs CFITSIO direct")
                            tscal = float(hdu.header.get(f"TSCAL{col_index}", 1.0))
                            if tscal == 1.0:
                                # astropy: exact for unscaled and TZERO-offset
                                # integer columns (scaled floats use float32
                                # in astropy; CFITSIO direct covers them).
                                ap = np.asarray(hdu.data[name][start:stop])
                                if tnull is not None and ap.ndim == 1:
                                    ap = np.where(ap == tnull, 0, ap)
                                _bitexact(got, ap, where + " vs astropy")
                            compared += 1
                        if fi is None:
                            continue
                        expected = np.asarray(fi[name])
                        if expected.dtype.kind in "SU":
                            exp_s = [
                                (
                                    v.decode("ascii", "replace")
                                    if isinstance(v, bytes)
                                    else str(v)
                                ).rstrip()
                                for v in expected
                            ]
                            got_s = [str(v).rstrip() for v in got]
                            assert got_s == exp_s, where + " vs fitsio (strings)"
                        elif direct is None:
                            # logicals and bit columns: fitsio's booleans.
                            _bitexact(
                                np.asarray(got, dtype=bool),
                                expected.astype(bool),
                                where + " vs fitsio",
                            )
                        compared += 1
    if not compared:
        pytest.skip("no binary-table column")


@pytest.mark.parametrize("source", SOURCES, ids=IDS)
def test_vla_columns_exact(source: dict[str, Any], tmp_path: Path) -> None:
    path, ref = _file(source, tmp_path)
    compared = 0
    with fits.open(ref) as hdul:
        for index, hdu in enumerate(hdul):
            if not isinstance(hdu, fits.BinTableHDU):
                continue
            for name, fmt in zip(hdu.columns.names, hdu.columns.formats):
                if "P" not in str(fmt) and "Q" not in str(fmt):
                    continue
                n = min(ROWS, len(hdu.data))
                arrow = tf_table.read(str(path), hdu=index, row_slice=(0, n))
                got = arrow[name].to_pylist()
                for row in range(n):
                    _bitexact(
                        np.asarray(got[row]),
                        np.asarray(hdu.data[name][row]),
                        f"{source['id']} hdu {index} col {name} row {row}",
                    )
                compared += 1
    if not compared:
        pytest.skip("no variable-length column")


def test_dtype_disagreements_are_lossless() -> None:
    """Values compare exactly above even when dtypes differ; list them here."""
    seen: list[str] = []
    for source in SOURCES:
        if not corpus.source_available(source) or "compressed_table" in corpus.families(
            source
        ):
            continue
        path = corpus.source_path(source)
        with fits.open(path) as hdul:
            for index in _hdu_indices(hdul)[:4]:
                hdu = hdul[index]
                if isinstance(hdu, (fits.BinTableHDU, fits.TableHDU, fits.GroupsHDU)):
                    continue
                if not hdu.header.get("NAXIS", 0) or _window(tuple(hdu.shape)):
                    continue
                with cf.File(path) as f:
                    f.move(index)
                    _shape, _code, direct_dtype = f.image_info()
                got = torchfits.read_tensor(str(path), index)
                got_np = np.dtype(str(got.dtype).replace("torch.", ""))
                if got_np != direct_dtype:
                    assert np.can_cast(direct_dtype, got_np, "safe"), (
                        source["id"],
                        index,
                        direct_dtype,
                        got_np,
                    )
                    seen.append(f"{source['id']}[{index}]: {direct_dtype}->{got_np}")
    print("lossless dtype differences:", seen or "none")
