"""CFITSIO direct: the raw C library called through ``ctypes``.

This is the "raw ceiling" comparator (plan §H1, "CFITSIO direct"): every
timed call is a handful of CFITSIO C calls (``ffopen``, ``ffmahd``,
``ffgpv``/``ffgsv``/``ffgtbb``/``ffgcv``/``fffrow``, ``ffppr``, ``ffclos``)
with no Python wrapper library in between, so it measures what CFITSIO itself
costs for the same operation. ``ctypes`` adds about a microsecond per C call,
which is below the noise floor of every case it runs in.

The library is the conda-forge ``libcfitsio`` this environment ships (it
comes with ``fitsverify`` and ``fpack``), or ``TORCHFITS_BENCH_LIBCFITSIO``.
It is not torchfits' vendored CFITSIO, so its version is recorded with the
results (:func:`version`).

Results are returned the way the astropy and fitsio arms return them (torch
tensors, or a dict of tensors for tables), so the arms do the same work.
Headers are the exception: :func:`read_header` returns CFITSIO's raw card
string (``ffhdr2str``), which is the floor any header parser builds on.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

# CFITSIO datatype codes (fitsio.h).
TBYTE, TSBYTE, TLOGICAL, TSTRING = 11, 12, 14, 16
TUSHORT, TSHORT, TUINT, TINT = 20, 21, 30, 31
TLONG, TFLOAT, TULONGLONG, TLONGLONG, TDOUBLE = 41, 42, 80, 81, 82

#: Equivalent image BITPIX (``ffgiet``) -> (CFITSIO datatype, numpy dtype).
IMAGE_TYPES: dict[int, tuple[int, str]] = {
    8: (TBYTE, "u1"),
    10: (TSBYTE, "i1"),
    16: (TSHORT, "i2"),
    20: (TUSHORT, "u2"),
    32: (TINT, "i4"),
    40: (TUINT, "u4"),
    64: (TLONGLONG, "i8"),
    80: (TULONGLONG, "u8"),
    -32: (TFLOAT, "f4"),
    -64: (TDOUBLE, "f8"),
}

#: numpy dtype -> (CFITSIO datatype, BITPIX) for writes.
WRITE_TYPES: dict[str, tuple[int, int]] = {
    "u1": (TBYTE, 8),
    "i2": (TSHORT, 16),
    "i4": (TINT, 32),
    "i8": (TLONGLONG, 64),
    "f4": (TFLOAT, -32),
    "f8": (TDOUBLE, -64),
}

#: Binary-table TFORM letter -> (numpy big-endian type, CFITSIO datatype).
TFORM_TYPES: dict[str, tuple[str, int]] = {
    "L": ("i1", TLOGICAL),
    "B": ("u1", TBYTE),
    "I": (">i2", TSHORT),
    "J": (">i4", TINT),
    "K": (">i8", TLONGLONG),
    "E": (">f4", TFLOAT),
    "D": (">f8", TDOUBLE),
}

#: ``ffeqtyll`` equivalent column type -> (CFITSIO read datatype, numpy dtype).
COLUMN_TYPES: dict[int, tuple[int, str]] = {
    TBYTE: (TBYTE, "u1"),
    TSBYTE: (TSBYTE, "i1"),
    TUSHORT: (TUSHORT, "u2"),
    TSHORT: (TSHORT, "i2"),
    40: (TUINT, "u4"),  # TULONG: 32-bit unsigned (J with TZERO=2**31)
    TLONG: (TINT, "i4"),  # TINT32BIT: a J column
    TFLOAT: (TFLOAT, "f4"),
    TULONGLONG: (TULONGLONG, "u8"),
    TLONGLONG: (TLONGLONG, "i8"),
    TDOUBLE: (TDOUBLE, "f8"),
    83: (83, "c8"),  # TCOMPLEX
    163: (163, "c16"),  # TDBLCOMPLEX
}

CODECS = {"RICE_1": 11, "GZIP_1": 21, "GZIP_2": 22, "PLIO_1": 31, "HCOMPRESS_1": 41}


class CfitsioError(RuntimeError):
    pass


def _candidates() -> list[str]:
    override = os.environ.get("TORCHFITS_BENCH_LIBCFITSIO", "").strip()
    if override:
        return [override]
    out = []
    for prefix in {os.environ.get("CONDA_PREFIX", ""), sys.prefix}:
        if prefix:
            for name in ("libcfitsio.so", "libcfitsio.dylib"):
                p = Path(prefix) / "lib" / name
                if p.exists():
                    out.append(str(p))
    found = ctypes.util.find_library("cfitsio")
    if found:
        out.append(found)
    return out


@lru_cache(maxsize=1)
def library() -> ctypes.CDLL:
    """Load libcfitsio, or raise :class:`CfitsioError` naming what was tried."""
    tried = _candidates()
    for cand in tried:
        try:
            lib = ctypes.CDLL(cand)
        except OSError:
            continue
        _declare(lib)
        lib._path = cand  # type: ignore[attr-defined]
        return lib
    raise CfitsioError(
        "libcfitsio not found (tried: "
        + (", ".join(tried) or "nothing")
        + "); it ships with the harness env's fitsverify/fpack, or set "
        "TORCHFITS_BENCH_LIBCFITSIO"
    )


def missing() -> str:
    """Empty when libcfitsio loads, else why not."""
    try:
        library()
    except CfitsioError as exc:
        return str(exc)
    return ""


def version() -> str:
    lib = library()
    v = ctypes.c_float(0.0)
    lib.ffvers(ctypes.byref(v))
    real = Path(os.path.realpath(lib._path)).name  # type: ignore[attr-defined]
    return f"{v.value:.2f} ({real})"


_P = ctypes.c_void_p
_I = ctypes.c_int
_IP = ctypes.POINTER(ctypes.c_int)
_LL = ctypes.c_longlong
_LP = ctypes.POINTER(ctypes.c_long)


def _declare(lib: ctypes.CDLL) -> None:
    sig = {
        "ffopen": [ctypes.POINTER(_P), ctypes.c_char_p, _I, _IP],
        "ffinit": [ctypes.POINTER(_P), ctypes.c_char_p, _IP],
        "ffclos": [_P, _IP],
        "ffmahd": [_P, _I, _IP, _IP],
        "ffgiet": [_P, _IP, _IP],
        "ffgidm": [_P, _IP, _IP],
        "ffgiszll": [_P, _I, ctypes.POINTER(_LL), _IP],
        "ffgpv": [_P, _I, _LL, _LL, _P, _P, _IP, _IP],
        "ffgsv": [_P, _I, _LP, _LP, _LP, _P, _P, _IP, _IP],
        "ffhdr2str": [_P, _I, _P, _I, ctypes.POINTER(ctypes.c_char_p), _IP, _IP],
        "fffree": [_P, _IP],
        "ffgnrwll": [_P, ctypes.POINTER(_LL), _IP],
        "ffgncl": [_P, _IP, _IP],
        "ffgkyj": [_P, ctypes.c_char_p, _LP, ctypes.c_char_p, _IP],
        "ffgkys": [_P, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, _IP],
        "ffgcno": [_P, _I, ctypes.c_char_p, _IP, _IP],
        "ffeqtyll": [_P, _I, _IP, ctypes.POINTER(_LL), ctypes.POINTER(_LL), _IP],
        "ffgtbb": [_P, _LL, _LL, _LL, _P, _IP],
        "ffgcv": [_P, _I, _I, _LL, _LL, _LL, _P, _P, _IP, _IP],
        "fffrow": [_P, ctypes.c_char_p, ctypes.c_long, ctypes.c_long, _LP, _P, _IP],
        "ffcrim": [_P, _I, _I, _LP, _IP],
        "ffppr": [_P, _I, _LL, _LL, _P, _IP],
        "fits_set_compression_type": [_P, _I, _IP],
        "ffgerr": [_I, ctypes.c_char_p],
        "ffvers": [ctypes.POINTER(ctypes.c_float)],
    }
    for name, args in sig.items():
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = ctypes.c_int if name != "ffvers" else ctypes.c_float


def _check(status: ctypes.c_int, what: str) -> None:
    if status.value:
        buf = ctypes.create_string_buffer(31)
        library().ffgerr(status.value, buf)
        raise CfitsioError(
            f"{what}: CFITSIO status {status.value} ({buf.value.decode()})"
        )


class File:
    """One open ``fitsfile*`` (a context manager)."""

    def __init__(self, path: str | os.PathLike[str], *, create: bool = False):
        self.lib = library()
        self.ptr = _P()
        st = _I(0)
        name = os.fsencode(("!" if create else "") + os.fspath(path))
        if create:
            self.lib.ffinit(ctypes.byref(self.ptr), name, ctypes.byref(st))
        else:
            self.lib.ffopen(ctypes.byref(self.ptr), name, 0, ctypes.byref(st))
        _check(st, f"open {path}")

    def __enter__(self) -> "File":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def close(self) -> None:
        if self.ptr:
            st = _I(0)
            self.lib.ffclos(self.ptr, ctypes.byref(st))
            self.ptr = _P()
            _check(st, "close")

    def move(self, hdu: int) -> None:
        """Move to HDU ``hdu`` (0-based, like torchfits/astropy/fitsio)."""
        st = _I(0)
        kind = _I(0)
        self.lib.ffmahd(self.ptr, hdu + 1, ctypes.byref(kind), ctypes.byref(st))
        _check(st, f"move to HDU {hdu}")

    # -- images ------------------------------------------------------------

    def image_info(self) -> tuple[tuple[int, ...], int, np.dtype]:
        st = _I(0)
        bitpix, naxis = _I(0), _I(0)
        self.lib.ffgiet(self.ptr, ctypes.byref(bitpix), ctypes.byref(st))
        self.lib.ffgidm(self.ptr, ctypes.byref(naxis), ctypes.byref(st))
        dims = (_LL * max(1, naxis.value))()
        self.lib.ffgiszll(self.ptr, naxis.value, dims, ctypes.byref(st))
        _check(st, "image size")
        code, dt = IMAGE_TYPES[bitpix.value]
        shape = tuple(int(dims[i]) for i in range(naxis.value))[::-1]
        return shape, code, np.dtype(dt)

    def read_image(self) -> np.ndarray:
        shape, code, dt = self.image_info()
        out = np.empty(shape, dtype=dt)
        st, anynul = _I(0), _I(0)
        self.lib.ffgpv(
            self.ptr,
            code,
            1,
            out.size,
            None,
            out.ctypes.data,
            ctypes.byref(anynul),
            ctypes.byref(st),
        )
        _check(st, "read image")
        return out

    def read_section(self, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
        """2-D section, 0-based with exclusive ends (torchfits.read_subset)."""
        _shape, code, dt = self.image_info()
        out = np.empty((y2 - y1, x2 - x1), dtype=dt)
        blc = (ctypes.c_long * 2)(x1 + 1, y1 + 1)
        trc = (ctypes.c_long * 2)(x2, y2)
        inc = (ctypes.c_long * 2)(1, 1)
        st, anynul = _I(0), _I(0)
        self.lib.ffgsv(
            self.ptr,
            code,
            blc,
            trc,
            inc,
            None,
            out.ctypes.data,
            ctypes.byref(anynul),
            ctypes.byref(st),
        )
        _check(st, "read section")
        return out

    def header_string(self) -> str:
        st, nkeys = _I(0), _I(0)
        raw = ctypes.c_char_p()
        self.lib.ffhdr2str(
            self.ptr,
            0,
            None,
            0,
            ctypes.byref(raw),
            ctypes.byref(nkeys),
            ctypes.byref(st),
        )
        _check(st, "header to string")
        text = (raw.value or b"").decode("ascii", "replace")
        self.lib.fffree(raw, ctypes.byref(st))
        return text

    # -- tables ------------------------------------------------------------

    def _key_long(self, key: str) -> int:
        st, v = _I(0), ctypes.c_long(0)
        self.lib.ffgkyj(self.ptr, key.encode(), ctypes.byref(v), None, ctypes.byref(st))
        _check(st, f"keyword {key}")
        return int(v.value)

    def _key_str(self, key: str) -> str:
        st = _I(0)
        buf = ctypes.create_string_buffer(72)
        self.lib.ffgkys(self.ptr, key.encode(), buf, None, ctypes.byref(st))
        _check(st, f"keyword {key}")
        return buf.value.decode().strip()

    def nrows(self) -> int:
        st, n = _I(0), _LL(0)
        self.lib.ffgnrwll(self.ptr, ctypes.byref(n), ctypes.byref(st))
        _check(st, "row count")
        return int(n.value)

    def row_dtype(self) -> np.dtype:
        """Big-endian structured dtype of one binary-table row (no TSCAL)."""
        st, ncols = _I(0), _I(0)
        self.lib.ffgncl(self.ptr, ctypes.byref(ncols), ctypes.byref(st))
        _check(st, "column count")
        fields = []
        for i in range(1, ncols.value + 1):
            name = self._key_str(f"TTYPE{i}")
            tform = self._key_str(f"TFORM{i}")
            digits = "".join(ch for ch in tform if ch.isdigit())
            letter = tform[len(digits)]
            rep = int(digits) if digits else 1
            if letter == "A":
                fields.append((name, f"S{rep}"))
                continue
            if letter not in TFORM_TYPES:
                raise CfitsioError(f"TFORM {tform!r} is not handled by this driver")
            base = TFORM_TYPES[letter][0]
            fields.append((name, base) if rep == 1 else (name, base, (rep,)))
        dt = np.dtype(fields)
        width = self._key_long("NAXIS1")
        if dt.itemsize != width:
            raise CfitsioError(f"row dtype is {dt.itemsize} bytes, NAXIS1={width}")
        return dt

    def read_rows(self, first: int = 1, count: int | None = None) -> np.ndarray:
        """Raw rows (``ffgtbb``) viewed as a big-endian record array."""
        dt = self.row_dtype()
        n = self.nrows() - first + 1 if count is None else count
        buf = np.empty(n * dt.itemsize, dtype=np.uint8)
        st = _I(0)
        self.lib.ffgtbb(self.ptr, first, 1, buf.size, buf.ctypes.data, ctypes.byref(st))
        _check(st, "read rows")
        return buf.view(dt)

    def column_number(self, name: str) -> int:
        st, num = _I(0), _I(0)
        self.lib.ffgcno(self.ptr, 0, name.encode(), ctypes.byref(num), ctypes.byref(st))
        _check(st, f"column {name}")
        return int(num.value)

    def read_column(self, name: str, dtype: np.dtype | None = None) -> np.ndarray:
        """One numeric scalar column, converted by CFITSIO (``ffgcv``)."""
        num = self.column_number(name)
        if dtype is None:
            dtype = np.dtype(self.row_dtype()[name].base.newbyteorder("="))
        code = _datatype_for(dtype)
        n = self.nrows()
        out = np.empty(n, dtype=dtype)
        st, anynul = _I(0), _I(0)
        self.lib.ffgcv(
            self.ptr,
            code,
            num,
            1,
            1,
            n,
            None,
            out.ctypes.data,
            ctypes.byref(anynul),
            ctypes.byref(st),
        )
        _check(st, f"read column {name}")
        return out

    def read_column_scaled(
        self, name: str, first: int = 1, count: int | None = None
    ) -> np.ndarray | None:
        """A fixed-width numeric column (scalar or vector) in the type CFITSIO
        reports after TSCAL/TZERO (``ffeqtyll``), read with ``ffgcv``; ``None``
        for strings, logicals, bits and variable-length columns."""
        num = self.column_number(name)
        st, code, repeat, width = _I(0), _I(0), _LL(0), _LL(0)
        self.lib.ffeqtyll(
            self.ptr,
            num,
            ctypes.byref(code),
            ctypes.byref(repeat),
            ctypes.byref(width),
            ctypes.byref(st),
        )
        _check(st, f"column type {name}")
        if code.value not in COLUMN_TYPES:  # negative (VLA), TSTRING, TLOGICAL, TBIT
            return None
        read_code, dt = COLUMN_TYPES[code.value]
        n = (self.nrows() - first + 1) if count is None else count
        rep = int(repeat.value)
        out = np.empty((n, rep) if rep != 1 else n, dtype=dt)
        if out.size:
            anynul = _I(0)
            self.lib.ffgcv(
                self.ptr,
                read_code,
                num,
                first,
                1,
                out.size,
                None,
                out.ctypes.data,
                ctypes.byref(anynul),
                ctypes.byref(st),
            )
            _check(st, f"read column {name}")
        return out

    def find_rows(self, expr: str) -> np.ndarray:
        """Boolean row mask from CFITSIO's own expression parser (``fffrow``)."""
        n = self.nrows()
        status_buf = np.zeros(n, dtype=np.uint8)
        st, ngood = _I(0), ctypes.c_long(0)
        self.lib.fffrow(
            self.ptr,
            expr.encode(),
            1,
            n,
            ctypes.byref(ngood),
            status_buf.ctypes.data,
            ctypes.byref(st),
        )
        _check(st, f"find rows {expr!r}")
        return status_buf.view(bool)

    # -- writes ------------------------------------------------------------

    def write_image(self, data: np.ndarray, compress: str | None = None) -> None:
        data = np.ascontiguousarray(data)
        key = data.dtype.str.lstrip("<>=|")
        code, bitpix = WRITE_TYPES[key]
        st = _I(0)
        if compress:
            self.lib.fits_set_compression_type(
                self.ptr, CODECS[compress], ctypes.byref(st)
            )
        naxes = (ctypes.c_long * data.ndim)(*data.shape[::-1])
        self.lib.ffcrim(self.ptr, bitpix, data.ndim, naxes, ctypes.byref(st))
        self.lib.ffppr(self.ptr, code, 1, data.size, data.ctypes.data, ctypes.byref(st))
        _check(st, "write image")


def _datatype_for(dtype: np.dtype) -> int:
    for code, dt in IMAGE_TYPES.values():
        if np.dtype(dt) == dtype:
            return code
    raise CfitsioError(f"no CFITSIO datatype for {dtype}")


# --------------------------------------------------------------------------
# One-call helpers used by the benchmark arms and parity tests
# --------------------------------------------------------------------------


def read_image(path: str | os.PathLike[str], hdu: int = 0) -> np.ndarray:
    with File(path) as f:
        f.move(hdu)
        return f.read_image()


def read_section(
    path: str | os.PathLike[str], hdu: int, box: tuple[int, int, int, int]
) -> np.ndarray:
    with File(path) as f:
        f.move(hdu)
        return f.read_section(*box)


def read_header(path: str | os.PathLike[str], hdu: int = 0) -> str:
    with File(path) as f:
        f.move(hdu)
        return f.header_string()


def read_table(
    path: str | os.PathLike[str], hdu: int = 1, first: int = 1, count: int | None = None
) -> np.ndarray:
    with File(path) as f:
        f.move(hdu)
        return f.read_rows(first, count)


def read_columns(
    path: str | os.PathLike[str], hdu: int, columns: list[str]
) -> dict[str, np.ndarray]:
    with File(path) as f:
        f.move(hdu)
        return {c: f.read_column(c) for c in columns}


def read_where(
    path: str | os.PathLike[str], hdu: int, column: str, expr: str
) -> np.ndarray:
    with File(path) as f:
        f.move(hdu)
        mask = f.find_rows(expr)
        return f.read_column(column)[mask]


def write_image(
    path: str | os.PathLike[str], data: np.ndarray, compress: str | None = None
) -> None:
    with File(path, create=True) as f:
        f.write_image(data, compress)
