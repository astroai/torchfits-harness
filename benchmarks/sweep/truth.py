"""What a FITS file says, by its bytes, and how to compare it with what was read."""

from __future__ import annotations

import bz2
import contextlib
import gzip
import re
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

#: Cells with one of these codes, and the NumPy type of their bytes.
TYPES = {
    "B": "u1",
    "I": ">i2",
    "J": ">i4",
    "K": ">i8",
    "E": ">f4",
    "D": ">f8",
    "C": ">c8",
    "M": ">c16",
    # Not in the standard. Some programs write them, and CFITSIO reads them.
    "S": "i1",
    "U": ">u2",
    "V": ">u4",
    "W": ">u8",
}
#: What a TZERO makes of an integer column whose TSCAL is 1.
OFFSETS = {
    ("B", -128): "i1",
    ("I", 2**15): "u2",
    ("J", 2**31): "u4",
    ("K", 2**63): "u8",
}
PIXELS = {8: "u1", 16: ">i2", 32: ">i4", 64: ">i8", -32: ">f4", -64: ">f8"}


class Sweep:
    """The findings of one file."""

    def __init__(self, path: Path) -> None:
        self.path = str(path)
        self.found: list[dict[str, Any]] = []

    def say(self, kind: str, hdu: Any = None, detail: str = "") -> None:
        line = {"file": self.path, "hdu": hdu, "kind": kind, "detail": detail[:600]}
        self.found.append(line)

    @contextlib.contextmanager
    def trying(self, kind: str, hdu: Any = None, about: str = "") -> Iterator[None]:
        """An error is a finding."""
        try:
            yield
        except Exception as error:  # noqa: BLE001 - all of them are findings
            self.say(kind, hdu, f"{about}{type(error).__name__}: {error}")


def plain_copy(path: Path, folder: str) -> Path:
    """The file, or a copy of it that is not compressed as a whole."""
    with path.open("rb") as file:
        magic = file.read(4)
    copy = Path(folder) / "plain.fits"
    if magic[:2] == b"\x1f\x8b":
        copy.write_bytes(gzip.decompress(path.read_bytes()))
    elif magic[:3] == b"BZh":
        copy.write_bytes(bz2.decompress(path.read_bytes()))
    elif magic[:2] == b"\x1f\x9d":  # compress(1)
        with copy.open("wb") as out:
            subprocess.run(["gzip", "-dc", str(path)], stdout=out, check=True)
    else:
        return path
    return copy


def number(value: Any, default: float) -> float | int:
    """A number of a header, as an integer if it is one."""
    if value is None or isinstance(value, (str, bool)):
        return default
    return int(value) if float(value).is_integer() else float(value)


class Column:
    """What the header says of a column of a binary table."""

    def __init__(self, header: Any, index: int, offset: int) -> None:
        self.name = str(header.get(f"TTYPE{index}", "")).strip()
        self.form = str(header[f"TFORM{index}"]).strip()
        parts = re.match(r"\s*(\d*)\s*([A-Za-z])(.*)", self.form)
        if parts is None:
            raise ValueError(f"TFORM{index} = {self.form!r}")
        self.repeat = int(parts[1]) if parts[1] else 1
        self.code = parts[2].upper()
        self.offset = offset
        self.element = ""
        if self.code in "PQ":
            self.element = parts[3].strip()[:1].upper()
            self.width = (8 if self.code == "P" else 16) * self.repeat
        elif self.code == "X":
            self.width = (self.repeat + 7) // 8
        elif self.code in "AL":
            self.width = self.repeat
        else:
            self.width = self.repeat * np.dtype(TYPES[self.code]).itemsize
        self.shape = self.shape_of(str(header.get(f"TDIM{index}", "")))
        self.scale = number(header.get(f"TSCAL{index}"), 1)
        self.zero = number(header.get(f"TZERO{index}"), 0)
        null = header.get(f"TNULL{index}")
        self.null = null if type(null) is int else None

    def shape_of(self, dim: str) -> tuple[int, ...]:
        """The axes of a cell, slowest first, if it has more than one."""
        axes = re.fullmatch(r"\((\d+(?:,\d+)+)\)", re.sub(r"\s", "", dim))
        found = tuple(int(axis) for axis in axes[1].split(",")[::-1]) if axes else ()
        return found if int(np.prod(found)) == self.repeat else ()

    def texts(self, cell: bytes) -> list[str]:
        """The texts of a cell. Each ends at a zero byte, and blanks at its end do not count."""
        width = self.shape[-1] if self.shape else max(1, len(cell))
        parts = [cell[i : i + width] for i in range(0, len(cell), width)]
        return [p.split(b"\0")[0].rstrip(b" ").decode("latin-1") for p in parts]

    def values(self, raw: np.ndarray, code: str = "") -> tuple[np.ndarray, Any]:
        """The numbers that stored ones mean, and which of them are missing."""
        code = code or self.code
        missing = None
        if self.null is not None and raw.dtype.kind in "iu":
            missing = raw == self.null
        if self.scale == 1 and self.zero == 0:
            return raw.astype(raw.dtype.newbyteorder("=")), missing
        if raw.dtype.kind == "c":
            return raw * self.scale + self.zero, missing
        if self.scale == 1 and (made := OFFSETS.get((code, self.zero))):
            sign = np.array(1, made).dtype
            # The offset turns the highest bit and nothing else.
            bits = raw.astype(raw.dtype.newbyteorder("=")).view(f"u{sign.itemsize}")
            top = np.array(1, bits.dtype) << np.array(8 * sign.itemsize - 1, bits.dtype)
            return (bits ^ top).view(sign), missing
        return raw.astype("f8") * float(self.scale) + float(self.zero), missing


def columns_of(header: Any) -> list[Column]:
    found, offset = [], 0
    for index in range(1, header["TFIELDS"] + 1):
        found.append(Column(header, index, offset))
        offset += found[-1].width
    return found


def difference(got: Any, want: Any, missing: Any = None) -> str:
    """What is different, or nothing. ``want`` may have more digits than ``got``."""
    got, want = np.asarray(got), np.asarray(want)
    if got.size == want.size and got.shape != want.shape:
        if (
            got.shape.count(1) == len(got.shape)
            or got.squeeze().shape == want.squeeze().shape
        ):
            got = got.reshape(want.shape)
    if got.shape != want.shape:
        return f"shape {got.shape} and not {want.shape}"
    there = np.ones(want.shape, bool) if missing is None else ~missing
    if got.dtype.kind in "iub" and want.dtype.kind in "iub":
        bad = there & (got != want)
        if got.dtype.kind != want.dtype.kind:  # int64 beside uint64
            bad = there & (got.astype(object) != want.astype(object))
        words = ""
    elif got.dtype.kind == "c" or want.dtype.kind == "c":
        words = difference(got.real, want.real, missing)
        return words or difference(got.imag, want.imag, missing)
    else:
        with np.errstate(all="ignore"):
            want = want.astype(got.dtype) if got.dtype.kind == "f" else want
            same = (got == want) & (np.signbit(got) == np.signbit(want))
            same |= np.isnan(got) & np.isnan(want)
            bad = there & ~same
            words = ""
            if bad.any() and got.dtype.kind == "f":
                off = np.abs(got[bad].astype("f8") - want[bad].astype("f8"))
                step = np.spacing(np.abs(want[bad])).astype("f8")
                if np.all(off <= 1.01 * step):
                    words = "rounding: "
    if not bad.any():
        return ""
    at = tuple(int(i) for i in np.argwhere(bad)[0])
    count = int(bad.sum())
    return (
        f"{words}{count} of {bad.size} values, first at {at}: "
        f"{got[at]!r} and not {want[at]!r}"
    )
