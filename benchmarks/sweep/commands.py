"""Whether the commands of torchfits work on a file, and say what is in it."""

from __future__ import annotations

import contextlib
import io
import json
import math
import sys
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

from .edits import LARGE
from .truth import Sweep, difference

#: Commands that only have to end well, and to give proper JSON where they are asked to.
PLAIN = (
    ("info", "--json"),
    ("header",),
    ("header", "--json"),
    ("table", "--json"),
    ("probe",),
)
FORMATS = ("parquet", "arrow", "votable", "csv", "fits")


def run(*words: Any) -> tuple[int, str, str]:
    """The exit code of a command, and what it wrote."""
    from torchfits.cli.main import main

    out, err = io.StringIO(), io.StringIO()
    argv = ["torchfits", *map(str, words)]
    with (
        mock.patch.object(sys, "argv", argv),
        contextlib.redirect_stdout(out),
        contextlib.redirect_stderr(err),
    ):
        try:
            code = main()
        except SystemExit as end:
            code = end.code
    return int(code or 0), out.getvalue(), err.getvalue()


def look_at_commands(sweep: Sweep, path: Path, plain: Path, folder: Path) -> None:
    if plain.stat().st_size > LARGE:
        return
    for words in PLAIN:
        code, out, err = run(*words, path)
        if code:
            sweep.say(words[0] + " refused", None, f"exit {code}: {err}")
        elif "--json" in words:
            with sweep.trying(words[0] + " refused", None, "JSON: "):
                json.loads(out)
    code, out, err = run("diff", path, path)
    if code:
        sweep.say("diff with itself", None, f"exit {code}: {out[:300]}{err}")
    copy = folder / f"same{path.suffix}"
    code, _, err = run("copy", path, copy)
    if code or copy.read_bytes() != path.read_bytes():
        sweep.say("copy command", None, f"exit {code}: {err}")
    copy.unlink(missing_ok=True)
    with sweep.trying("stats refused"):
        check_stats(sweep, path)
    with sweep.trying("convert refused"):
        check_convert(sweep, path, folder)
    with sweep.trying("compress refused"):
        check_compress(sweep, path, folder)


def check_stats(sweep: Sweep, path: Path) -> None:
    import torchfits

    code, out, err = run("stats", "--json", path)
    if code:
        sweep.say("stats refused", None, f"exit {code}: {err}")
        return
    for line in json.loads(out):
        if line.get("mean") is None:
            continue
        pixels = torchfits.read_tensor(str(path), line["hdu"]).numpy().astype("f8")
        pixels = pixels[np.isfinite(pixels)]
        with np.errstate(all="ignore"):
            want = {
                "min": pixels.min(),
                "max": pixels.max(),
                "mean": pixels.mean(),
                "std": pixels.std(),
                "median": np.median(pixels),
            }
        for name, value in want.items():
            # The squares of large numbers can be too large for NumPy alone.
            near = 1e-9 * max(abs(want["min"]), abs(want["max"]))
            if np.isfinite(value) and not math.isclose(
                line[name], value, rel_tol=1e-6, abs_tol=near
            ):
                words = f"{name}: {line[name]!r}, not {float(value)!r}"
                sweep.say("stats", line["hdu"], words)


def check_convert(sweep: Sweep, path: Path, folder: Path) -> None:
    """The first table in other formats: as many rows as it has."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torchfits
    import torchfits.table as table

    with torchfits.open(str(path)) as file:
        tables = [i for i, hdu in enumerate(file) if type(hdu).__name__ == "TableHDU"]
        if not tables:
            return
        index, count = tables[0], int(file[tables[0]].header["NAXIS2"])
    for name in FORMATS:
        out = folder / f"table.{name}"
        code, _, err = run("convert", "--to", name, "-e", index, path, "-o", out)
        if code:
            sweep.say("convert refused", index, f"to {name}: {err}")
            continue
        rows = count
        if name == "parquet":
            rows = pq.read_metadata(out).num_rows
        elif name == "arrow":
            with pa.memory_map(str(out)) as source:
                rows = pa.ipc.open_file(source).read_all().num_rows
        elif name == "fits":
            rows = table.read(str(out), encoding="latin-1").num_rows
        if rows != count:
            sweep.say("convert", index, f"to {name}: {rows} rows, not {count}")
        out.unlink()


def check_compress(sweep: Sweep, path: Path, folder: Path) -> None:
    """Compressed and back, all integers must be what they were."""
    import torchfits

    with torchfits.open(str(path)) as file:
        kinds = [type(hdu).__name__ for hdu in file]
        images = [
            i
            for i, kind in enumerate(kinds)
            if kind == "TensorHDU" and file[i].header.get("NAXIS", 0)
        ]
    if not images:
        return
    packed, back = folder / "packed.fits.fz", folder / "back.fits"
    code, _, err = run("compress", path, packed)
    if code:
        if "64-bit integer" not in err:  # which CFITSIO cannot compress either
            sweep.say("compress refused", None, f"exit {code}: {err}")
        return
    code, _, err = run("decompress", packed, back)
    if code:
        sweep.say("decompress refused", None, f"exit {code}: {err}")
        return
    for index in images[:3]:
        old = torchfits.read_tensor(str(path), index)
        new = torchfits.read_tensor(str(back), index)
        words = f"shape {tuple(new.shape)}, not {tuple(old.shape)}"
        if old.shape == new.shape:
            exact = not old.is_floating_point()
            words = difference(new.numpy(), old.numpy()) if exact else ""
        if words:
            sweep.say("compress", index, words)
    packed.unlink()
    back.unlink()
