"""How long torchfits, astropy and fitsio take to write what is in a file, and for a condition.

Each library writes a new file, with the data in the form in which it takes them.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from .times import Part

#: Fewer rows and pixels say more about opening files than about writing.
ROWS, PIXELS = 2_000, 100_000
#: More values take too long.
MANY = 30_000_000
Jobs = dict[tuple[str, str], Callable[[], Any]]


def write_jobs(path: Path, parts: list[Part], folder: Path) -> Jobs:
    """The largest image and the largest table of a file, ready to be written."""
    out = str(folder / "out.fits")
    found: Jobs = {}
    images = [i for i, p in enumerate(parts) if p.kind == "image" and len(p.shape) > 1]
    if images:
        index = max(images, key=lambda i: int(np.prod(parts[i].shape)))
        if PIXELS <= np.prod(parts[index].shape) <= MANY:
            found |= image_jobs(str(path), index, out)
    tables = [i for i, p in enumerate(parts) if p.kind == "table" and p.rows >= ROWS]
    if tables:
        index = max(tables, key=lambda i: parts[i].rows)
        found |= table_jobs(str(path), index, out)
    return found


def image_jobs(path: str, index: int, out: str) -> Jobs:
    import fitsio
    import torchfits
    from astropy.io import fits

    tensor = torchfits.read_tensor(path, index)
    array = tensor.numpy()

    def by_astropy(packed: str = "") -> None:
        how = {"compression_type": packed} if packed else {}
        kind = fits.CompImageHDU if packed else fits.PrimaryHDU
        kind(array, **how).writeto(out, overwrite=True)

    found: Jobs = {
        ("write image", "torchfits"): lambda: torchfits.write_tensor(
            out, tensor, overwrite=True
        ),
        ("write image", "astropy"): by_astropy,
        ("write image", "fitsio"): lambda: fitsio.write(out, array, clobber=True),
    }
    if array.dtype.itemsize > 4 or array.ndim > 3:
        return found  # CFITSIO does not compress these
    if array.dtype.kind == "f":
        ours: dict[str, Any] = {"compress": "GZIP_2", "quantize_level": 0}
        theirs: dict[str, Any] = {"compress": "GZIP_2", "qlevel": 0}
    else:
        ours = theirs = {"compress": "RICE_1"}
    found["write packed", "torchfits"] = lambda: torchfits.write_tensor(
        out, tensor, overwrite=True, **ours
    )
    found["write packed", "fitsio"] = lambda: fitsio.write(
        out, array, clobber=True, **theirs
    )
    if array.dtype.kind != "f":  # astropy would quantize these
        found["write packed", "astropy"] = lambda: by_astropy("RICE_1")
    return found


def table_jobs(path: str, index: int, out: str) -> Jobs:
    import fitsio
    import torchfits.table as table
    from astropy.io import fits

    found: Jobs = {}
    how: dict[str, Any] = {"hdu": index, "encoding": "latin-1"}
    arrow = table.read(path, **how)
    with fits.open(path, memmap=False) as file:
        rows = np.array(file[index].data)
        names = [
            column.name
            for column in file[index].columns
            if column.format.strip("1") in {*"EDIJK"}
            and re.fullmatch(r"[A-Za-z_]\w{2,}", column.name)
        ]
        values = np.array(file[index].data[names[len(names) // 2]]) if names else None
    if not rows.dtype.hasobject and arrow.nbytes < 8 * MANY:
        found["write table", "torchfits"] = lambda: table.write(
            out, arrow, overwrite=True
        )
        found["write table", "astropy"] = lambda: fits.BinTableHDU(rows).writeto(
            out, overwrite=True
        )
        found["write table", "fitsio"] = lambda: fitsio.write(out, rows, clobber=True)
    if values is not None and np.isfinite(values).any():
        name = names[len(names) // 2]
        limit = np.quantile(values[np.isfinite(values)], 0.99).item()
        condition = f"{name} > {limit!r}"

        def by_fitsio() -> None:
            with fitsio.FITS(path) as file:
                chosen = file[index].where(condition)
                if len(chosen):
                    file[index].read(rows=chosen)

        def by_mask() -> None:
            with fits.open(path) as file:
                data = file[index].data
                np.array(data[data[name] > limit])

        found["condition", "torchfits"] = lambda: table.read_torch(
            path, hdu=index, where=condition
        )
        found["condition", "astropy"] = by_mask
        found["condition", "fitsio"] = by_fitsio
    return found
