"""How long torchfits, astropy and fitsio take for the same parts of a file."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

READERS = ("torchfits", "astropy", "fitsio")
#: What is timed: everything, all headers, 64 x 64 pixels of each image, and one column
#: and 100 rows of each table.
TASKS = ("all", "headers", "cutout", "column", "rows")


class Part(NamedTuple):
    """What there is to read in an HDU."""

    kind: str  # image, table or nothing
    shape: tuple[int, ...] = ()
    column: str = ""
    rows: int = 0


def part_of(kind: str, header: Any) -> Part:
    if kind == "image":
        letter = "Z" if header.get("ZIMAGE") is True else ""
        axes = header[f"{letter}NAXIS"]
        shape = tuple(header[f"{letter}NAXIS{i}"] for i in range(axes, 0, -1))
        return Part(kind, shape)
    if kind == "table":
        name = str(header.get(f"TTYPE{(header['TFIELDS'] + 1) // 2}", "")).strip()
        rows = header.get("ZNAXIS2", header["NAXIS2"])
        return Part(kind, column=name, rows=rows)
    return Part(kind)


def box_of(part: Part) -> tuple[int, int, int, int] | None:
    """x1, y1, x2, y2 of a small box in the middle."""
    if part.kind != "image" or len(part.shape) < 2 or 0 in part.shape:
        return None
    height, width = part.shape[-2:]
    y, x = max(0, height // 2 - 32), max(0, width // 2 - 32)
    return x, y, min(width, x + 64), min(height, y + 64)


def rows_of(part: Part) -> tuple[int, int]:
    first = max(0, part.rows // 2 - 50)
    return first, min(part.rows, first + 100)


def by_torchfits(path: str, parts: list[Part], task: str) -> None:
    import torchfits
    import torchfits.table as table

    if task == "headers":
        for index in range(len(parts)):
            torchfits.read_header(path, index)
        return
    for index, part in enumerate(parts):
        if part.kind == "image":
            if task == "all":
                torchfits.read_tensor(path, index)
            elif task == "cutout" and (box := box_of(part)):
                torchfits.read_subset(path, index, *box)
        elif part.kind == "table":
            if task == "all":
                table.read_torch(path, hdu=index)
            elif task == "column" and part.column:
                table.read_torch(path, hdu=index, columns=[part.column])
            elif task == "rows" and part.rows:
                first, last = rows_of(part)
                table.read_torch(path, hdu=index, row_slice=(first, last))


def by_fitsio(path: str, parts: list[Part], task: str) -> None:
    import fitsio

    with fitsio.FITS(path) as file:
        for index, part in enumerate(parts):
            if task == "headers":
                file[index].read_header()
            elif part.kind == "image":
                if task == "all":
                    file[index].read()
                elif task == "cutout" and (box := box_of(part)):
                    x1, y1, x2, y2 = box
                    every = [slice(None)] * (len(part.shape) - 2)
                    file[index][(*every, slice(y1, y2), slice(x1, x2))]
            elif part.kind == "table":
                if task == "all":
                    file[index].read()
                elif task == "column" and part.column:
                    file[index].read(columns=[part.column])
                elif task == "rows" and part.rows:
                    file[index][slice(*rows_of(part))]


def by_astropy(path: str, parts: list[Part], task: str) -> None:
    import numpy as np
    from astropy.io import fits

    # As a person opens it: only what is used of a plain file is read.
    with fits.open(path, memmap=False if task == "all" else None) as file:
        for index, part in enumerate(parts):
            hdu = file[index]
            if task == "headers":
                hdu.header  # noqa: B018 - it reads here
            elif part.kind == "image":
                if task == "all":
                    hdu.data  # noqa: B018
                elif task == "cutout" and (box := box_of(part)):
                    x1, y1, x2, y2 = box
                    hdu.section[..., y1:y2, x1:x2]
            elif part.kind == "table":
                if task == "all":
                    hdu.data  # noqa: B018
                elif task == "column" and part.column:
                    np.array(hdu.data[part.column])
                elif task == "rows" and part.rows:
                    np.array(hdu.data[slice(*rows_of(part))])


def tasks_for(parts: list[Part]) -> list[str]:
    """The tasks that read something of this file."""
    there = {
        "all": any(part.kind != "nothing" for part in parts),
        "headers": True,
        "cutout": any(box_of(part) for part in parts),
        "column": any(part.column for part in parts),
        "rows": any(part.rows for part in parts),
    }
    return [task for task in TASKS if there[task]]


def time_it(
    path: Path, name: str, task: str, parts: list[Part], limit: float = 0.1
) -> float:
    """The milliseconds that a library takes: the shortest of a few runs."""
    import torchfits

    reader: Callable[[str, list[Part], str], None] = {
        "torchfits": by_torchfits,
        "fitsio": by_fitsio,
        "astropy": by_astropy,
    }[name]
    best, begin = math.inf, time.perf_counter()
    while True:
        # torchfits keeps files open, with what it has unpacked and knows of them. The
        # others open the file again each time, so it has to do so as well.
        torchfits.clear_file_cache()
        start = time.perf_counter()
        reader(str(path), parts, task)
        best = min(best, time.perf_counter() - start)
        if time.perf_counter() - begin > limit:
            return round(1e3 * best, 4)
