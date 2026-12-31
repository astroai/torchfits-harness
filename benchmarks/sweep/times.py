"""How long torchfits, astropy and fitsio take for the same parts of a file."""

from __future__ import annotations

import functools
import itertools
import json
import math
import statistics
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

READERS = ("torchfits", "astropy", "fitsio")
#: What is timed: everything, all headers, 64 x 64 pixels of each image, and one column
#: and 100 rows of each table.
TASKS = ("all", "headers", "cutout", "column", "rows")
#: Written by :mod:`.writes`.
MORE = ("condition", "write image", "write packed", "write table")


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

    packed = path.lower().endswith((".gz", ".bz2", ".z", ".ftz"))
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
                    # In a packed file, a section unpacks it again and again.
                    pixels = hdu.data if packed else hdu.section
                    np.array(pixels[..., y1:y2, x1:x2])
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


def read_jobs(
    path: Path, parts: list[Part]
) -> dict[tuple[str, str], Callable[[], None]]:
    """Something to time, by the task and the reader."""
    readers = {"torchfits": by_torchfits, "astropy": by_astropy, "fitsio": by_fitsio}
    return {
        (task, name): functools.partial(readers[name], str(path), parts, task)
        for name in READERS
        for task in tasks_for(parts)
    }


def time_it(work: Callable[[], Any], limit: float = 0.05) -> float:
    """The milliseconds that something takes: the shortest of a few runs."""
    import torchfits

    best, begin = math.inf, time.perf_counter()
    for count in itertools.count(1):
        # torchfits keeps files open, with what it has unpacked and knows of them. The
        # others open the file again each time, so it has to do so as well.
        torchfits.clear_file_cache()
        start = time.perf_counter()
        work()
        best = min(best, time.perf_counter() - start)
        spent = time.perf_counter() - begin
        if spent > 1 or (spent > limit and count > 1):
            break
    return round(1e3 * best, 4)


def summary(found: list[dict[str, Any]]) -> list[str]:
    """For each task: torchfits beside the faster of astropy and fitsio, file by file."""
    ratios: dict[str, list[tuple[float, str]]] = defaultdict(list)
    for line in found:
        if line["kind"] != "time":
            continue
        for task, times in json.loads(line["detail"]).items():
            numbers = {
                name: value
                for name, value in times.items()
                if isinstance(value, float | int)
            }
            ours = numbers.pop("torchfits", None)
            if ours is not None and numbers:
                ratios[task].append((ours / min(numbers.values()), line["file"]))
    lines = []
    for task in (*TASKS, *MORE):
        if not (of := ratios.get(task)):
            continue
        only = sorted(ratio for ratio, _ in of)
        worst, where = max(of)
        lines.append(
            f"{task:12s} {len(of):5d} files, median ratio {statistics.median(only):.2f},"
            f" slower in {sum(r > 1 for r in only)}, at most {worst:.1f} ({where})"
        )
    return lines
