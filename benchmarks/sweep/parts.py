"""Whether torchfits reads parts of a file as it reads all of it."""

from __future__ import annotations

import contextlib
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .truth import PIXELS, Column, Sweep, columns_of, difference, number

#: More values than this are not read again and again.
MANY = 30_000_000


def look_at_parts(sweep: Sweep, path: Path, hdus: Any) -> None:
    """Second look at a file that the first one has read."""
    from astropy.io import fits

    names = Counter(str(hdu.header.get("EXTNAME", "")).strip().upper() for hdu in hdus)
    for index, hdu in enumerate(hdus):
        header = hdu.header
        with sweep.trying("check failed", index):
            check_comments(sweep, path, index, header)
        with sweep.trying("check failed", index):
            check_sums(sweep, path, index, hdu)
        name = str(header.get("EXTNAME", "")).strip()
        only = (
            name if name and names[name.upper()] == 1 and name.isprintable() else None
        )
        if isinstance(hdu, fits.GroupsHDU):
            with sweep.trying("random groups refused", index):
                check_groups(sweep, path, hdu)
        elif header.get("ZIMAGE") is True or isinstance(
            hdu, (fits.PrimaryHDU, fits.ImageHDU)
        ):
            if hdu.size and hdu.size < 8 * MANY:
                with sweep.trying("part of an image refused", index):
                    check_boxes(sweep, path, index, only)
        elif (
            isinstance(hdu, fits.BinTableHDU)
            and hdu.size
            and header.get("ZTABLE") is not True
        ):
            columns = columns_of(header)
            found = [column.name for column in columns]
            good = len(set(found)) == len(found) and all(found)
            if good and header["NAXIS1"] * header["NAXIS2"] < 8 * MANY:
                with sweep.trying("part of a table refused", index):
                    check_rows(sweep, path, index, columns, only)


# --------------------------------------------------------------------------
# Headers and checksums
# --------------------------------------------------------------------------


def check_comments(sweep: Sweep, path: Path, index: int, header: Any) -> None:
    import torchfits

    got = torchfits.read_header(str(path), index, decompress=False)
    # torchfits 1.x also takes the blanks off the front.
    strip = str.strip if torchfits.__version__.startswith("1.") else str.rstrip
    for key in ("COMMENT", "HISTORY"):
        have = [strip(str(card.value)) for card in got.cards if card.key == key]
        want = [strip(str(card.value)) for card in header.cards if card.keyword == key]
        if have != want:
            at = next(
                (i for i, (a, b) in enumerate(zip(have, want)) if a != b), len(want)
            )
            pair = f"{have[at : at + 1]}, not {want[at : at + 1]}"
            sweep.say(
                "header", index, f"{len(have)} of {len(want)} {key} cards; {at}: {pair}"
            )
    counts = Counter(card.rawkeyword for card in header.cards)
    for card in header.cards:
        key = card.rawkeyword
        if key in ("COMMENT", "HISTORY", "", "EXTEND") or counts[key] > 1:
            continue
        with contextlib.suppress(Exception):
            want = card.comment.strip().replace("\0", " ")
            if "CONTINUE" in str(card._image)[8:]:
                continue
            have = [text.strip() for text in got.comments(key)]
            if have != [want]:
                sweep.say("comment of a card", index, f"{key}: {have}, not {want!r}")
                return


def ones_sum(data: bytes) -> int:
    """The checksum of FITS: big-endian words of 32 bits, with the carry at the other end."""
    data += b"\0" * (-len(data) % 4)
    total = int(np.frombuffer(data, ">u4").sum(dtype="u8"))
    while total >> 32:
        total = (total & 0xFFFFFFFF) + (total >> 32)
    return total


def check_sums(sweep: Sweep, path: Path, index: int, hdu: Any) -> None:
    """By the bytes of the HDU: is its DATASUM right, and does all of it sum up to -0?"""
    import torchfits

    header = hdu.header
    if "DATASUM" not in header and "CHECKSUM" not in header:
        return
    info = hdu.fileinfo()
    with open(info["file"].name, "rb") as file:
        file.seek(info["hdrLoc"])
        head = file.read(info["datLoc"] - info["hdrLoc"])
        data = file.read(info["datSpan"])
    want = {}
    if "DATASUM" in header:
        with contextlib.suppress(ValueError):
            want["datastatus"] = 1 if int(header["DATASUM"]) == ones_sum(data) else -1
    if "CHECKSUM" in header:
        want["hdustatus"] = 1 if ones_sum(head + data) in (0, 0xFFFFFFFF) else -1
    got = torchfits.verify_checksums(str(path), index)
    for key, value in want.items():
        if got[key] != value:
            sweep.say("checksum", index, f"{key} is {got[key]}, not {value}")


# --------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------


def check_groups(sweep: Sweep, path: Path, hdu: Any) -> None:
    import torchfits

    header = hdu.header
    got = torchfits.read(str(path), hdu=0)
    shape = tuple(header[f"NAXIS{i}"] for i in range(header["NAXIS"], 1, -1))
    count, params = header["GCOUNT"], header["PCOUNT"]
    cells = int(np.prod(shape, dtype=int))
    raw = hdu._get_raw_data(
        (count, params + cells), PIXELS[header["BITPIX"]], hdu._data_offset
    )
    for i in range(params):
        scale = number(header.get(f"PSCAL{i + 1}"), 1)
        zero = number(header.get(f"PZERO{i + 1}"), 0)
        have = got.par_array[:, i].numpy()
        if words := difference(have, raw[:, i].astype("f8") * scale + zero):
            sweep.say("random groups", 0, f"parameter {i}: {words}")
    scale, zero = number(header.get("BSCALE"), 1), number(header.get("BZERO"), 0)
    stored = raw[:, params:].reshape((count, *shape))
    want = stored
    if (scale, zero) != (1, 0):
        want = want.astype("f8") * scale + zero
    blank = header.get("BLANK")
    if (
        type(blank) is int
        and stored.dtype.kind in "iu"
        and got.data.is_floating_point()
    ):
        want = np.where(stored == blank, np.nan, want)
    if words := difference(got.data.numpy(), want):
        sweep.say("random groups", 0, f"data: {words}")


def check_boxes(sweep: Sweep, path: Path, index: int, name: str | None) -> None:
    import torchfits

    whole = torchfits.read_tensor(str(path), index).numpy()
    if name is not None and difference(
        torchfits.read_tensor(str(path), name).numpy(), whole
    ):
        sweep.say("HDU by its name", index, name)
    if whole.ndim < 2 or not whole.size:
        return
    chance = np.random.default_rng(index)
    height, width = whole.shape[-2:]
    for _ in range(4):
        x1, y1 = int(chance.integers(width)), int(chance.integers(height))
        x2 = int(chance.integers(x1, width)) + 1
        y2 = int(chance.integers(y1, height)) + 1
        got = torchfits.read_subset(str(path), index, x1, y1, x2, y2).numpy()
        if words := difference(got, whole[..., y1:y2, x1:x2]):
            sweep.say("part of an image", index, f"{(x1, y1, x2, y2)}: {words}")
    if hasattr(torchfits, "read_cutouts"):  # not in 1.x
        check_cutouts(sweep, path, index, whole, chance)
    with torchfits.open(str(path)) as file:
        data = file[index].data
        y, x = height // 2, width // 2
        if words := difference(np.asarray(data[y:, :x]), whole[..., y:, :x]):
            sweep.say("part of an image", index, f"DataView: {words}")
    if whole.ndim == 3:
        z = whole.shape[0] // 2
        section = f"{path}[{index}][{x + 1}:{width},1:{y + 1},{z + 1}:{whole.shape[0]}]"
        got = torchfits.read_tensor(section, 0).numpy()
        if words := difference(got, whole[z:, : y + 1, x:]):
            sweep.say("part of an image", index, f"{section}: {words}")


def check_cutouts(
    sweep: Sweep, path: Path, index: int, whole: np.ndarray, chance: Any
) -> None:
    import torchfits

    height, width = whole.shape[-2:]
    size = (max(1, height // 7), max(1, width // 5))
    corners = np.stack(
        [
            chance.integers(0, width - size[1] + 1, 9),
            chance.integers(0, height - size[0] + 1, 9),
        ],
        axis=1,
    )
    got = torchfits.read_cutouts(str(path), index, corners.tolist(), size).numpy()
    want = np.stack([whole[..., y : y + size[0], x : x + size[1]] for x, y in corners])
    if words := difference(got, want):
        sweep.say("cutouts", index, words)
    if whole.dtype.kind == "f":
        out = np.array(
            [[-size[1] // 2, 0], [width - size[1] // 2, height - size[0] // 2]]
        )
        got = torchfits.read_cutouts(
            str(path), index, out.tolist(), size, fill=float("nan")
        ).numpy()
        pad = [(0, 0)] * (whole.ndim - 2) + [(size[0], size[0]), (size[1], size[1])]
        wide = np.pad(whole, pad, constant_values=np.nan)
        want = np.stack(
            [
                wide[..., y + size[0] : y + 2 * size[0], x + size[1] : x + 2 * size[1]]
                for x, y in out
            ]
        )
        if words := difference(got, want):
            sweep.say("cutouts", index, f"with fill: {words}")


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------


def flat(values: Any) -> list[np.ndarray]:
    """An Arrow array as plain ones, so that NaN equals NaN and offsets do not count."""
    import pyarrow as pa
    import pyarrow.compute as pc

    if isinstance(values, pa.ChunkedArray):
        values = values.combine_chunks()
        if isinstance(values, pa.ChunkedArray):
            values = values.chunk(0) if values.num_chunks else pa.array([], values.type)
    kind = values.type
    found = [np.asarray(values.is_null().to_numpy(zero_copy_only=False))]
    if pa.types.is_dictionary(kind):
        return flat(values.dictionary_decode())
    if pa.types.is_struct(kind):
        for part in values.flatten():
            found += flat(part)
    elif (
        pa.types.is_list(kind)
        or pa.types.is_large_list(kind)
        or pa.types.is_fixed_size_list(kind)
    ):
        lengths = pc.list_value_length(values).fill_null(0)
        found.append(lengths.to_numpy(zero_copy_only=False))
        found += flat(values.flatten())
    elif pa.types.is_null(kind):
        pass
    elif (
        pa.types.is_boolean(kind)
        or pa.types.is_floating(kind)
        or pa.types.is_integer(kind)
    ):
        found.append(
            values.fill_null(
                pa.scalar(False if pa.types.is_boolean(kind) else 0, kind)
            ).to_numpy(zero_copy_only=False)
        )
    else:
        found.append(
            np.array([str(value) for value in values.to_pylist()], dtype=object)
        )
    return found


def unlike(got: Any, want: Any, widened: bool = False) -> str:
    """The first column in which two Arrow tables are different.

    With ``widened``, integers with nulls may have become floats with NaN.
    """
    import pyarrow as pa

    if got.column_names != want.column_names:
        return f"columns {got.column_names[:9]}, not {want.column_names[:9]}"
    if len(got) != len(want):
        return f"{len(got)} rows, not {len(want)}"
    for name in want.column_names:
        have, there = got[name].type, want[name].type
        pairs = zip(flat(got[name]), flat(want[name]))
        if widened and pa.types.is_floating(have) and want[name].null_count:
            nulls, values = flat(want[name])
            values = np.where(nulls, np.nan, values.astype("f8"))
            pairs = zip(flat(got[name])[1:], [values])
        elif have != there:
            return f"{name}: {have}, not {there}"
        for a, b in pairs:
            if a.dtype == object:
                words = "" if a.tolist() == b.tolist() else "texts"
            else:
                words = difference(a, b)
            if words:
                return f"{name}: {words}"
    return ""


def check_rows(
    sweep: Sweep, path: Path, index: int, columns: list[Column], name: str | None
) -> None:
    import pyarrow as pa
    import torchfits.table as table

    # Arrow has no complex numbers, and torchfits says so.
    skip = {
        column.name
        for column in columns
        if column.element == "X" or (column.element or column.code) in "CM"
    }
    wanted = [column.name for column in columns if column.name not in skip]
    if not wanted:
        return
    how: dict[str, Any] = {"columns": wanted, "encoding": "latin-1"}
    whole = table.read(str(path), hdu=index, **how)
    count = len(whole)
    if name is not None and (
        words := unlike(table.read(str(path), hdu=name, **how), whole)
    ):
        sweep.say("HDU by its name", index, f"{name}: {words}")
    first, last = count // 3, 2 * count // 3 + 1
    got = table.read(str(path), hdu=index, row_slice=(first, last), **how)
    if words := unlike(got, whole.slice(first, last - first)):
        sweep.say("range of rows", index, f"{first} to {last}: {words}")
    if count:
        rows = np.random.default_rng(index).integers(0, count, 25).tolist()
        got = table.read(str(path), hdu=index, rows=rows, **how)
        if words := unlike(got, whole.take(pa.array(rows))):
            sweep.say("chosen rows", index, f"{rows}: {words}")
    batches = list(table.scan(str(path), hdu=index, batch_size=count // 3 + 1, **how))
    if batches and (words := unlike(pa.Table.from_batches(batches), whole)):
        sweep.say("batches", index, words)
    check_shapes(sweep, path, index, columns, whole)
    check_condition(sweep, path, index, columns, whole, how)
    check_tensors(sweep, path, index, columns, whole)


def check_shapes(
    sweep: Sweep, path: Path, index: int, columns: list[Column], whole: Any
) -> None:
    """Cells with more than one axis, shaped by their TDIM."""
    import torchfits.table as table

    for column in columns:
        if not column.shape or column.code in "PQX":
            continue
        how = {"hdu": index, "columns": [column.name]}
        got = table.read_torch(str(path), shape_cells=True, **how)[column.name].numpy()
        want = table.read_torch(str(path), **how)[column.name].numpy()
        shape = (len(want), *column.shape)
        if got.shape != shape or difference(got, want.reshape(shape)):
            sweep.say("shaped cells", index, f"{column.name}: {got.shape}, not {shape}")
        if column.code != "A":
            continue
        cells = table.read(str(path), shape_cells=True, encoding="latin-1", **how)
        for row, cell in enumerate(cells[column.name].to_pylist()):
            wanted = column.texts(want[row].tobytes())
            if np.ravel(np.array(cell, dtype=object)).tolist() != wanted:
                sweep.say("shaped cells", index, f"{column.name}, row {row}: {cell}")
                break


def check_condition(
    sweep: Sweep,
    path: Path,
    index: int,
    columns: list[Column],
    whole: Any,
    how: dict[str, Any],
) -> None:
    import pyarrow as pa
    import torchfits.table as table

    words = {
        "AND",
        "OR",
        "NOT",
        "IN",
        "IS",
        "NULL",
        "BETWEEN",
        "LIKE",
        "TRUE",
        "FALSE",
        "NAN",
    }
    tried = 0
    for column in columns:
        if column.code not in "BIJKED" or column.repeat != 1 or tried == 3:
            continue
        if (
            not re.fullmatch(r"[A-Za-z_]\w*", column.name)
            or column.name.upper() in words
        ):
            continue
        nulls, values = flat(whole[column.name])
        there = ~nulls & (values == values)
        if not there.any():
            continue
        tried += 1
        middle = np.sort(values[there])[there.sum() // 2].item()
        for sign, mask in (
            (">", values > middle),
            ("==", values == middle),
            ("<=", values <= middle),
        ):
            condition = f"{column.name} {sign} {middle!r}"
            with sweep.trying("condition refused", index, f"{condition}: "):
                got = table.read(str(path), hdu=index, where=condition, **how)
                if different := unlike(got, whole.filter(pa.array(there & mask))):
                    sweep.say("rows by a condition", index, f"{condition}: {different}")


def check_tensors(
    sweep: Sweep, path: Path, index: int, columns: list[Column], whole: Any
) -> None:
    """All columns at once as tensors, beside what the first look has read one by one."""
    import torch
    import torchfits.table as table

    every = table.read_torch(str(path), hdu=index)
    if list(every) != [column.name for column in columns]:
        sweep.say("names", index, f"read_torch has {list(every)[:12]}")
        return
    for column in columns:
        got = every[column.name]
        one = table.read_torch(str(path), hdu=index, columns=[column.name])[column.name]
        if isinstance(got, torch.Tensor):
            if got.dtype != one.dtype or difference(got.numpy(), one.numpy()):
                sweep.say("columns at once", index, f"{column.name} ({column.form})")
            continue
        if (
            not column.element
            or column.element in "XCM"
            or column.name not in whole.column_names
        ):
            continue
        have = [np.asarray(cell) for cell in got]
        if len(have) != len(whole):
            sweep.say(
                "variable-length cells", index, f"{column.name}: {len(have)} rows"
            )
            continue
        for row, cell in enumerate(whole[column.name].to_pylist()):
            if column.element in "AL" or cell is None or None in cell:
                break
            if words := difference(have[row], np.asarray(cell, dtype=have[row].dtype)):
                sweep.say(
                    "variable-length cells", index, f"{column.name}, row {row}: {words}"
                )
                break
