"""Whether torchfits reads what is in a file."""

from __future__ import annotations

import contextlib
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .truth import OFFSETS, PIXELS, TYPES, Column, Sweep, columns_of, difference, number


def check_image(sweep: Sweep, path: Path, index: int, hdu: Any, raw: Any) -> None:
    import torchfits

    header = hdu.header
    shape = tuple(header[f"NAXIS{i}"] for i in range(header["NAXIS"], 0, -1))
    scale, zero = number(header.get("BSCALE"), 1), number(header.get("BZERO"), 0)
    blank = header.get("BLANK")
    with sweep.trying("image refused", index, f"shape {shape}: "):
        got = torchfits.read_tensor(str(path), index).numpy()
        want = raw
        if (scale, zero) != (1, 0):
            code = {8: "B", 16: "I", 32: "J", 64: "K"}.get(header["BITPIX"], "")
            if scale == 1 and (code, zero) in OFFSETS:
                want = (
                    raw.astype(object) + zero
                    if code == "K"
                    else raw.astype("i8") + zero
                )
                want = want.astype(OFFSETS[code, zero])
            else:
                want = raw.astype("f8") * scale + zero
        if type(blank) is int and raw.dtype.kind in "iu" and got.dtype.kind == "f":
            want = np.where(raw == blank, np.nan, want)
        if words := difference(got, want):
            sweep.say("image", index, f"{raw.dtype} to {got.dtype}: {words}")
        if len(shape) >= 2 and min(shape) > 0:
            y, x = shape[-2:]
            box = (x // 3, y // 3, x // 3 + max(1, x // 4), y // 3 + max(1, y // 4))
            part = torchfits.read_subset(str(path), index, *box).numpy()
            here = got[..., box[1] : box[3], box[0] : box[2]]
            if words := difference(part, here):
                sweep.say("part of an image", index, f"{box}: {words}")


def as_list(value: Any) -> Any:
    return value.tolist() if hasattr(value, "tolist") else value


def check_table(sweep: Sweep, path: Path, index: int, header: Any, data: bytes) -> None:
    import torch

    import torchfits.table as table

    columns = columns_of(header)
    count, width = header["NAXIS2"], header["NAXIS1"]
    needed = sum(column.width for column in columns)
    if needed != width:
        sweep.say(
            "odd file", index, f"NAXIS1 is {width}, and the columns need {needed}"
        )
    if needed > width or len(data) < count * width:
        return
    names = [column.name for column in columns]
    rows = np.frombuffer(data, "u1", count * width).reshape(count, width)
    is_complex = {
        c.name
        for c in columns
        if "C" in c.code + c.element or "M" in c.code + c.element
    }
    has_bits = {c.name for c in columns if c.element == "X"}
    for column in columns:
        if len(set(names)) == len(names) and all(names):
            wanted = [column.name]
        else:
            if column is not columns[0]:
                break
            sweep.say("odd file", index, "columns without names, or with the same ones")
            wanted = None
        cells = rows[:, column.offset : column.offset + column.width]
        about = f"{column.name} ({column.form}): "
        arrow = tensors = None
        if not has_bits and not (
            is_complex and (wanted is None or column.name in is_complex)
        ):
            with sweep.trying("column refused by read", index, about):
                try:
                    arrow = table.read(str(path), hdu=index, columns=wanted)
                except UnicodeDecodeError as error:
                    if bytes(cells).isascii():
                        raise
                    sweep.say("text that is not ASCII", index, f"{about}{error}")
                    arrow = table.read(
                        str(path), hdu=index, columns=wanted, encoding="latin-1"
                    )
        if not has_bits:
            with sweep.trying("column refused by read_torch", index, about):
                tensors = table.read_torch(str(path), hdu=index, columns=wanted)
        if wanted is None:
            for one, got in (("read", arrow), ("read_torch", tensors)):
                if got is not None:
                    found = list(getattr(got, "column_names", got))
                    sweep.say("names", index, f"{one}: {found[:12]} of {names[:12]}")
            break
        with sweep.trying("check failed", index, about):
            if arrow is not None:
                check_arrow(
                    sweep, index, column, arrow[column.name], cells, data, header
                )
            if tensors is not None and column.code in TYPES:
                got = tensors[column.name]
                assert isinstance(got, torch.Tensor)
                want = cells.reshape(-1).view(TYPES[column.code])
                want, missing = column.values(want.reshape(count, column.repeat))
                have = got.numpy()
                if have.dtype.kind == "f" and missing is not None:
                    want = np.where(missing, np.nan, want)
                if words := difference(have, want):
                    sweep.say("column of read_torch", index, about + words)


def check_arrow(
    sweep: Sweep,
    index: int,
    column: Column,
    got: Any,
    cells: np.ndarray,
    data: bytes,
    header: Any,
) -> None:
    import pyarrow as pa

    about = f"{column.name} ({column.form}): "
    count = len(cells)
    got = got.combine_chunks() if got.num_chunks != 1 else got.chunk(0)
    if len(got) != count:
        sweep.say("column of read", index, f"{about}{len(got)} rows and not {count}")
        return
    if column.repeat == 0:
        return
    if column.element:
        check_heap(sweep, index, column, got, cells, data, header)
        return
    if column.code == "A":
        have = got.to_pylist()
        for row in range(count):
            # torchfits joins an array of texts, each filled up to its width.
            width = column.shape[-1] if column.shape else 0
            texts = column.texts(bytes(cells[row]))
            text = "".join(text.ljust(width) for text in texts).rstrip(" ")
            if (have[row] or "").rstrip(" ") != text:
                sweep.say(
                    "column of read",
                    index,
                    f"{about}row {row}: {have[row]!r}, not {text!r}",
                )
                return
        return
    is_list = pa.types.is_fixed_size_list(got.type)
    flat = got.flatten() if is_list and not got.null_count else got
    if column.code == "X":
        bits = np.unpackbits(cells, axis=1)[:, : column.repeat]
        have = np.array(flat.to_pylist(), dtype=object)
        if words := difference(have.astype(bool), bits.reshape(-1).astype(bool)):
            sweep.say("column of read", index, about + words)
        return
    if column.code == "L":
        have = np.array([{True: 84, False: 70, None: 0}[v] for v in flat.to_pylist()])
        want = cells.reshape(-1)
        known = np.isin(want, (84, 70))
        if words := difference(have, want, ~known):
            sweep.say("column of read", index, about + words)
        if odd := set(want[~known].tolist()) - {0}:
            meant = sorted(set(have[~known & (want != 0)].tolist()))
            sweep.say(
                "odd file", index, f"{about}truth values {odd} are read as {meant}"
            )
        return
    want, missing = column.values(cells.reshape(-1).view(TYPES[column.code]))
    nulls = np.asarray(flat.is_null().to_numpy(zero_copy_only=False))
    if missing is None:
        missing = np.zeros(want.shape, bool)
    values = flat.to_numpy(zero_copy_only=False)
    if values.dtype.kind == "f":
        nulls = nulls | np.isnan(values)
        missing = missing | (np.isnan(want) if want.dtype.kind == "f" else False)
    if pa.types.is_integer(flat.type) and flat.null_count:
        values = flat.fill_null(0).to_numpy(zero_copy_only=False)
    if column.repeat == 1 and not np.array_equal(nulls, missing):
        at = int(np.flatnonzero(nulls != missing)[0])
        sweep.say(
            "column of read", index, f"{about}row {at}: null is {bool(nulls[at])}"
        )
    if words := difference(values, want, missing | nulls):
        sweep.say("column of read", index, about + words)


def check_heap(
    sweep: Sweep,
    index: int,
    column: Column,
    got: Any,
    cells: np.ndarray,
    data: bytes,
    header: Any,
) -> None:
    about = f"{column.name} ({column.form}): "
    places = cells.reshape(-1).view(">i4" if column.code == "P" else ">i8")
    places = places.reshape(len(cells), 2).tolist()
    heap = header.get("THEAP", header["NAXIS1"] * header["NAXIS2"])
    if column.element not in {*TYPES, "A", "L"}:
        return
    size = np.dtype(TYPES.get(column.element, "u1")).itemsize
    for row, (length, start) in enumerate(places):
        raw = data[heap + start : heap + start + length * size]
        have = got[row].as_py()
        if column.element == "A":
            text = raw.split(b"\0")[0].rstrip(b" ").decode("latin-1")
            is_same = (have or "").rstrip(" ") == text
            words = "" if is_same else f"{have!r}, not {text!r}"
        elif column.element == "L":
            pairs = [(v, b) for v, b in zip(have, raw) if b in (84, 70)]
            is_same = all((v is True) == (b == 84) for v, b in pairs)
            words = "" if is_same and len(have) == len(raw) else "truth"
            if not words and len(pairs) < len(raw):
                sweep.say("odd file", index, f"{about}truth values are not T or F")
                return
        else:
            want, missing = column.values(
                np.frombuffer(raw, TYPES[column.element]), column.element
            )
            if missing is not None and missing.any():
                have = [0 if v is None else v for v in have]
            words = difference(np.asarray(have, dtype=want.dtype), want, missing)
        if words:
            sweep.say("column of read", index, f"{about}row {row}: {words}")
            return


def check_text_table(sweep: Sweep, path: Path, index: int, hdu: Any) -> None:
    """An ASCII table, by its bytes: a field is blank, a text or a number."""
    import torchfits.table as table

    header = hdu.header
    got = None
    with sweep.trying("table refused by read", index, "ASCII table: "):
        got = table.read(str(path), hdu=index, encoding="latin-1")
    with sweep.trying("table refused by read_torch", index, "ASCII table: "):
        table.read_torch(str(path), hdu=index)
    if got is None:
        return
    raw = bytes(
        hdu._get_raw_data(header["NAXIS2"] * header["NAXIS1"], "u1", hdu._data_offset)
    )
    width = header["NAXIS1"]
    for i in range(1, header["TFIELDS"] + 1):
        form = str(header[f"TFORM{i}"]).strip().upper()
        parts = re.match(r"([AIFED])(\d+)(?:\.(\d+))?", form)
        name = str(header.get(f"TTYPE{i}", "")).strip()
        if parts is None or got.column_names.count(name) != 1:
            sweep.say("odd file", index, f"column {i} {name!r} {form!r}")
            continue
        start = header[f"TBCOL{i}"] - 1
        scale, zero = (
            number(header.get(f"TSCAL{i}"), 1),
            number(header.get(f"TZERO{i}"), 0),
        )
        null = header.get(f"TNULL{i}")
        have = got[name].to_pylist()
        for row, value in enumerate(have):
            at = row * width + start
            field = raw[at : at + int(parts[2])].decode("latin-1")
            want: Any = field.split("\0")[0].rstrip()
            if parts[1] != "A":
                text = field.strip().replace(" ", "")
                if null is not None and field.strip() == str(null).strip():
                    want = None
                elif not text:
                    want = 0
                else:
                    text = text.replace("D", "E").replace("d", "e")
                    try:
                        want = int(text) if parts[1] == "I" else float(text)
                    except ValueError:
                        sweep.say("odd file", index, f"{name}: {field!r} is no number")
                        break
                    if parts[3] and parts[1] != "I" and "." not in text:
                        want /= 10 ** int(parts[3])
                if want is not None and (scale, zero) != (1, 0):
                    want = want * scale + zero
            is_same = value == want
            if isinstance(value, float) and isinstance(want, (int, float)):
                is_same = math.isclose(value, want, rel_tol=2e-7) or value == want
            elif isinstance(value, float) and want is None:
                is_same = math.isnan(value)
            elif isinstance(value, str):
                is_same = value.rstrip() == want
            if not is_same:
                sweep.say(
                    "column of an ASCII table",
                    index,
                    f"{name} ({form}) row {row}: {value!r}, not {want!r}",
                )
                break


def check_header(
    sweep: Sweep, path: Path, plain: Path, index: int, header: Any
) -> None:
    """All keywords with a value. Where astropy says something else, CFITSIO decides."""
    import fitsio
    import torchfits

    from astropy.io.fits.card import Undefined
    from astropy.io.fits.verify import VerifyError

    with sweep.trying("header refused", index):
        got = torchfits.read_header(str(path), index)
        # astropy adds EXTEND to what it has read.
        skip = {"COMMENT", "HISTORY", "", "CONTINUE", "END", "EXTEND"}
        want = []
        for card in header.cards:
            try:
                # astropy makes a keyword DP1.EXTVER of DP1 = 'EXTVER: 2'.
                want.append((card.rawkeyword, card.rawvalue))
            except (VerifyError, ValueError):
                sweep.say("odd file", index, f"card {card._image!r}")
                want.append((card.keyword, ...))
        want = [(k.upper(), v) for k, v in want if k not in skip]
        have = [(str(k).upper(), v) for k, v in got.items() if k not in skip]
        if len(set(k for k, _ in want)) == len(want):
            missing = [k for k, _ in want if k not in dict(have)]
            extra = [k for k, _ in have if k not in dict(want)]
            if missing or extra:
                sweep.say(
                    "header", index, f"lacks {missing[:8]}, and also has {extra[:8]}"
                )
        known = dict(have)
        counts = Counter(k for k, _ in want)
        wrong = []
        judge: Any = None
        for keyword, value in want:
            if keyword not in known or value is ... or counts[keyword] > 1:
                continue
            other = known[keyword]
            if isinstance(value, Undefined):
                value = None
            if isinstance(value, str) and isinstance(other, str):
                is_same = value.rstrip() == other.rstrip()
            elif isinstance(value, float) and isinstance(other, (int, float)):
                is_same = value == other
            else:
                is_same = value == other and type(value) is type(other)
            if not is_same and not (value is None and other in (None, "")):
                with contextlib.suppress(Exception):
                    judge = judge or fitsio.read_header(str(plain), ext=index)
                third = judge.get(keyword, ...) if judge is not None else ...
                if type(third) is type(other) and third == other:
                    sweep.say(
                        "header, as CFITSIO",
                        index,
                        f"{keyword}: {other!r}, not {value!r}",
                    )
                    continue
                wrong.append(f"{keyword}: {other!r}, not {value!r} ({third!r})")
        if wrong:
            sweep.say("header", index, f"{len(wrong)} values: " + "; ".join(wrong[:5]))


def look_at_hdu(sweep: Sweep, path: Path, plain: Path, index: int, hdu: Any) -> str:
    import fitsio
    from astropy.io import fits

    header = hdu.header
    size = hdu.size
    if header.get("ZIMAGE") is True or header.get("ZTABLE") is True:
        kind = "image" if header.get("ZIMAGE") is True else "table"
        if kind == "image":
            check_packed_image(sweep, path, plain, index, header)
        return kind
    check_header(sweep, path, plain, index, header)
    if isinstance(hdu, fits.GroupsHDU):
        return "nothing"
    if isinstance(hdu, fits.TableHDU):
        if size:
            check_text_table(sweep, path, index, hdu)
        return "table"
    if isinstance(hdu, fits.BinTableHDU):
        data = b""
        if size:
            with contextlib.suppress(ValueError, TypeError, OSError):
                data = bytes(hdu._get_raw_data(size, "u1", hdu._data_offset))
        if len(data) == size:
            check_table(sweep, path, index, header, data)
        else:
            sweep.say("odd file", index, "it ends inside this table")
            return "nothing"
        return "table"
    if not size or not isinstance(hdu, (fits.PrimaryHDU, fits.ImageHDU)):
        if size:
            sweep.say("odd file", index, f"{type(hdu).__name__}")
        return "nothing"
    try:
        shape = tuple(header[f"NAXIS{i}"] for i in range(header["NAXIS"], 0, -1))
        raw = hdu._get_raw_data(shape, PIXELS[header["BITPIX"]], hdu._data_offset)
    except Exception as error:  # noqa: BLE001
        sweep.say("odd file", index, f"{type(error).__name__}: {error}")
        with sweep.trying("image refused", index), fitsio.FITS(str(plain)) as file:
            check_image(sweep, path, index, hdu, file[index].read())
        return "nothing"
    check_image(sweep, path, index, hdu, raw)
    return "image"


def check_packed_image(
    sweep: Sweep, path: Path, plain: Path, index: int, header: Any
) -> None:
    import fitsio
    import torchfits

    with sweep.trying("image refused", index, "compressed: "):
        got = torchfits.read_tensor(str(path), index).numpy()
        with fitsio.FITS(str(plain)) as file:
            want = file[index].read()
        # fitsio scales blank pixels like all others, where they have to be NaN.
        blank = header.get("ZBLANK", header.get("BLANK"))
        if blank is not None and header["ZBITPIX"] > 0 and want.dtype.kind == "f":
            blank = blank * header.get("BSCALE", 1.0) + header.get("BZERO", 0.0)
            want[want == blank] = np.nan
        if words := difference(got, want):
            sweep.say("image", index, f"compressed, to {got.dtype}: {words}")
