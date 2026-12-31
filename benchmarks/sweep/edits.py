"""Whether files that torchfits writes, copies and changes still have what they should."""

from __future__ import annotations

import re
import shutil
import subprocess
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from .parts import ones_sum, unlike
from .truth import Column, Sweep, columns_of, difference

#: Files with more bytes than this are not copied.
LARGE = 80_000_000
#: Cards that a copy may have in another way.
FREE = {"CHECKSUM", "DATASUM", "EXTEND", "SIMPLE", "PCOUNT", "GCOUNT", "END", ""}
#: What CFITSIO adds to the files that it writes.
ADDED = {
    "FITS (Flexible Image Transport System) format is defined in 'Astronomy",
    "and Astrophysics', volume 376, page 359; bibcode: 2001A&A...376..359H",
    "OGIP 1.0",
}
CLI = "import sys; from torchfits.cli.main import main; sys.exit(main())"


def opened(path: Path) -> Any:
    from astropy.io import fits

    return fits.open(
        path, memmap=False, do_not_scale_image_data=True, disable_image_compression=True
    )


def data_of(hdu: Any) -> bytes:
    """The bytes behind the header, with the heap and without the fill."""
    return (
        bytes(hdu._get_raw_data(hdu.size, "u1", hdu._data_offset)) if hdu.size else b""
    )


def cards_of(hdu: Any) -> list[tuple[str, Any]]:
    found = []
    for card in hdu.header.cards:
        try:
            key, value = card.keyword, card.value
        except Exception:  # noqa: BLE001 - a card that astropy cannot read
            key, value = card.keyword, None
        if isinstance(value, str):
            value = value.rstrip()
            if key.startswith("TFORM"):
                # CFITSIO also adds the length of the longest cell to PE, such as PE(80).
                value = re.sub(r"(?<=[PQ])(\w)\(\d*\)$", r"\1", value)
        elif type(value) is float and value.is_integer():
            value = int(value)
        if key == "BITPIX" and not hdu.size:
            continue
        if key not in FREE and str(value).strip() not in ADDED:
            found.append((key, value))
    return found


def same_but_blanks(old: Any, new: Any) -> bool:
    """Whether two tables differ only in how they fill their texts, with zeros or blanks."""
    from astropy.io import fits

    if (
        not isinstance(old, fits.BinTableHDU)
        or old.size != new.size
        or "Z" in old.header["TFORM1"]
    ):
        return False
    a, b = columns_of(old.header), columns_of(new.header)
    if [column.form for column in a] != [column.form for column in b]:
        return False
    start = old.header["NAXIS1"] * old.header["NAXIS2"]
    if data_of(old)[start:] != data_of(new)[start:]:
        return False
    x, y = numbers_of(old, a), numbers_of(new, b)
    for column in a:
        one, two = x.get(column.name), y.get(column.name)
        if one is None or two is None:
            return False
        if column.code == "A":
            one, two = (np.where(cells == 0, 32, cells) for cells in (one, two))
        if not np.array_equal(one, two):
            return False
    return True


def verdict(path: Path) -> tuple[int, str]:
    """What fitsverify finds: the number of errors, and the first one."""
    tool = shutil.which("fitsverify")
    if tool is None:
        return 0, ""
    done = subprocess.run(
        [tool, "-e", str(path)], capture_output=True, text=True, errors="replace"
    )
    errors = re.findall(r"^\*\*\* Error: *(.*)", done.stdout + done.stderr, re.M)
    return len(errors), errors[0] if errors else ""


def look_at_edits(sweep: Sweep, path: Path, plain: Path, folder: Path) -> None:
    from astropy.io import fits

    if plain.stat().st_size > LARGE:
        return
    before = verdict(plain)
    check_strict(sweep, plain, before)
    with opened(plain) as hdus:
        with sweep.trying("copy refused"):
            check_copy(sweep, path, hdus, folder, before)
        with sweep.trying("header edit refused"):
            check_header_edit(sweep, plain, hdus, folder, before)
        tables = images = 0
        for index, hdu in enumerate(hdus):
            header = hdu.header
            if (
                header.get("ZIMAGE") is True
                or header.get("ZTABLE") is True
                or not hdu.size
            ):
                continue
            if (
                isinstance(hdu, fits.BinTableHDU)
                and header["NAXIS2"] > 3
                and tables < 2
            ):
                columns = columns_of(header)
                names = [column.name for column in columns]
                if all(names) and len(set(names)) == len(names):
                    tables += 1
                    check_table_edits(sweep, plain, index, hdu, columns, folder, before)
            elif isinstance(hdu, (fits.PrimaryHDU, fits.ImageHDU)) and images < 2:
                if not isinstance(hdu, fits.GroupsHDU):
                    images += 1
                    check_image_writes(sweep, plain, index, folder)


def check_strict(sweep: Sweep, path: Path, by_fitsverify: tuple[int, str]) -> None:
    """``torchfits verify --strict`` beside fitsverify."""
    import json
    import sys

    if shutil.which("fitsverify") is None:
        return
    done = subprocess.run(
        [
            sys.executable,
            "-c",
            CLI,
            "verify",
            "--strict",
            "-f",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        errors="replace",
    )
    count, first = by_fitsverify
    try:
        found = json.loads(done.stdout)
    except ValueError:
        if not count:
            sweep.say("verify", None, f"exit {done.returncode}: {done.stderr[-300:]}")
        return
    lines = found if isinstance(found, list) else found.get("results", [found])
    ours = [
        issue["message"]
        for line in lines
        for issue in line.get("issues") or []
        if issue["severity"] == "error"
    ]
    if bool(ours) != bool(count):
        sweep.say(
            "verify", None, f"torchfits: {ours[:2]}; fitsverify: {count}, {first!r}"
        )


def worse(path: Path, before: tuple[int, str]) -> str:
    """What fitsverify finds in a new file, unless the old one had it as well."""
    count, first = verdict(path)
    return (
        f"fitsverify has {count} errors after {before[0]}: {first}"
        if count > before[0]
        else ""
    )


def check_copy(
    sweep: Sweep, path: Path, hdus: Any, folder: Path, before: tuple[int, str]
) -> None:
    import torchfits

    out = folder / "copy.fits"
    with torchfits.open(str(path)) as file:
        file.write(str(out))
    if words := worse(out, before):
        sweep.say("copy", None, words)
    with opened(out) as copies:
        if len(copies) != len(hdus):
            sweep.say("copy", None, f"{len(copies)} HDUs, not {len(hdus)}")
            return
        for index, (old, new) in enumerate(zip(hdus, copies)):
            if data_of(old) != data_of(new) and not same_but_blanks(old, new):
                sizes = (
                    f"{new.size} bytes, not {old.size}" if new.size != old.size else ""
                )
                sweep.say("copy with other data", index, sizes)
            a, b = cards_of(old), cards_of(new)
            if a != b and sorted(map(repr, a)) != sorted(map(repr, b)):
                x, y = Counter(map(repr, a)), Counter(map(repr, b))
                gone = " ".join(list((x - y).elements())[:4])
                added = " ".join(list((y - x).elements())[:4])
                sweep.say(
                    "copy with other cards",
                    index,
                    f"without {gone or None}, with {added or None}",
                )
            elif a != b:
                sweep.say("copy with cards in another order", index)
    out.unlink()


def check_header_edit(
    sweep: Sweep, plain: Path, hdus: Any, folder: Path, before: tuple[int, str]
) -> None:
    import torchfits

    out = folder / "edit.fits"
    shutil.copyfile(plain, out)
    for index in range(min(3, len(hdus))):
        torchfits.update_header(
            str(out),
            {"SWEPT": (1.5, "by a test")},
            hdu=index,
            history="swept by a test",
        )
    if words := worse(out, before):
        sweep.say("header edit", None, words)
    with opened(out) as edited:
        for index, (old, new) in enumerate(zip(hdus, edited, strict=True)):
            if data_of(old) != data_of(new):
                sweep.say("header edit", index, "other data")
            a, b = cards_of(old), cards_of(new)
            if index < 3:
                extra = [("SWEPT", 1.5), ("HISTORY", "swept by a test")]
                b = [card for card in b if card not in extra]
                a = [card for card in a if card not in extra]
            if list(map(repr, a)) != list(map(repr, b)):
                sweep.say("header edit", index, "other cards")
    out.unlink()


def numbers_of(hdu: Any, columns: list[Column]) -> dict[str, Any]:
    """The cells of a table as rows of bytes, for each column."""
    header = hdu.header
    count, width = header["NAXIS2"], header["NAXIS1"]
    rows = np.frombuffer(data_of(hdu), "u1", count * width).reshape(count, width)
    return {c.name: rows[:, c.offset : c.offset + c.width] for c in columns}


def check_table_edits(
    sweep: Sweep,
    plain: Path,
    index: int,
    hdu: Any,
    columns: list[Column],
    folder: Path,
    before: tuple[int, str],
) -> None:
    import torchfits.table as table

    out = folder / "table.fits"
    old = numbers_of(hdu, columns)
    count = hdu.header["NAXIS2"]
    has_heap = any(column.element for column in columns)

    def step(
        name: str, change: Callable[[], None], want: dict[str, np.ndarray]
    ) -> None:
        """Change a new copy, and look at the bytes of all its cells."""
        shutil.copyfile(plain, out)
        with sweep.trying(f"{name} refused", index):
            change()
            if words := worse(out, before):
                sweep.say(name, index, words)
            with opened(out) as edited:
                new = columns_of(edited[index].header)
                if [column.name for column in new] != list(want):
                    sweep.say(name, index, f"columns {[c.name for c in new][:9]}")
                    return
                cells = numbers_of(edited[index], new)
                for column in new:
                    if column.element:
                        continue  # their places in the heap may be others
                    got, wanted = cells[column.name], want[column.name]
                    if got.shape != wanted.shape:
                        sweep.say(
                            name,
                            index,
                            f"{column.name}: {got.shape}, not {wanted.shape}",
                        )
                        return
                    if column.code == "A":
                        got = np.where(got == 0, 32, got)
                        wanted = np.where(wanted == 0, 32, wanted)
                    if not np.array_equal(got, wanted):
                        at = np.argwhere(got != wanted)[0].tolist()
                        row = f"{bytes(got[at[0]])[:24]!r}, not {bytes(wanted[at[0]])[:24]!r}"
                        sweep.say(
                            name, index, f"{column.name} ({column.form}) {at}: {row}"
                        )
                        return
                for other, (a, b) in enumerate(zip(opened_again, edited)):
                    if other != index and data_of(a) != data_of(b):
                        sweep.say(name, index, f"other data in HDU {other}")
            if has_heap:
                kept = [
                    column.name for column in new if column.element not in ("", "X")
                ]
                if kept and name in ("delete rows", "drop a column"):
                    got = table.read(
                        str(out), hdu=index, columns=kept, encoding="latin-1"
                    )
                    full = table.read(
                        str(plain), hdu=index, columns=kept, encoding="latin-1"
                    )
                    wanted = full.slice(2) if name == "delete rows" else full
                    if words := unlike(got, wanted):
                        sweep.say(name, index, f"heap: {words}")

    with opened(plain) as again:
        opened_again = list(again)
        first = {name: cells[:2] for name, cells in old.items()}
        added = {
            name: np.concatenate([cells, first[name]]) for name, cells in old.items()
        }
        changed = {
            name: np.concatenate([cells[:1], first[name], cells[3:]])
            for name, cells in old.items()
        }
        rows: dict[str, Any] = {}
        with sweep.trying("column refused by read_torch", index):
            rows = table.read_torch(str(plain), hdu=index, start_row=1, num_rows=2)
        if rows:
            step(
                "append rows",
                lambda: table.append_rows(str(out), rows, hdu=index),
                added,
            )
            step(
                "update rows",
                lambda: table.update_rows(str(out), rows, slice(1, 3), hdu=index),
                changed,
            )
        step(
            "delete rows",
            lambda: table.delete_rows(str(out), slice(0, 2), hdu=index),
            {name: cells[2:] for name, cells in old.items()},
        )
        if len(columns) > 1:
            gone = columns[len(columns) // 2].name
            step(
                "drop a column",
                lambda: table.drop_columns(str(out), [gone], hdu=index),
                {name: cells for name, cells in old.items() if name != gone},
            )
    out.unlink(missing_ok=True)
    wanted = [
        column.name
        for column in columns
        if column.element != "X" and (column.element or column.code) not in "CM"
    ]
    if wanted and count:
        with sweep.trying("table write refused", index):
            whole = table.read(
                str(plain), hdu=index, columns=wanted, encoding="latin-1"
            )
            table.write(str(out), whole, overwrite=True)
            count, error = verdict(out)
            if count:
                sweep.say("table write", index, f"fitsverify: {count}, {error}")
            if words := unlike(
                table.read(str(out), columns=wanted, encoding="latin-1"), whole, True
            ):
                sweep.say("table write", index, words)
    out.unlink(missing_ok=True)


def check_image_writes(sweep: Sweep, plain: Path, index: int, folder: Path) -> None:
    """Write the pixels again, plain and packed, and have CFITSIO read them."""
    import fitsio
    import torchfits
    from astropy.io import fits

    image = torchfits.read_tensor(str(plain), index)
    if image.ndim < 1 or not image.numel():
        return
    raw = image.numpy()
    kinds: list[tuple[str, dict[str, Any]]] = [("plain", {"checksum": True})]
    if image.ndim >= 2:
        if raw.dtype.kind == "f":
            kinds.append(("GZIP_2", {"compress": "GZIP_2", "quantize_level": 0}))
        elif raw.dtype.itemsize < 8:
            kinds += [
                (name, {"compress": name})
                for name in ("RICE_1", "GZIP_2", "HCOMPRESS_1")
                # HCOMPRESS wants tiles of 4 by 4 pixels at least.
                if name != "HCOMPRESS_1" or min(raw.shape[-2:]) >= 4
            ]
    for name, how in kinds:
        out = folder / f"image-{name}.fits"
        with sweep.trying(
            "image write refused", index, f"{name} of {raw.dtype} {raw.shape}: "
        ):
            torchfits.write_tensor(str(out), image, **how)
            count, error = verdict(out)
            if count:
                sweep.say("image write", index, f"{name}: fitsverify: {count}, {error}")
            if name != "plain" and raw.ndim > 3:
                # CFITSIO unpacks at most three axes.
                judge, got = "astropy", fits.getdata(out, 1)
            else:
                judge = "CFITSIO"
                with fitsio.FITS(str(out)) as file:
                    got = file[0 if name == "plain" else 1].read()
            if words := difference(got, raw):
                sweep.say("image write", index, f"{name}, as {judge} reads it: {words}")
            if words := difference(
                torchfits.read_tensor(str(out), 0 if name == "plain" else 1).numpy(),
                raw,
            ):
                sweep.say("image write", index, f"{name}: {words}")
            if name == "plain":
                bytes_ = out.read_bytes()
                if ones_sum(bytes_) not in (0, 0xFFFFFFFF):
                    sweep.say("image write", index, "the checksum is wrong")
        out.unlink(missing_ok=True)
