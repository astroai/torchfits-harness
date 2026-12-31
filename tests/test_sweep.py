"""The sweep over unknown files finds faults that are planted, and none in good files."""

from __future__ import annotations

import importlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torchfits
import torchfits.table as table
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.sweep import fetch  # noqa: E402
from benchmarks.sweep.__main__ import NO_FAULT, compare, main, read_lines, sweep_one  # noqa: E402
from benchmarks.sweep.times import MORE, READERS, TASKS, summary  # noqa: E402

#: What HDUList.write changes on purpose, or what is known of it. See docs/parity.md.
COPIES = {
    "copy with cards in another order",
    "copy with other cards",
    "copy with other data",
}


@pytest.fixture
def sample(tmp_path: Path) -> Path:
    """An image, a scaled image, a compressed one, and a table with most kinds of columns."""
    chance = np.random.default_rng(5)
    image = chance.normal(size=(40, 50)).astype("f4")
    scaled = fits.ImageHDU(
        chance.integers(-9, 9, (3, 20, 30)).astype("i2"), name="SCALED"
    )
    scaled.header["BSCALE"], scaled.header["BZERO"] = 0.25, 3.0
    packed = fits.CompImageHDU(
        chance.integers(0, 99, (60, 60)).astype("i4"), name="PACKED"
    )
    cells = np.empty(12, dtype=object)
    cells[:] = [np.arange(i % 4, dtype="f4") for i in range(12)]
    rows = fits.BinTableHDU.from_columns(
        [
            fits.Column("ID", "1K", array=np.arange(12) + 2**60),
            fits.Column("FLUX", "3E", array=chance.normal(size=(12, 3))),
            fits.Column("NAME", "5A", array=[f"s{i}" for i in range(12)]),
            fits.Column(
                "CUBE", "6I", dim="(3,2)", array=np.arange(72).reshape(12, 2, 3)
            ),
            fits.Column(
                "WORDS", "8A", dim="(4,2)", array=[["ab", f"c{i}"] for i in range(12)]
            ),
            fits.Column("FLAG", "1L", array=np.arange(12) % 3 == 0),
            fits.Column(
                "BITS", "10X", array=chance.integers(0, 2, (12, 10)).astype(bool)
            ),
            fits.Column("COUNT", "1J", bzero=2**31, array=np.arange(12, dtype="u4")),
            fits.Column("LIST", "PE()", array=cells),
        ],
        name="ROWS",
    )
    path = tmp_path / "sample.fits"
    fits.HDUList([fits.PrimaryHDU(image), scaled, packed, rows]).writeto(
        path, checksum=True
    )
    return path


def look(
    path: Path, deep: bool = False, times: bool = False, limit: float = 60
) -> dict[str, str]:
    """The findings: a text for each kind, with a line for each of them."""
    lines = sweep_one((str(path), deep, times, limit))
    assert sum(line["kind"] == "done" for line in lines) == 1
    found: dict[str, str] = {}
    for line in lines:
        if line["kind"] != "done":
            found[line["kind"]] = found.get(line["kind"], "") + line["detail"] + "\n"
    return found


def test_a_good_file_has_no_findings(sample: Path) -> None:
    assert set(look(sample, deep=True)) <= COPIES


def test_times_of_all_readers(sample: Path) -> None:
    times = json.loads(look(sample, times=True)["time"])
    assert set(times) == set(TASKS)
    for task, by_reader in times.items():
        assert set(by_reader) == set(READERS), task
        assert all(value > 0 for value in by_reader.values()), (task, by_reader)


def test_times_of_writing_and_of_a_condition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "large.fits"
    image = fits.PrimaryHDU(np.arange(160_000, dtype="i4").reshape(400, 400))
    rows = fits.BinTableHDU.from_columns(
        [fits.Column("FLUX", "1E", array=np.arange(3000.0))]
    )
    fits.HDUList([image, rows]).writeto(path)
    monkeypatch.setattr(sys, "argv", ["sweep", str(path), "--times"])
    assert main() == 0
    out = capsys.readouterr().out
    for task in (*TASKS, *MORE):
        assert f"\n{task:12s}     1 files, median ratio" in out
    times = json.loads(look(path, times=True)["time"])
    for task, by_reader in times.items():
        assert set(by_reader) == set(READERS), task
        assert all(value > 0 for value in by_reader.values()), (task, by_reader)


def test_the_summary_leaves_out_errors() -> None:
    def line(**times: Any) -> dict[str, Any]:
        return {
            "file": "a.fits",
            "hdu": None,
            "kind": "time",
            "detail": json.dumps({"all": times}),
        }

    lines = [
        line(torchfits=1.0, astropy=4.0, fitsio=2),
        line(torchfits=3.0, fitsio=1.0),
    ]
    lines += [
        line(torchfits="OSError", fitsio=1.0),
        line(torchfits=1.0, astropy="OSError"),
    ]
    (only,) = summary(lines)
    assert (
        only.split()
        == "all 2 files, median ratio 1.75, slower in 1, at most 3.0 (a.fits)".split()
    )


def test_a_wrong_pixel_is_found(sample: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    right = torchfits.read_tensor

    def wrong(path: str, hdu: Any = 0, **how: Any) -> torch.Tensor:
        got = right(path, hdu, **how).clone()
        got.view(-1)[7] += 1
        return got

    monkeypatch.setattr(torchfits, "read_tensor", wrong)
    found = look(sample)["image"]
    assert "1 of 2000 values, first at (0, 7)" in found  # plain
    assert "1 of 1800 values, first at (0, 0, 7)" in found  # scaled
    assert "1 of 3600 values, first at (0, 7)" in found  # compressed


def test_a_wrong_cell_is_found(sample: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    right = table.read_torch

    def wrong(path: str, **how: Any) -> dict[str, Any]:
        got = right(path, **how)
        if "ID" in got:
            got["ID"] = got["ID"].clone()
            got["ID"][3] += 1
        return got

    monkeypatch.setattr(table, "read_torch", wrong)
    assert "ID (1K): 1 of 12 values" in look(sample)["column of read_torch"]


def test_a_wrong_row_of_a_part_is_found(
    sample: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    right = table.read

    def wrong(path: str, **how: Any) -> Any:
        got = right(path, **how)
        return got.slice(1) if "where" in how else got

    monkeypatch.setattr(table, "read", wrong)
    assert "rows, not" in look(sample, deep=True)["rows by a condition"]


def test_a_wrong_command_is_found(
    sample: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = importlib.import_module("torchfits.cli.main")
    right = module.main

    def wrong() -> int:
        if sys.argv[1] == "stats":
            print(
                json.dumps(
                    [
                        {
                            "hdu": 0,
                            **dict.fromkeys(["min", "max", "mean", "std"], 0.5),
                            "median": 9,
                        }
                    ]
                )
            )
            return 0
        if sys.argv[1] == "probe":
            return 3
        code = right()
        if sys.argv[1] == "copy":
            Path(sys.argv[3]).write_bytes(b"SIMPLE  =")
        return code

    monkeypatch.setattr(module, "main", wrong)
    found = look(sample, deep=True)
    assert found["stats"].count("median: 9, not") == 1
    assert found["probe refused"].startswith("exit 3")
    assert found["copy command"].startswith("exit 0")


def test_an_error_is_found(sample: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def wrong(*args: Any, **how: Any) -> Any:
        raise RuntimeError("no such luck")

    monkeypatch.setattr(torchfits, "read_header", wrong)
    assert "RuntimeError: no such luck" in look(sample)["header refused"]


def test_a_crash_and_an_endless_read_are_found(
    sample: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(torchfits, "read_tensor", lambda *args, **how: os.abort())
    assert look(sample)["crash"] == "exit code -6\n"
    monkeypatch.setattr(torchfits, "read_tensor", lambda *args, **how: time.sleep(60))
    assert look(sample, limit=2)["no end"] == "2 s\n"


def test_what_is_not_fits_is_a_finding(tmp_path: Path) -> None:
    path = tmp_path / "page.fits"
    path.write_text("<html>not here</html>")
    assert "torchfits" in look(path)["astropy cannot open it"]


def test_a_file_that_is_refused_is_one_finding(
    sample: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bad = sample.with_name("bad.fits")
    right = b"BITPIX  =                  -32"
    bad.write_bytes(
        sample.read_bytes().replace(right, b"BITPIX  =                   13", 1)
    )
    assert set(look(bad, deep=True, times=True)) == {"file refused, as by CFITSIO"}

    def wrong(*args: Any, **how: Any) -> Any:
        raise RuntimeError("no such luck")

    monkeypatch.setattr(torchfits, "open", wrong)
    assert look(sample, deep=True) == {"file refused": "RuntimeError: no such luck\n"}


def test_a_stopped_run_goes_on(
    sample: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = sample.with_name("out.jsonl")
    other = sample.with_name("other.fits")
    other.write_bytes(sample.read_bytes())
    monkeypatch.setattr(sys, "argv", ["sweep", str(sample), "--out", str(out)])
    assert main() == 0
    assert [line["kind"] for line in read_lines(out)] == ["done"]
    out.write_text(out.read_text() + '{"file": "stopped in the mid')
    files = [str(sample), str(other)]
    monkeypatch.setattr(sys, "argv", ["sweep", *files, "--out", str(out), "--resume"])
    assert main() == 0
    assert "1 files in" in capsys.readouterr().out.splitlines()[-1]
    assert [line["file"] for line in read_lines(out)] == files


def test_two_runs_compared(capsys: pytest.CaptureFixture[str]) -> None:
    def line(file: str, kind: str, hdu: int | None = 0) -> dict[str, Any]:
        return {"file": file, "hdu": hdu, "kind": kind, "detail": "why"}

    old = [
        line("/a/x/1.fits", "image"),
        line("/a/x/2.fits", "done"),
        line("/a/x/1.fits", "done"),
    ]
    new = [
        line("/b/x/1.fits", "done"),
        line("/b/x/2.fits", "header"),
        line("/b/x/2.fits", "done"),
    ]
    new += [line("/b/x/3.fits", "image"), line("/b/x/2.fits", "time")]
    assert compare(new, old) == 1
    out = capsys.readouterr().out
    assert "new: x/2.fits 0 header: why" in out and "gone: x/1.fits 0 image: why" in out
    assert "x/3.fits" not in out
    assert set(NO_FAULT) == {"time", "done"}


@pytest.mark.independent
def test_the_list_of_files_is_sound() -> None:
    known = fetch.entries()
    assert len({entry.path for entry in known}) == len(known) > 1000
    for entry in known:
        assert entry.url.startswith("https://") and " " not in entry.url, entry
        assert entry.sha256 == "-" or len(entry.sha256) == 64, entry
        assert entry.bytes > 100, entry
        folder, name = entry.path.split("/")
        assert folder and name and ".." not in entry.path, entry


@pytest.mark.independent
def test_fetch_keeps_only_what_the_list_describes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    served = tmp_path / "served.fits"
    served.write_bytes(b"SIMPLE  =")
    monkeypatch.setenv("TORCHFITS_SWEEP_DIR", str(tmp_path / "files"))
    monkeypatch.setattr(fetch, "LIST", tmp_path / "files.tsv")
    good = fetch.add(served.as_uri(), "mission/a.fits", fetch.root())
    fetch.save([good], fetch.LIST)
    assert fetch.entries(fetch.LIST) == [good]
    (fetch.root() / good.path).unlink()
    assert fetch.fetch([good], fetch.root()) == []
    assert (fetch.root() / good.path).read_bytes() == b"SIMPLE  ="
    changed = good._replace(path="mission/b.fits", sha256="0" * 64)
    assert "sha256 mismatch" in fetch.fetch([changed], fetch.root())[0]
    assert not (fetch.root() / changed.path).exists()
    assert fetch.fetch([changed._replace(sha256="-")], fetch.root()) == []
