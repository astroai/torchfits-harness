"""Behaviour of ``Header.copy`` and ``TableHDURef.header`` (torchfits >= 1.3.2).

The public-surface gate matched these two names by substring only, because
"copy" and "header" are common words in the test tree. These tests check
what they actually do.
"""

from __future__ import annotations

from pathlib import Path

import torch
from astropy.io import fits

import torchfits


def _header() -> torchfits.Header:
    h = torchfits.Header({"OBJECT": ("M31", "target name"), "EXPTIME": 30.0})
    h.add_comment("first comment")
    h.add_history("made by the harness")
    return h


def test_header_copy_is_an_independent_header_with_cards() -> None:
    h = _header()
    c = h.copy()
    assert type(c) is torchfits.Header
    assert c is not h
    assert dict(c) == dict(h)
    assert c.comments("OBJECT") == h.comments("OBJECT") == ["target name"]
    assert c.get_comment() == h.get_comment() == ["first comment"]
    assert c.get_history() == h.get_history() == ["made by the harness"]
    # Independent: changing the copy leaves the original alone, and vice versa.
    c["OBJECT"] = "M33"
    c.add_history("edited copy")
    h["EXPTIME"] = 60.0
    assert h["OBJECT"] == "M31" and c["EXPTIME"] == 30.0
    assert "edited copy" not in h.get_history()


def test_header_copy_keeps_cards_through_write(tmp_path: Path) -> None:
    # dict.copy() returned a plain mapping without the card list, so comments
    # and history vanished on write. Header.copy keeps them.
    path = tmp_path / "copy.fits"
    torchfits.write(
        path.as_posix(), torch.zeros(4, 4), header=_header().copy(), overwrite=True
    )
    with fits.open(path) as hdul:
        hdr = hdul[0].header
        assert hdr["OBJECT"] == "M31"
        assert hdr.comments["OBJECT"] == "target name"
        assert "first comment" in str(hdr["COMMENT"])
        assert "made by the harness" in str(hdr["HISTORY"])


def test_table_ref_header_is_read_from_its_own_hdu(tmp_path: Path) -> None:
    path = tmp_path / "table.fits"
    torchfits.write(
        path.as_posix(),
        {"flux": torch.arange(5, dtype=torch.float32)},
        header=_header(),
        overwrite=True,
    )
    with fits.open(path) as hdul:
        expected = hdul[1].header
    with torchfits.open(path.as_posix()) as hdul:
        ref = hdul[1]
        assert type(ref).__name__ == "TableHDURef"
        hdr = ref.header
        assert isinstance(hdr, torchfits.Header)
        assert hdr is ref.header  # read once, then cached on the ref
        assert hdr["NAXIS2"] == expected["NAXIS2"] == 5
        assert hdr["TFIELDS"] == expected["TFIELDS"]
        assert hdr["TTYPE1"] == "flux"
        assert hdr["OBJECT"] == "M31"
        assert ref.num_rows == 5


def test_table_ref_header_setter_replaces_the_header(tmp_path: Path) -> None:
    path = tmp_path / "table.fits"
    torchfits.write(
        path.as_posix(), {"x": torch.arange(3, dtype=torch.int32)}, overwrite=True
    )
    with torchfits.open(path.as_posix()) as hdul:
        ref = hdul[1]
        replacement = torchfits.Header({"NAXIS2": 3, "EXTNAME": "NEW"})
        ref.header = replacement
        assert ref.header is replacement
        assert ref.header["EXTNAME"] == "NEW"


def test_table_ref_header_is_a_snapshot_taken_at_open(tmp_path: Path) -> None:
    """The ref keeps the header read when the file was opened; deleting the
    file afterwards does not make it disappear or change."""
    path = tmp_path / "gone.fits"
    torchfits.write(
        path.as_posix(), {"x": torch.arange(3, dtype=torch.int32)}, overwrite=True
    )
    with torchfits.open(path.as_posix()) as hdul:
        ref = hdul[1]
        before = dict(ref.header)
    path.unlink()
    assert dict(ref.header) == before
    assert ref.header["NAXIS2"] == 3
