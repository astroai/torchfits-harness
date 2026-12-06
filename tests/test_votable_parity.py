"""VOTable output (torchfits 1.4) against astropy: the same table either way.

``torchfits.table.write_votable`` (and ``torchfits convert OUT.vot``) writes a
VOTable 1.4 ``TABLEDATA`` document; astropy's VOTable parser must read back
exactly the table astropy reads from the source FITS file: values, units and
vector cell shapes.
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("torch")
votable = pytest.importorskip("astropy.io.votable")
from astropy.io import fits  # noqa: E402
from astropy.table import Table  # noqa: E402

import torchfits  # noqa: E402
import torchfits.table  # noqa: E402


@pytest.fixture
def catalog(tmp_path):
    rng = np.random.default_rng(5)
    n = 200
    cols = [
        fits.Column("ID", "K", array=np.arange(n)),
        fits.Column("RA", "D", unit="deg", array=rng.uniform(0, 360, n)),
        fits.Column("MAG", "E", unit="mag", array=rng.normal(20, 1, n)),
        fits.Column("FLAG", "L", array=rng.integers(0, 2, n).astype(bool)),
        fits.Column("NAME", "8A", array=[f"src{i}" for i in range(n)]),
        fits.Column("VEC", "6I", dim="(3,2)", array=rng.integers(-99, 99, (n, 2, 3))),
    ]
    path = tmp_path / "cat.fits"
    hdu = fits.BinTableHDU.from_columns(cols, name="SOURCES")
    hdu.writeto(path)
    return path


def _assert_same(back: Table, ref: Table) -> None:
    assert back.colnames == ref.colnames
    for name in ref.colnames:
        a, b = np.asarray(back[name]), np.asarray(ref[name])
        if name == "NAME":

            def text(x):
                return (x.decode() if isinstance(x, bytes) else str(x)).strip()

            assert [text(x) for x in a] == [text(x) for x in b]
            continue
        assert a.shape == b.shape, name
        np.testing.assert_array_equal(a, b, err_msg=name)
        if ref[name].unit is not None:
            assert back[name].unit == ref[name].unit, name


def test_write_votable_matches_astropy_fits_read(tmp_path, catalog):
    out = tmp_path / "cat.vot"
    torchfits.table.write_votable(str(out), str(catalog), stream=True)
    back = votable.parse_single_table(str(out)).to_table()
    _assert_same(back, Table.read(catalog, hdu=1))
    assert votable.parse(str(out)).get_first_table().name == "SOURCES"


def test_convert_to_votable_with_selection(tmp_path, catalog):
    out = tmp_path / "bright.vot"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torchfits.cli",
            "convert",
            str(catalog),
            str(out),
            "-c",
            "ID,MAG",
            "-w",
            "MAG < 20",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    ref = Table.read(catalog, hdu=1)
    ref = ref[ref["MAG"] < 20][["ID", "MAG"]]
    _assert_same(votable.parse_single_table(str(out)).to_table(), ref)


def test_table_writer_is_one_public_type(tmp_path):
    """``table.writer()`` returns a ``torchfits.table.TableWriter`` with or
    without ``compress=``. The plain table is checked with astropy; the
    tile-compressed one (``ZTABLE``) with torchfits, since astropy does not
    expand compressed tables."""
    for compress in (False, True):
        path = tmp_path / f"w{int(compress)}.fits"
        writer = torchfits.table.writer(str(path), compress=compress)
        assert isinstance(writer, torchfits.table.TableWriter)
        with writer:
            for start in range(0, 30, 10):
                writer.write({"X": np.arange(start, start + 10, dtype=np.int32)})
        if compress:
            # astropy does not expand tile-compressed tables (ZTABLE).
            back = torchfits.table.read(str(path)).column("X").to_pylist()
            assert back == list(range(30))
            continue
        with fits.open(path) as hdul:
            assert hdul[1].data["X"].tolist() == list(range(30))


def test_arrow_nulls_and_datatypes_match_astropy(tmp_path):
    """Each Arrow type gets the VOTable datatype that holds it exactly, and a
    null -- scalar, or an element of a boolean array -- reads back masked in
    astropy, at the same rows."""
    pa = pytest.importorskip("pyarrow")
    columns = {
        "U8": (pa.array([1, None, 3], pa.uint8()), "unsignedByte"),
        "I16": (pa.array([1, None, -3], pa.int16()), "short"),
        "U16": (pa.array([1, 2, 65535], pa.uint16()), "int"),
        "I32": (pa.array([None, 2, 3], pa.int32()), "int"),
        "U32": (pa.array([1, 2, 2**32 - 1], pa.uint32()), "long"),
        "I64": (pa.array([1, None, -(2**62)], pa.int64()), "long"),
        "F32": (pa.array([1.5, None, 2.5], pa.float32()), "float"),
        "F64": (pa.array([None, 2.5, 3.5], pa.float64()), "double"),
        "B": (pa.array([True, None, False]), "boolean"),
        "S": (pa.array(["a", "bc", "é"]), "unicodeChar"),
        "BV": (
            pa.array([[True, None], [False, True], None], pa.list_(pa.bool_(), 2)),
            "boolean",
        ),
    }
    table = pa.table({name: col for name, (col, _) in columns.items()})
    out = tmp_path / "types.vot"
    torchfits.table.write_votable(str(out), table)
    parsed = votable.parse_single_table(str(out))
    assert {f.name: f.datatype for f in parsed.fields} == {
        name: datatype for name, (_, datatype) in columns.items()
    }
    back = parsed.to_table()
    for name, (col, _) in columns.items():
        values = col.to_pylist()
        if name == "BV":
            want_mask = [[v is None for v in (c or [None, None])] for c in values]
            assert np.asarray(back[name].mask).tolist() == want_mask
            got = np.asarray(back[name].filled(False)).tolist()
            assert got == [[bool(v) for v in (c or [None, None])] for c in values]
            continue
        mask = getattr(back[name], "mask", np.zeros(len(values), bool))
        assert np.asarray(mask).tolist() == [v is None for v in values], name
        got = [None if m else v for v, m in zip(back[name].tolist(), np.asarray(mask))]
        assert got == values, name


def test_time_zone_aware_timestamps_are_written_in_utc(tmp_path):
    """VOTable/DALI timestamps carry no offset: a zoned time is converted to
    UTC, not written with its local clock reading."""
    import datetime

    pa = pytest.importorskip("pyarrow")
    plus2 = datetime.timezone(datetime.timedelta(hours=2))
    stamps = [datetime.datetime(2020, 1, 1, 12, tzinfo=plus2), None]
    table = pa.table({"T": pa.array(stamps, pa.timestamp("s", tz="+02:00"))})
    out = tmp_path / "t.vot"
    torchfits.table.write_votable(str(out), table)
    parsed = votable.parse_single_table(str(out))
    (field,) = parsed.fields
    assert (field.datatype, field.xtype) == ("char", "timestamp")
    assert parsed.to_table()["T"].tolist()[0] == "2020-01-01T10:00:00"


def test_streamed_and_whole_table_documents_are_identical(tmp_path, catalog):
    """``stream=True`` writes batch by batch what ``stream=False`` (the
    default) writes from the whole table."""
    whole, streamed = tmp_path / "whole.vot", tmp_path / "streamed.vot"
    torchfits.table.write_votable(str(whole), str(catalog))
    torchfits.table.write_votable(str(streamed), str(catalog), stream=True)
    assert whole.read_bytes() == streamed.read_bytes()
    _assert_same(
        votable.parse_single_table(str(whole)).to_table(), Table.read(catalog, hdu=1)
    )


def test_fits_string_arrays_are_refused_not_merged(tmp_path):
    """An ``nA`` column whose ``TDIM`` has two or more axes is an array of
    strings, which VOTable cannot hold: a usage error naming the column,
    with nothing written (it used to come out as one merged string)."""
    names = np.array([["ab", "cd"], ["ef", "gh"]])
    col = fits.Column("NAMES", "4A", dim="(2,2)", array=names)
    src = tmp_path / "strings.fits"
    fits.BinTableHDU.from_columns([col]).writeto(src)
    out = tmp_path / "strings.vot"
    with pytest.raises(TypeError, match="NAMES"):
        torchfits.table.write_votable(str(out), str(src))
    assert not out.exists()
    result = subprocess.run(
        [sys.executable, "-m", "torchfits.cli", "convert", str(src), str(out)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2, result.stderr
    assert "NAMES" in result.stderr and not out.exists()
