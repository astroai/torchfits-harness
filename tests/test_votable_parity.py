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
    """``table.writer()`` returns ``torchfits.table.TableWriter`` with or
    without ``compress=``; both publish what astropy reads back."""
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
