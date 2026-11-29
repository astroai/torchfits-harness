"""Every file torchfits writes passes fitsverify and reads back identically
(plan §H7 and exit gate §0.4).

Each fixture below is written by one torchfits writer -- images of every
dtype and rank, every tile-compression codec, MEFs, binary and ASCII tables
of every column kind, the streaming image and table writers, the in-place
mutations (append/insert rows and columns, write_subset, insert_hdu,
checksums) and the CLI writers (compress, decompress, setkey, cutout) -- and
must

* pass ``fitsverify`` with zero errors (warnings are listed, not failed), and
* read back with the values that were written, in astropy, fitsio and CFITSIO
  direct (``benchmarks/cfitsio_ctypes.py``), lossless cases bit for bit.

``TORCHFITS_HARNESS_VERIFY_WRITES=1`` additionally checks every file any
harness test writes through torchfits (see ``conftest.py``).
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import torchfits  # noqa: E402
import torchfits.table as tf_table  # noqa: E402
from astropy.io import fits  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import cfitsio_ctypes as cf  # noqa: E402

FITSVERIFY = shutil.which("fitsverify")
pytestmark = pytest.mark.skipif(FITSVERIFY is None, reason="fitsverify is not on PATH")

RNG = np.random.default_rng(1404)


def fitsverify(path: Path) -> tuple[int, int, str]:
    """(warnings, errors, report) from fitsverify."""
    r = subprocess.run([FITSVERIFY, str(path)], capture_output=True, text=True)
    out = r.stdout + r.stderr
    m = re.search(
        r"\*\*\*\* Verification found (\d+) warning\(s\) and (\d+) error\(s\)", out
    )
    if m is None:
        m2 = re.search(r"(\d+) warnings? and (\d+) errors?", out)
        assert m2, out[-2000:]
        m = m2
    return int(m.group(1)), int(m.group(2)), out


def assert_verified(path: Path) -> None:
    _warnings, errors, report = fitsverify(path)
    assert errors == 0, (
        f"fitsverify found {errors} error(s) in {path.name}:\n{report[-3000:]}"
    )


def _same(got: np.ndarray, want: np.ndarray, what: str) -> None:
    got, want = np.asarray(got), np.asarray(want)
    assert got.shape == want.shape, f"{what}: {got.shape} != {want.shape}"
    if want.dtype.kind == "f" or got.dtype.kind == "f":
        g, w = got.astype(np.float64), want.astype(np.float64)
        np.testing.assert_array_equal(np.isnan(g), np.isnan(w), err_msg=what)
        ok = ~np.isnan(w)
        np.testing.assert_array_equal(
            g[ok].view(np.uint64), w[ok].view(np.uint64), err_msg=what
        )
    else:
        np.testing.assert_array_equal(
            got.astype(object), want.astype(object), err_msg=what
        )


def check_image(path: Path, hdu: int, want: np.ndarray) -> None:
    """astropy, fitsio and CFITSIO direct read back ``want`` exactly."""
    import fitsio

    _same(fits.getdata(path, hdu), want, f"{path.name}[{hdu}] astropy")
    _same(fitsio.read(str(path), ext=hdu), want, f"{path.name}[{hdu}] fitsio")
    _same(cf.read_image(path, hdu), want, f"{path.name}[{hdu}] CFITSIO direct")


def check_table(path: Path, hdu: int, want: dict[str, np.ndarray]) -> None:
    import fitsio

    ap = fits.getdata(path, hdu)
    fi = fitsio.read(str(path), ext=hdu)
    for name, values in want.items():
        values = np.asarray(values)
        if values.dtype.kind in "SU":
            exp = [str(v).rstrip() for v in values]
            assert [str(v).rstrip() for v in ap[name]] == exp, (path.name, name)
            assert [
                (v.decode() if isinstance(v, bytes) else str(v)).rstrip()
                for v in fi[name]
            ] == exp, (path.name, name)
            continue
        _same(ap[name], values, f"{path.name}[{hdu}].{name} astropy")
        _same(fi[name], values, f"{path.name}[{hdu}].{name} fitsio")
        if values.dtype.kind in "iufc":
            with cf.File(path) as f:
                f.move(hdu)
                direct = f.read_column_scaled(name)
            if direct is not None:
                _same(direct, values, f"{path.name}[{hdu}].{name} CFITSIO direct")


# --------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------

IMAGE_DTYPES = [
    "uint8",
    "int16",
    "int32",
    "int64",
    "float32",
    "float64",
    "uint16",
    "uint32",
]


def _image(dtype: str, shape: tuple[int, ...]) -> np.ndarray:
    if np.dtype(dtype).kind == "f":
        a = RNG.normal(size=shape).astype(dtype)
        a.flat[0] = np.nan
        a.flat[1] = -0.0
        return a
    info = np.iinfo(dtype)
    return RNG.integers(info.min, info.max, size=shape, dtype=dtype, endpoint=True)


@pytest.mark.parametrize("dtype", IMAGE_DTYPES)
@pytest.mark.parametrize(
    "shape", [(17,), (13, 7), (3, 11, 5), (2, 3, 4, 5)], ids=["1d", "2d", "3d", "4d"]
)
def test_image_write(tmp_path: Path, dtype: str, shape: tuple[int, ...]) -> None:
    path = tmp_path / "img.fits"
    data = _image(dtype, shape)
    torchfits.write(str(path), torch.from_numpy(data), overwrite=True, checksum=True)
    assert_verified(path)
    check_image(path, 0, data)


def test_image_write_with_header(tmp_path: Path) -> None:
    path = tmp_path / "hdr.fits"
    data = _image("float32", (8, 8))
    header = {"OBJECT": "NGC 1234", "EXPTIME": 30.5, "FLAG": True, "NCOMBINE": 3}
    torchfits.write(str(path), torch.from_numpy(data), header=header, overwrite=True)
    assert_verified(path)
    h = fits.getheader(path)
    assert (h["OBJECT"], h["EXPTIME"], h["FLAG"], h["NCOMBINE"]) == (
        "NGC 1234",
        30.5,
        True,
        3,
    )
    check_image(path, 0, data)


LOSSLESS = {
    "RICE_1": "int16",
    "GZIP_1": "float32",
    "GZIP_2": "int32",
    "HCOMPRESS_1": "int16",
    "PLIO_1": "uint8",
}


@pytest.mark.parametrize("codec", sorted(LOSSLESS))
def test_compressed_image_write(tmp_path: Path, codec: str) -> None:
    path = tmp_path / "comp.fits"
    dtype = LOSSLESS[codec]
    if dtype == "float32":
        data = RNG.normal(size=(64, 48)).astype(dtype)
    else:
        data = RNG.integers(0, 200, size=(64, 48)).astype(dtype)
    kw: dict[str, Any] = {"compress": codec, "overwrite": True}
    if dtype == "float32":
        kw["quantize_level"] = 0  # lossless GZIP of floats
    torchfits.write(str(path), torch.from_numpy(data), **kw)
    assert_verified(path)
    check_image(path, 1, data)


def test_quantized_float_compression_is_valid(tmp_path: Path) -> None:
    path = tmp_path / "q.fits"
    data = RNG.normal(100, 5, size=(64, 64)).astype("float32")
    torchfits.write(
        str(path),
        torch.from_numpy(data),
        compress="RICE_1",
        dither_seed=7,
        overwrite=True,
    )
    assert_verified(path)
    for got in (fits.getdata(path, 1), cf.read_image(path, 1)):
        assert np.abs(got - data).max() < 5.0  # quantized: close, not exact


def test_mef_write_and_hdu_mutations(tmp_path: Path) -> None:
    path = tmp_path / "mef.fits"
    a, b = _image("float32", (16, 16)), _image("int16", (8, 4))
    torchfits.write(
        str(path), [torch.from_numpy(a), torch.from_numpy(b)], overwrite=True
    )
    assert_verified(path)
    c = _image("int32", (5, 5))
    torchfits.insert_hdu(str(path), torch.from_numpy(c), index=1)
    assert_verified(path)
    patch = np.full((2, 3), 7.0, dtype="float32")
    torchfits.write_subset(str(path), torch.from_numpy(patch), start=(4, 5), hdu=0)
    a[4:6, 5:8] = patch
    torchfits.write_checksums(str(path), hdu=0)
    assert_verified(path)
    check_image(path, 0, a)
    check_image(path, 1, c)
    with fits.open(path, checksum=True) as hdul:
        assert hdul[0].verify_checksum() == 1


def test_streaming_image_writer(tmp_path: Path) -> None:
    from torchfits import image

    path = tmp_path / "stream.fits"
    data = _image("float32", (40, 30))
    with image.writer(str(path), (40, 30), torch.float32, overwrite=True) as w:
        for y in range(0, 40, 16):
            w.write(torch.from_numpy(data[y : y + 16]))
    assert_verified(path)
    check_image(path, 0, data)


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------


def _columns(n: int = 50) -> dict[str, np.ndarray]:
    return {
        "B": RNG.integers(0, 255, n).astype("uint8"),
        "I": RNG.integers(-30000, 30000, n).astype("int16"),
        "J": RNG.integers(-(2**31), 2**31 - 1, n).astype("int32"),
        "K": RNG.integers(-(2**62), 2**62, n).astype("int64"),
        "U2": RNG.integers(0, 65535, n).astype("uint16"),
        "U4": RNG.integers(0, 2**32 - 1, n, dtype=np.uint64).astype("uint32"),
        "E": RNG.normal(size=n).astype("float32"),
        "D": RNG.normal(size=n),
        "L": RNG.random(n) < 0.5,
        "S": np.array([f"src{i:04d}" for i in range(n)]),
        "V3E": RNG.normal(size=(n, 3)).astype("float32"),
        "C": (RNG.normal(size=n) + 1j * RNG.normal(size=n)).astype("complex64"),
    }


def test_binary_table_write(tmp_path: Path) -> None:
    path = tmp_path / "t.fits"
    cols = _columns()
    tf_table.write(
        str(path),
        {
            k: torch.from_numpy(v) if v.dtype.kind not in "U" else list(v)
            for k, v in cols.items()
        },
        overwrite=True,
        checksum=True,
    )
    assert_verified(path)
    check_table(path, 1, cols)


def test_ascii_table_write(tmp_path: Path) -> None:
    path = tmp_path / "ascii.fits"
    cols = {
        "N": np.arange(20, dtype="int32"),
        "X": np.linspace(0, 1, 20),
        "NAME": np.array([f"r{i}" for i in range(20)]),
    }
    tf_table.write(
        str(path),
        {
            "N": torch.from_numpy(cols["N"]),
            "X": torch.from_numpy(cols["X"]),
            "NAME": list(cols["NAME"]),
        },
        table_type="ascii",
        overwrite=True,
    )
    assert_verified(path)
    ap = fits.getdata(path, 1)
    np.testing.assert_array_equal(ap["N"], cols["N"])
    np.testing.assert_allclose(ap["X"], cols["X"], rtol=1e-12)
    assert [s.strip() for s in ap["NAME"]] == list(cols["NAME"])


def test_variable_length_and_tdim_columns(tmp_path: Path) -> None:
    import pyarrow as pa

    path = tmp_path / "vla.fits"
    vla = [np.arange(k, dtype="float32") for k in (0, 1, 5, 3)]
    cube = RNG.normal(size=(4, 2, 3)).astype("float32")
    tbl = pa.table(
        {
            "VLA": pa.array([v.tolist() for v in vla], type=pa.list_(pa.float32())),
            "ID": pa.array([1, 2, 3, 4], pa.int32()),
        }
    )
    tf_table.write(str(path), tbl, overwrite=True)
    assert_verified(path)
    ap = fits.getdata(path, 1)
    for row, want in zip(ap["VLA"], vla):
        _same(np.asarray(row), want, "VLA row")
    path2 = tmp_path / "tdim.fits"
    tf_table.write(str(path2), {"CUBE": torch.from_numpy(cube)}, overwrite=True)
    assert_verified(path2)
    _same(fits.getdata(path2, 1)["CUBE"], cube, "TDIM cells astropy")


def test_compressed_table_write(tmp_path: Path) -> None:
    path = tmp_path / "ct.fits"
    cols = {k: v for k, v in _columns(300).items() if k not in ("S", "C")}
    tf_table.write(
        str(path),
        {k: torch.from_numpy(v) for k, v in cols.items()},
        compress=True,
        overwrite=True,
    )
    assert_verified(path)
    back = tf_table.read(str(path), hdu=1)
    for k, v in cols.items():
        col = back[k].combine_chunks()
        got = (
            col.flatten().to_numpy(zero_copy_only=False).reshape(v.shape)
            if v.ndim == 2
            else col.to_numpy(zero_copy_only=False)
        )
        _same(got, v, f"compressed table {k}")
    funpack = shutil.which("funpack")
    if funpack:
        out = tmp_path / "ct_unpacked.fits"
        subprocess.run([funpack, "-O", str(out), str(path)], check=True)
        check_table(out, 1, {k: v for k, v in cols.items() if v.ndim == 1})


def test_streaming_table_writer_and_mutations(tmp_path: Path) -> None:
    path = tmp_path / "w.fits"
    cols = {k: v for k, v in _columns(60).items() if k in ("J", "D", "E", "S")}
    with tf_table.writer(str(path), overwrite=True) as w:
        for s in (slice(0, 25), slice(25, 60)):
            w.write(
                {
                    k: (torch.from_numpy(v[s]) if v.dtype.kind != "U" else list(v[s]))
                    for k, v in cols.items()
                }
            )
    assert_verified(path)
    check_table(path, 1, cols)
    extra = {k: v[:10] for k, v in cols.items()}
    tf_table.append_rows(
        str(path),
        {
            k: (torch.from_numpy(v) if v.dtype.kind != "U" else list(v))
            for k, v in extra.items()
        },
    )
    assert_verified(path)
    tf_table.insert_column(str(path), "NEW", torch.arange(70, dtype=torch.int16))
    assert_verified(path)
    tf_table.delete_rows(str(path), (0, 5))
    assert_verified(path)
    want = {k: np.concatenate([cols[k], extra[k]])[5:] for k in cols}
    want["NEW"] = np.arange(70, dtype="int16")[5:]
    check_table(path, 1, want)


# --------------------------------------------------------------------------
# CLI writers
# --------------------------------------------------------------------------


def _cli(*args: str) -> None:
    r = subprocess.run(
        [sys.executable, "-m", "torchfits.cli", *args], capture_output=True, text=True
    )
    assert r.returncode == 0, r.stderr + r.stdout


@pytest.fixture
def source_image(tmp_path: Path) -> tuple[Path, np.ndarray]:
    path = tmp_path / "src.fits"
    data = RNG.integers(0, 3000, size=(64, 80)).astype("int16")
    fits.PrimaryHDU(data).writeto(path)
    return path, data


CLI_WRITERS: dict[str, Callable[[Path, Path], list[str]]] = {
    "compress_rice": lambda s, o: [
        "compress",
        "--algorithm",
        "RICE_1",
        str(s),
        "-o",
        str(o),
    ],
    "compress_gzip2": lambda s, o: [
        "compress",
        "--algorithm",
        "GZIP_2",
        str(s),
        "-o",
        str(o),
    ],
    "cutout": lambda s, o: ["cutout", str(s), "--box", "10,5,40,25", "-o", str(o)],
    "copy": lambda s, o: ["copy", str(s), str(o)],
}


@pytest.mark.parametrize("name", sorted(CLI_WRITERS))
def test_cli_written_files(
    tmp_path: Path, source_image: tuple[Path, np.ndarray], name: str
) -> None:
    src, data = source_image
    out = tmp_path / f"{name}.fits"
    _cli(*CLI_WRITERS[name](src, out))
    assert_verified(out)
    if name == "cutout":
        check_image(out, 0, data[5:25, 10:40])
    elif name.startswith("compress"):
        check_image(out, 1, data)
        back = tmp_path / f"{name}_dec.fits"
        _cli("decompress", str(out), "-o", str(back))
        assert_verified(back)
        check_image(back, 0, data)
    else:
        check_image(out, 0, data)


def test_cli_setkey_in_place(
    tmp_path: Path, source_image: tuple[Path, np.ndarray]
) -> None:
    src, data = source_image
    _cli("setkey", str(src), "-k", "OBJECT", "--value", "NGC 1234")
    _cli("setkey", str(src), "--checksum", "-e", "all")
    assert_verified(src)
    assert fits.getheader(src)["OBJECT"] == "NGC 1234"
    check_image(src, 0, data)
