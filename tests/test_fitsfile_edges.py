"""Image/file engine edges: cross-path read agreement, snapshot semantics,
and zero-pixel boundaries of whole reads, cutouts and open files.

Every assertion here pins observable behavior a plausible engine bug would
violate: silent cross-path disagreement on decoded pixels, cross-generation
byte mixing after an out-of-band file replacement, or off-by-one shapes on
empty windows.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torchfits  # noqa: E402
from astropy.io import fits as afits  # noqa: E402
from torchfits_1x import IS_1X, module_1x  # noqa: E402


def _assert_bits_equal(got: np.ndarray, want: np.ndarray, label: str) -> None:
    """Exact 32-bit pattern comparison, with NaN payloads normalized.

    NaN payload bits are not preserved by every codec; everything else
    (including the sign of zero and the sign of infinity) must match bit
    for bit.
    """
    got = np.asarray(got)
    want = np.asarray(want)
    assert got.shape == want.shape, f"{label}: shape {got.shape} != {want.shape}"
    g = np.asarray(got, dtype=np.float32).copy().view(np.uint32)
    w = np.asarray(want, dtype=np.float32).copy().view(np.uint32)
    nan_g = np.isnan(got)
    nan_w = np.isnan(want)
    assert np.array_equal(nan_g, nan_w), (
        f"{label}: NaN placement differs: {got.ravel().tolist()} vs {want.ravel().tolist()}"
    )
    g[nan_g] = np.uint32(0x7FC00000)
    w[nan_w] = np.uint32(0x7FC00000)
    assert np.array_equal(g, w), (
        f"{label}: bit pattern differs: {got.ravel().tolist()} vs {want.ravel().tolist()}"
    )


def _write_compressed_float(path, arr, algorithm):
    data = torch.from_numpy(arr.astype(np.float32))
    torchfits.write(str(path), data, overwrite=True, compress=algorithm)


def _open_read(path, hdu):
    with torchfits.open(str(path)) as hdul:
        return np.asarray(hdul[hdu].to_tensor())


def _reader_cutout(path, hdu, box):
    with torchfits.open_subset_reader(str(path), hdu=hdu) as reader:
        return np.asarray(reader(*box))


def _image_read_paths(path, hdu, width, height):
    """Every way to the pixels of one image, by name."""
    path = str(path)
    box = (0, 0, width, height)
    paths = {
        "read": lambda: np.asarray(torchfits.read(path, hdu=hdu)),
        "read mmap": lambda: np.asarray(torchfits.read(path, hdu=hdu, mmap=True)),
        "read_tensor": lambda: np.asarray(torchfits.read_tensor(path, hdu=hdu)),
        "open": lambda: _open_read(path, hdu),
        "read_subset": lambda: np.asarray(torchfits.read_subset(path, hdu, *box)),
        "open_subset_reader": lambda: _reader_cutout(path, hdu, box),
    }
    if IS_1X:
        cpp = module_1x("torchfits._cpp")
        paths |= {
            "_cpp.read_full": lambda: np.asarray(cpp.read_full(path, hdu, True)),
            "_cpp.SubsetReader": lambda: np.asarray(
                cpp.SubsetReader(path, hdu).read(*box)
            ),
            "_cpp.FITSFile": lambda: np.asarray(
                cpp.open_fits_file(path, "r").read_subset(hdu, *box)
            ),
        }
    return paths


@pytest.mark.parametrize("algorithm", ["GZIP_1", "RICE_1"])
def test_compressed_float_specials_match_astropy_everywhere(tmp_path, algorithm):
    """-0.0 / +-Inf / NaN must survive every image read path of a compressed
    float HDU exactly as astropy reads them (r9b-01). NaN as the CFITSIO nulval
    turns Inf and -0.0 into undefined values (fnan); float storage must be read
    without a nulval on every path."""
    path = tmp_path / f"comp_float_{algorithm}.fits"
    arr = np.array(
        [[-0.0, np.inf, -np.inf, np.nan, np.float32(1e-45), 1.0, 2.5, -1.25, 3.0]],
    )
    _write_compressed_float(path, arr, algorithm)
    truth = np.asarray(afits.getdata(str(path), 1), dtype=np.float32)
    for name, fn in _image_read_paths(path, 1, 9, 1).items():
        _assert_bits_equal(fn(), truth, f"{name} [{algorithm}]")


def test_all_image_paths_agree_on_blank_promotion(tmp_path):
    """BLANK on BITPIX=16 promotes to float32 with NaN at the undefined
    pixels. The codes themselves are exact in float32."""
    path = tmp_path / "blank_i16.fits"
    raw = np.array([[1, 2, -32768, 4], [5, -32768, 7, 8]], dtype=np.int16)
    hdu = afits.ImageHDU(data=raw)
    hdu.header["BLANK"] = -32768
    afits.HDUList([afits.PrimaryHDU(), hdu]).writeto(path)

    want = np.array([[1, 2, np.nan, 4], [5, np.nan, 7, 8]], dtype=np.float32)
    for name, fn in _image_read_paths(path, 1, 4, 2).items():
        got = fn()
        assert got.dtype == np.float32, f"{name}: dtype {got.dtype} != float32"
        _assert_bits_equal(got, want, name)


def test_unsigned_short_convention_stays_uint16_everywhere(tmp_path):
    """BZERO=32768 integer storage reads as uint16 on every image path."""
    path = tmp_path / "u16.fits"
    want = np.array([[0, 1, 32767, 32768], [40000, 65535, 7, 8]], dtype=np.uint16)
    hdu = afits.ImageHDU(data=(want.astype(np.int32) - 32768).astype(np.int16))
    hdu.header["BSCALE"] = 1
    hdu.header["BZERO"] = 32768
    afits.HDUList([afits.PrimaryHDU(), hdu]).writeto(path)

    for name, fn in _image_read_paths(path, 1, 4, 2).items():
        got = fn()
        assert got.dtype == np.uint16, f"{name}: dtype {got.dtype} != uint16"
        assert np.array_equal(got, want), f"{name}: {got.ravel().tolist()}"


def test_handle_read_returns_open_time_snapshot_after_replace(tmp_path):
    """A persistent FITSFile handle must return the pixels of the file
    generation it opened (open-time snapshot semantics, as documented for
    SubsetReader in _io_engine/http_subset.py), never bytes from a file that
    replaced the path after open (r9b-04)."""
    _cpp = module_1x("torchfits._cpp")
    path = tmp_path / "snap.fits"
    afits.PrimaryHDU(data=np.ones((100, 100), dtype=np.int16)).writeto(path)
    fh = _cpp.open_fits_file(str(path), "r")
    try:
        new_path = tmp_path / "snap_new.fits"
        afits.PrimaryHDU(data=np.full((200, 200), 7, dtype=np.int16)).writeto(new_path)
        os.replace(new_path, path)  # new inode at the same path
        got = np.asarray(_cpp.read_full(fh, 0, True))
    finally:
        fh.close()
    assert got.shape == (100, 100)
    assert got.dtype == np.int16
    assert np.all(got == 1), (
        f"read after out-of-band replacement returned foreign pixels: "
        f"unique values {np.unique(got).tolist()}"
    )


def test_open_file_never_returns_foreign_pixels_after_replace(tmp_path):
    """The public side of r9b-04: an open file whose path was replaced gives
    the pixels that it was opened on, or an error, and never a mix."""
    path = tmp_path / "snap.fits"
    afits.PrimaryHDU(data=np.ones((100, 100), dtype=np.int16)).writeto(path)
    with torchfits.open(str(path)) as hdul:
        new_path = tmp_path / "snap_new.fits"
        afits.PrimaryHDU(data=np.full((200, 200), 7, dtype=np.int16)).writeto(new_path)
        os.replace(new_path, path)
        try:
            got = np.asarray(hdul[0].to_tensor())
        except (OSError, RuntimeError):
            return
    assert got.shape == (100, 100)
    assert np.all(got == 1), np.unique(got).tolist()


def test_subset_reader_refuses_replaced_file_bytes(tmp_path):
    """A SubsetReader must never serve pixels from a file that replaced the
    path after it was opened (r9b-04).

    The original generation here is truncated, so its pixels cannot be read
    at all. 1.3 opened it (the lazy mmap failed and fell back) and the honest
    outcome was a typed error on the first read; since the torchfits RC the
    declared data extent is checked at open, so the constructor refuses it.
    Either way the replacement's bytes (all 7) must never come back.
    """
    path = tmp_path / "sub_snap.fits"
    afits.PrimaryHDU(data=np.ones((100, 100), dtype=np.int16)).writeto(path)
    with open(path, "rb+") as fh:
        fh.truncate(2880)  # header only: no pixels of this generation exist
    try:
        reader = torchfits.open_subset_reader(str(path), hdu=0)
    except RuntimeError as exc:
        assert "truncated" in str(exc)
        return
    try:
        new_path = tmp_path / "sub_snap_new.fits"
        afits.PrimaryHDU(data=np.full((200, 200), 7, dtype=np.int16)).writeto(new_path)
        os.replace(new_path, path)
        # Model an observed replacement (the shared meta validated the change).
        torchfits.cache.clear_cache()
        with pytest.raises(RuntimeError):
            reader(0, 0, 4, 4)
    finally:
        reader.close()


def test_subset_reader_keeps_open_time_snapshot_after_replace(tmp_path):
    """The complete-file side of r9b-04: a reader opened on an intact file
    keeps returning that generation's pixels after the path is replaced."""
    path = tmp_path / "sub_snap_ok.fits"
    afits.PrimaryHDU(data=np.ones((100, 100), dtype=np.int16)).writeto(path)
    reader = torchfits.open_subset_reader(str(path), hdu=0)
    try:
        new_path = tmp_path / "sub_snap_ok_new.fits"
        afits.PrimaryHDU(data=np.full((200, 200), 7, dtype=np.int16)).writeto(new_path)
        os.replace(new_path, path)
        torchfits.cache.clear_cache()
        got = np.asarray(reader(0, 0, 4, 4))
    finally:
        reader.close()
    assert got.shape == (4, 4)
    assert np.all(got == 1), got


def test_zero_pixel_image_and_empty_box_shapes(tmp_path):
    """Zero-width images and degenerate windows keep their non-degenerate
    extent instead of collapsing to (0, 0) or crashing (r9b zero-edge pin)."""
    path = tmp_path / "zero_pix.fits"
    afits.HDUList(
        [afits.PrimaryHDU(), afits.ImageHDU(data=np.zeros((5, 0), np.float32))]
    ).writeto(path)
    for name, fn in _image_read_paths(path, 1, 3, 5).items():
        assert fn().shape == (5, 0), name

    empty_primary = tmp_path / "empty_primary.fits"
    afits.PrimaryHDU().writeto(empty_primary)
    for mmap in (False, True):
        got = torchfits.read(str(empty_primary), hdu=0, mmap=mmap)
        assert tuple(got.shape) == (0,)


def test_table_hdu_through_image_readers_raises(tmp_path):
    """Image readers on a table HDU must fail loudly, never return the table's
    raw bytes as an image (r9b edge pin)."""
    path = tmp_path / "table_hdu.fits"
    cols = [afits.Column(name="A", format="J", array=np.arange(5))]
    afits.HDUList([afits.PrimaryHDU(), afits.BinTableHDU.from_columns(cols)]).writeto(
        path
    )
    with pytest.raises(RuntimeError):
        torchfits.read_tensor(str(path), hdu=1)
    with pytest.raises(RuntimeError):
        torchfits.read_subset(str(path), 1, 0, 0, 2, 2)
    with pytest.raises(RuntimeError):
        _reader_cutout(path, 1, (0, 0, 2, 2))


def test_table_hdu_through_the_binding_raises(tmp_path):
    cpp = module_1x("torchfits._cpp")
    path = str(tmp_path / "table_hdu.fits")
    cols = [afits.Column(name="A", format="J", array=np.arange(5))]
    afits.BinTableHDU.from_columns(cols).writeto(path)
    with pytest.raises(RuntimeError):
        cpp.read_full(path, 1, True)
    with pytest.raises(RuntimeError):
        cpp.SubsetReader(path, 1)
