"""Subset vs HTTP Range cutout parity, incl. the blank-nulval BLANK rule.

Same file via the local subset reader and via HTTP Range reads of a loopback
server must agree bitwise (r4a-07), scaled/BLANK/unsigned-convention images
included: torchfits 1.3 refused those on the Range path so CFITSIO applied
the blank-nulval rules, 1.4 reads them partially through the same local
reader. The header walk happens once per open (r4a-03) and malformed prior
HDUs fall back cleanly (r4a-08).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from astropy.io import fits as afits

import torchfits


@pytest.fixture
def serve(fits_http):
    """Serve *payload* over loopback HTTP; return its URL (``serve.server``)."""

    def start(payload: bytes, name: str = "remote.fits") -> str:
        start.server = fits_http({f"/{name}": payload})
        return start.server.url(name)

    return start


def _write_image(tmp_path, data, name="img.fits", **cards) -> str:
    path = str(tmp_path / name)
    hdu = afits.PrimaryHDU(np.asarray(data))
    for key, value in cards.items():
        hdu.header[key] = value
    hdu.writeto(path, overwrite=True)
    return path


# (x1, y1, x2, y2): interior, band, zero-width, zero-height, clamped overhang,
# inverted x, y overhang past NAXIS2.
WINDOWS = [
    (0, 0, 6, 4),
    (1, 1, 5, 3),
    (3, 0, 3, 4),
    (0, 2, 6, 2),
    (-2, -2, 8, 6),
    (5, 1, 2, 4),
    (0, 0, 6, 10),
    (-3, 0, -1, 5),
    (8, 0, 11, 3),
]


@pytest.mark.parametrize(
    "dtype",
    [np.uint8, np.int16, np.int32, np.int64, np.float32, np.float64],
)
def test_range_cutout_matches_local_subset_bitwise(tmp_path, serve, dtype):
    """Raw unscaled 2D images: Range cutout == local subset, bitwise (r4a-07).

    Every window gets the same answer -- the same tensor or the same
    exception type -- from the URL as from the local file.
    """
    data = np.arange(4 * 6, dtype=dtype).reshape(4, 6)
    if np.issubdtype(dtype, np.floating):
        data = (data * 0.5).astype(dtype)
    path = _write_image(tmp_path, data)
    url = serve(open(path, "rb").read())

    for x1, y1, x2, y2 in WINDOWS:
        _assert_same_answer(path, url, (x1, y1, x2, y2), dtype)


def _assert_same_answer(path, url, window, label) -> None:
    def cut(target):
        try:
            return torchfits.read_subset(target, 0, *window)
        except Exception as exc:  # noqa: BLE001 - compared below
            return exc

    local, remote = cut(path), cut(url)
    if isinstance(local, Exception):
        assert isinstance(remote, type(local)), (label, window, local, remote)
        return
    assert not isinstance(remote, Exception), (label, window, remote)
    assert local.dtype == remote.dtype, (label, window)
    assert local.shape == remote.shape, (label, window)
    # equal_nan: a BLANK pixel is NaN on both sides.
    assert torch.equal(local.isnan(), remote.isnan()), (label, window)
    assert torch.equal(local.nan_to_num(0), remote.nan_to_num(0)), (label, window)


def test_blank_subset_is_nan_float_and_matches_full_read(tmp_path):
    """blank-nulval: BLANK (even with identity BSCALE/BZERO) promotes the
    image to the scaled-float path and nulval=NaN applies on read_subset."""
    data = np.arange(4 * 6, dtype=np.int16).reshape(4, 6)
    data[0, 0] = -32768
    data[2, 3] = -32768
    data[3, 5] = -32768
    path = _write_image(tmp_path, data, BLANK=-32768)

    full = torchfits.read(path, hdu=0)
    sub = torchfits.read_subset(path, 0, 1, 1, 5, 4)
    assert sub.dtype == torch.float32
    np.testing.assert_array_equal(sub.numpy(), full.numpy()[1:4, 1:5])
    assert np.isnan(sub.numpy()).sum() == 1  # only (2,3) falls in the window
    assert np.isnan(full.numpy()[0, 0]) and np.isnan(full.numpy()[3, 5])


def test_range_cutouts_keep_scaled_blank_and_unsigned_conventions(tmp_path, serve):
    """BLANK, BSCALE/BZERO and the unsigned conventions give the local
    reader's dtype and values (NaN for BLANK) over HTTP too (r4a-07).

    torchfits 1.3 met this by refusing such images on the Range path (the
    full-file fallback then applied the conventions); 1.4.0 reads them
    partially. Either way a remote cutout must equal the local one.
    """
    cases = {
        "blank": (np.arange(8, dtype=np.int16).reshape(2, 4), {"BLANK": 3}),
        "bscale": (np.arange(8, dtype=np.int16).reshape(2, 4), {"BSCALE": 2.0}),
        "bzero": (np.arange(8, dtype=np.int16).reshape(2, 4), {"BZERO": 0.5}),
        "uint16": (np.arange(8, dtype=np.uint16).reshape(2, 4), {}),
        "int8": (np.arange(8, dtype=np.int8).reshape(2, 4), {}),
    }
    for name, (data, cards) in cases.items():
        path = _write_image(tmp_path, data, name=f"{name}.fits", **cards)
        url = serve(open(path, "rb").read(), name=f"{name}.fits")
        for window in [(0, 0, 2, 2), (1, 0, 4, 2), (0, 1, 4, 2)]:
            _assert_same_answer(path, url, window, name)
    # The BLANK pixel really is a null in the remote answer.
    blank_url = serve(open(tmp_path / "blank.fits", "rb").read(), name="b2.fits")
    assert torch.isnan(torchfits.read_subset(blank_url, 0, 3, 0, 4, 1)).all()


@pytest.fixture
def revalidate_every_use(monkeypatch):
    """No warm-entry grace period: a header walk would show as a request."""
    monkeypatch.setenv("TORCHFITS_RANGE_CACHE_TTL", "0")


def test_public_read_subset_walks_headers_once(tmp_path, serve, revalidate_every_use):
    """One public cutout = one HDU header walk (r4a-03; was open-walk +
    per-cutout walk)."""
    data = np.arange(4 * 6, dtype=np.int16).reshape(4, 6)
    path = _write_image(tmp_path, data)
    url = serve(open(path, "rb").read())

    cut = torchfits.read_subset(url, 0, 0, 0, 2, 2)
    assert cut.shape == (2, 2)
    assert len(serve.server.gets()) == 1, serve.server.gets()


def test_open_subset_reader_walks_headers_once_for_many_cutouts(
    tmp_path, serve, revalidate_every_use
):
    """A persistent reader walks once at open and never again per cutout
    (r4a-03; was one walk per cutout on top of the open walk)."""
    data = np.arange(4 * 6, dtype=np.float32).reshape(4, 6)
    path = _write_image(tmp_path, data)
    url = serve(open(path, "rb").read())

    with torchfits.open_subset_reader(url, hdu=0) as reader:
        for window in [(0, 0, 2, 2), (1, 1, 4, 3), (2, 0, 6, 4)]:
            cut = reader.read_subset(*window)
            x1, y1, x2, y2 = window
            assert torch.equal(cut, torchfits.read_subset(path, 0, x1, y1, x2, y2))
    assert len(serve.server.gets()) == 1, serve.server.gets()


def _header_block(cards: list[str]) -> bytes:
    out = b"".join(card.ljust(80)[:80].encode("latin-1") for card in cards)
    out += b"END".ljust(80)
    return out.ljust(2880, b" ")


@pytest.mark.parametrize("malformed", ["missing_bitpix", "garbage_naxis1"])
def test_malformed_prior_hdu_falls_back_not_raw_error(
    tmp_path, monkeypatch, serve, malformed
):
    """Hostile/truncated cards in a prior HDU must send the read to the
    full-file path, never leak KeyError/ValueError (r4a-08). The full-file
    path is pointed at a local file so the answer shows the route taken."""
    if malformed == "missing_bitpix":
        bad = _header_block(
            [
                "SIMPLE  =                    T",
                "NAXIS   =                    2",
                "NAXIS1  =                    4",
                "NAXIS2  =                    4",
            ]
        )
    else:
        bad = _header_block(
            [
                "SIMPLE  =                    T",
                "BITPIX  =                   16",
                "NAXIS   =                    2",
                "NAXIS1  = garbage-not-an-int  ",
                "NAXIS2  =                    4",
            ]
        )
    target = (
        _header_block(
            [
                "XTENSION= 'IMAGE   '           ",
                "BITPIX  =                   16",
                "NAXIS   =                    2",
                "NAXIS1  =                    2",
                "NAXIS2  =                    2",
            ]
        )
        + (np.zeros((2, 2), dtype=">i2")).tobytes()
    )
    url = serve(bad + target)
    fallback = str(tmp_path / "fallback.fits")
    afits.HDUList(
        [afits.PrimaryHDU(), afits.ImageHDU(np.full((2, 2), 7, dtype=np.int16))]
    ).writeto(fallback)
    calls: list[str] = []

    def resolve(u, *args, **kwargs):
        calls.append(u)
        return fallback

    monkeypatch.setattr("torchfits.data.remote.resolve_local_path", resolve)
    out = torchfits.read_subset(url, 1, 0, 0, 2, 2)
    assert calls == [url]
    assert out.flatten().tolist() == [7, 7, 7, 7]
