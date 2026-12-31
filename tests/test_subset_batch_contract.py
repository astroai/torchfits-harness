"""Guards for the HTTP-subset fallback and batch-info contracts (round 2).

Three findings, all reachable from public API:

* **R2-025** -- the r4a-08 "malformed cards must trigger the full-file
  fallback, never leak raw ``KeyError``/``ValueError``" rule was enforced only
  for *prior* HDUs (``_data_nbytes``). The **matched** HDU read ``BITPIX``,
  ``NAXIS1`` and ``NAXIS2`` bare, so the very same hostile header shapes that
  ``test_subset_http_parity`` pins for position 1 escaped as ``KeyError`` /
  ``ValueError`` -- bypassing the ``(HttpRangeUnsupported,
  HttpRangeNotSatisfied)`` catch in both ``read_subset`` and
  ``SubsetReader`` and denying the caller the CFITSIO fallback.
* **R2-026** -- ``read_batch_info`` used ``os.path.exists(path)``, so every
  CFITSIO extended-syntax spelling (``file.fits[1]``, ``[0]``, ``[1:2]``)
  counted as missing while ``read``/``read_batch`` succeeded on the exact same
  string. ``cfitsio_base_path`` documents the opposite rule ("Existence
  checks must use the base file, not the filter") and seven other call sites
  in the repo follow it.
* **R2-027** -- ``SubsetReader.read_subset`` cleared ``_http_url`` /
  ``_http_meta`` *before* constructing the replacement ``cpp.SubsetReader``,
  the one step that can fail. One failed fallback left the reader with
  ``_reader is None`` and no remote URL: every later call raised
  ``AttributeError: 'NoneType' object has no attribute 'read'`` instead of the
  real error, and the HTTP route it could still have retried was gone for good.
"""

from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest
from astropy.io import fits as afits

import torchfits
from fits_http import allow_loopback, isolate_caches
from torchfits import http_util
from torchfits._io_engine import batch as batch_mod
from torchfits._io_engine.paths import cfitsio_base_path
from torchfits_harness import subject_at_least
from torchfits_1x import module_1x

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _header_block(cards: list[str]) -> bytes:
    out = b"".join(c.ljust(80)[:80].encode("latin-1") for c in cards)
    out += b"END".ljust(80)
    return out.ljust(2880, b" ")


def _write_image(tmp_path, data, name="img.fits", **cards) -> str:
    path = str(tmp_path / name)
    hdu = afits.PrimaryHDU(np.asarray(data))
    for key, value in cards.items():
        hdu.header[key] = value
    hdu.writeto(path, overwrite=True)
    return path


# Hostile headers: exactly the two shapes test_subset_http_parity pins for a
# *prior* HDU, plus the missing/garbage variants of the third matched-HDU card.
_HOSTILE_HEADERS = {
    "missing_bitpix": _header_block(
        [
            "SIMPLE  =                    T",
            "NAXIS   =                    2",
            "NAXIS1  =                    4",
            "NAXIS2  =                    4",
        ]
    ),
    "garbage_bitpix": _header_block(
        [
            "SIMPLE  =                    T",
            "BITPIX  = not-a-number       ",
            "NAXIS   =                    2",
            "NAXIS1  =                    4",
            "NAXIS2  =                    4",
        ]
    ),
    "garbage_naxis1": _header_block(
        [
            "SIMPLE  =                    T",
            "BITPIX  =                   16",
            "NAXIS   =                    2",
            "NAXIS1  = garbage-not-an-int  ",
            "NAXIS2  =                    4",
        ]
    ),
    "missing_naxis2": _header_block(
        [
            "SIMPLE  =                    T",
            "BITPIX  =                   16",
            "NAXIS   =                    2",
            "NAXIS1  =                    4",
        ]
    ),
}


# The image HDU sitting *after* whatever is being walked past, so a prior-HDU
# test has something to land on when the walk is refused.
_PRIOR_HDU_TARGET = (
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


# ---------------------------------------------------------------------------
# R2-025 -- matched-HDU malformed cards
#
# torchfits 1.3 refused these headers in ``_io_engine.http_subset`` (raising
# its private ``HttpRangeUnsupported``); 1.4.0 replaced that module with the
# partial-read planner. Either way the public contract is the same and is
# what is pinned here: a header the Range path cannot size sends the read to
# the whole-file path (``torchfits.data.remote.resolve_local_path``) instead
# of leaking ``KeyError``/``ValueError`` or guessing offsets. The whole-file
# path is pointed at a distinct local file so the answer shows which route
# served it.
# ---------------------------------------------------------------------------


@pytest.fixture
def serve(fits_http):
    """Serve *payload* over loopback HTTP; return its URL.

    ``serve.server`` is the server, so a test can check that the Range path
    looked at the file before the whole-file path took over.
    """

    def start(payload: bytes) -> str:
        start.server = fits_http({"/remote.fits": payload})
        return start.server.url("remote.fits")

    return start


@pytest.fixture
def full_file_fallback(monkeypatch, tmp_path):
    """Route the whole-file path to a local two-HDU file; record its calls."""
    path = str(tmp_path / "fallback.fits")
    afits.HDUList(
        [
            afits.PrimaryHDU(np.arange(16, dtype=np.float32).reshape(4, 4)),
            afits.ImageHDU(np.arange(16, dtype=np.float32).reshape(4, 4) + 100),
        ]
    ).writeto(path, overwrite=True)
    calls: list[str] = []

    def resolve(url, *args, **kwargs):
        calls.append(url)
        return path

    monkeypatch.setattr("torchfits.data.remote.resolve_local_path", resolve)
    return calls


@pytest.mark.parametrize("shape", sorted(_HOSTILE_HEADERS))
def test_read_subset_http_matched_hdu_never_leaks_key_error(
    serve, full_file_fallback, shape
):
    """A malformed *matched* HDU is a Range-unsuitable file, not a KeyError."""
    url = serve(_HOSTILE_HEADERS[shape])
    out = torchfits.read_subset(url, 0, 0, 0, 2, 2)
    assert full_file_fallback == [url]
    assert serve.server.gets()[0][2] is not None  # the Range walk came first
    assert out.flatten().tolist() == [0.0, 1.0, 4.0, 5.0]


@pytest.mark.parametrize("shape", sorted(_HOSTILE_HEADERS))
def test_prior_hdu_malformed_cards_still_typed(serve, full_file_fallback, shape):
    url = serve(_HOSTILE_HEADERS[shape] + _PRIOR_HDU_TARGET)
    out = torchfits.read_subset(url, 1, 0, 0, 2, 2)
    assert full_file_fallback == [url]
    assert serve.server.gets()[0][2] is not None  # the Range walk came first
    assert out.flatten().tolist() == [100.0, 101.0, 104.0, 105.0]


def test_prior_hdu_unsupported_bitpix_stops_the_walk(serve, full_file_fallback):
    """A well-formed but unreadable BITPIX must stop the HDU walk, not be sized.

    ``_HOSTILE_HEADERS`` covers *malformed* cards (missing, garbage). BITPIX=28
    is neither: ``int()`` accepts it, so only an explicit BITPIX check stands
    between the walk and a guessed 4-byte element size, which would land the
    read on the wrong bytes of the next HDU. R2-055.
    """
    unsupported = _header_block(
        [
            "XTENSION= 'IMAGE   '           ",
            "BITPIX  =                   28",
            "NAXIS   =                    2",
            "NAXIS1  =                    2",
            "NAXIS2  =                    2",
        ]
    )
    url = serve(unsupported + _PRIOR_HDU_TARGET)
    out = torchfits.read_subset(url, 1, 0, 0, 2, 2)
    assert full_file_fallback == [url]
    assert serve.server.gets()[0][2] is not None  # the Range walk came first
    assert out.flatten().tolist() == [100.0, 101.0, 104.0, 105.0]


@pytest.mark.parametrize("shape", sorted(_HOSTILE_HEADERS))
def test_public_read_subset_reaches_full_file_fallback(
    serve, full_file_fallback, shape
):
    """The caller must get CFITSIO's answer, not a bare KeyError/ValueError."""
    url = serve(_HOSTILE_HEADERS[shape])
    out = torchfits.read_subset(url, 0, 1, 1, 3, 3)
    assert out.shape == (2, 2)
    assert out.flatten().tolist() == [5.0, 6.0, 9.0, 10.0]


@pytest.mark.parametrize("shape", sorted(_HOSTILE_HEADERS))
def test_open_subset_reader_reaches_full_file_fallback(
    serve, full_file_fallback, shape
):
    url = serve(_HOSTILE_HEADERS[shape])
    with torchfits.open_subset_reader(url, hdu=0) as reader:
        assert reader.shape == (4, 4)
        assert reader.read_subset(0, 0, 2, 2).shape == (2, 2)
    assert full_file_fallback == [url]
    assert serve.server.gets()[0][2] is not None  # the Range walk came first


def test_unsupported_bitpix_message_survives_the_wrap(serve):
    """An unsupported-but-well-formed BITPIX keeps its own diagnostic.

    Without a substitute whole-file path the read downloads the file and the
    local reader refuses it: the error must still name the BITPIX value.
    """
    bad = _header_block(
        [
            "SIMPLE  =                    T",
            "BITPIX  =                   28",
            "NAXIS   =                    2",
            "NAXIS1  =                    4",
            "NAXIS2  =                    4",
        ]
    )
    url = serve(bad)
    with pytest.raises(Exception, match="BITPIX") as excinfo:  # noqa: PT011
        torchfits.read_subset(url, 0, 0, 0, 2, 2)
    assert not isinstance(excinfo.value, (KeyError, AttributeError))


# ---------------------------------------------------------------------------
# R2-026 -- read_batch_info and CFITSIO extended-syntax paths
# ---------------------------------------------------------------------------


@pytest.fixture
def mef(tmp_path):
    path = str(tmp_path / "mef.fits")
    afits.HDUList(
        [
            afits.PrimaryHDU(np.zeros((4, 4), dtype=np.float32)),
            afits.ImageHDU(
                np.arange(16, dtype=np.float32).reshape(4, 4) + 7, name="SCI"
            ),
        ]
    ).writeto(path, overwrite=True)
    return path


@pytest.mark.parametrize("filter_suffix", ["", "[0]", "[1]", "[1:2]"])
def test_batch_info_counts_filter_spellings_that_read_succeeds_on(mef, filter_suffix):
    """existing_files must agree with the reader for the same string."""
    spelling = mef + filter_suffix
    info = torchfits.read_batch_info([spelling])
    assert info["num_files"] == 1
    assert info["existing_files"] == 1
    # The count is not optimistic: the same spelling really does read.
    assert len(torchfits.read_batch([spelling], hdu=0)) == 1


@pytest.mark.skipif(
    not subject_at_least("1.4.2"), reason="1.4.2 refuses a section from pixel 0"
)
def test_image_section_from_pixel_zero_is_refused(mef):
    """FITS counts pixels from 1, and a section that begins at 0 is an error."""
    with pytest.raises(RuntimeError, match="first pixel of an image section is 1"):
        torchfits.read_batch([mef + "[0:2]"], hdu=0)


def test_batch_info_keeps_counting_absent_files(tmp_path, mef):
    missing = str(tmp_path / "nope.fits")
    assert torchfits.read_batch_info([missing])["existing_files"] == 0
    assert torchfits.read_batch_info([missing + "[1]"])["existing_files"] == 0


def test_batch_info_ignores_a_bracket_directory(tmp_path):
    """``/tmp/[data]/f.fits`` is not a filter (cfitsio_base_path's rule)."""
    d = tmp_path / "[data]"
    d.mkdir()
    path = _write_image(d, np.zeros((2, 2), dtype=np.float32), name="f.fits")
    # R2-054: this line used to be ``assert not cfitsio_base_path(path).endswith(...)
    # or True``, which is unconditionally true and so asserted nothing at all
    # while reading like the rule check. The count below cannot stand in for
    # it either: a bracket-blind helper returns ``.../`` for this path, and that
    # directory does exist, so ``existing_files`` still came back 1. Pin the
    # helper directly, in both directions -- a bracket directory is not a
    # filter, and a real trailing filter on that same path is.
    assert cfitsio_base_path(path) == path
    assert cfitsio_base_path(path + "[1]") == path
    assert torchfits.read_batch_info([path])["existing_files"] == 1


def test_batch_info_still_excludes_network_urls(monkeypatch):
    """Network URLs are never counted as existing files.

    Plain http:// is served by CFITSIO's own driver on every build. https://
    needs a libcurl-enabled build (the PyPI 1.3.3 wheels have none): there
    torchfits refuses TLS URLs up front with its documented actionable
    ValueError, which is the other acceptable outcome for an https list.
    """
    has_curl_support = module_1x("torchfits._io_engine.paths").has_curl_support

    monkeypatch.setattr(http_util, "is_internal_url", lambda _u: False)
    monkeypatch.setattr(http_util, "_resolve_public_addrs", lambda _u: ("127.0.0.1",))
    info = torchfits.read_batch_info(
        ["http://example.test/a.fits", "http://x/b.fits[1]"]
    )
    assert info == {"num_files": 2, "existing_files": 0}

    tls = ["https://example.test/a.fits", "https://x/b.fits[1]"]
    if has_curl_support():
        assert torchfits.read_batch_info(tls) == {"num_files": 2, "existing_files": 0}
    else:
        with pytest.raises(ValueError, match="libcurl"):
            torchfits.read_batch_info(tls)


def test_batch_info_counts_the_base_file_not_the_filter(tmp_path, monkeypatch):
    """Direct unit pin on the helper actually used."""
    real = str(tmp_path / "f.fits")
    afits.PrimaryHDU(np.zeros((2, 2), dtype=np.float32)).writeto(real, overwrite=True)
    original = batch_mod.os.path.exists
    seen: list[str] = []

    def spy(p):
        seen.append(p)
        return original(p)

    monkeypatch.setattr(batch_mod.os.path, "exists", spy)
    torchfits.read_batch_info([real + "[1]"])
    assert seen == [real], seen


# ---------------------------------------------------------------------------
# R2-027 -- a failed SubsetReader fallback must not brick the reader
# ---------------------------------------------------------------------------


class _DegradingHandler(BaseHTTPRequestHandler):
    """Serves a real FITS over Range, then degrades on demand."""

    body: bytes = b""
    serve_ranges = True
    full_body_is_garbage = False

    def log_message(self, format: str, *args) -> None:  # noqa: A002, A003
        return

    def _send_validators(self) -> None:
        # torchfits 1.4 reads a URL through Range requests only when it has
        # a validator to check cached ranges against; without one the reader
        # downloads the file at open and never meets the degraded server.
        self.send_header("ETag", '"degrading-v1"')
        self.send_header("Last-Modified", "Wed, 01 Jan 2025 00:00:00 GMT")

    def do_GET(self) -> None:  # noqa: N802
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            if not type(self).serve_ranges:
                self.send_error(416, "Range Not Satisfiable")
                return
            start_s, end_s = rng.split("=", 1)[1].split("-", 1)
            start = int(start_s) if start_s else 0
            end = min(int(end_s), len(type(self).body) - 1)
            chunk = type(self).body[start : end + 1]
            self.send_response(206)
            self.send_header(
                "Content-Range", f"bytes {start}-{end}/{len(type(self).body)}"
            )
            self._send_validators()
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)
            return
        payload = (
            b"<html>gateway error</html>"
            if type(self).full_body_is_garbage
            else type(self).body
        )
        self.send_response(200)
        self.send_header("Accept-Ranges", "bytes")
        self._send_validators()
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


N = 1024
FAR = 900


def _window(x: int, y: int) -> list[float]:
    """The 2x2 cutout at (x, y) of the ``arange`` image the server holds."""
    return [float(r * N + c) for r in (y, y + 1) for c in (x, x + 1)]


@pytest.fixture
def degrading_server(tmp_path, monkeypatch):
    # 4 MiB, and cutouts at row FAR: the reader's first header fetch reads
    # ahead (64 KiB in 1.4), so a cutout near the top would already be cached
    # and never meet the degraded server.
    data = np.arange(N * N, dtype=np.float32).reshape(N, N)
    path = _write_image(tmp_path, data, name="big.fits")

    class Handler(_DegradingHandler):
        pass

    Handler.body = open(path, "rb").read()
    Handler.serve_ranges = True
    Handler.full_body_is_garbage = False

    allow_loopback(monkeypatch)
    isolate_caches(monkeypatch, tmp_path)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/data.fits"
    try:
        yield url, Handler
    finally:
        server.shutdown()
        server.server_close()


def test_failed_fallback_keeps_serving_the_same_real_error(degrading_server):
    """Attempts 2 and 3 must not degrade into a None-handle AttributeError."""
    url, Handler = degrading_server
    reader = torchfits.open_subset_reader(url, hdu=0)
    assert reader.shape == (N, N)
    Handler.serve_ranges = False
    Handler.full_body_is_garbage = True

    errors = []
    for _ in range(3):
        with pytest.raises(Exception) as excinfo:  # noqa: PT011
            reader.read_subset(0, FAR, 2, FAR + 2)
        errors.append((type(excinfo.value), str(excinfo.value)))
    assert not any(name == "AttributeError" for name, _ in errors), errors
    assert len({msg for _, msg in errors}) == 1, errors
    reader.close()


def test_failed_fallback_keeps_the_remote_route_usable(degrading_server):
    """Recovery after a transient failure must work through HTTP again."""
    url, Handler = degrading_server
    reader = torchfits.open_subset_reader(url, hdu=0)
    Handler.serve_ranges = False
    Handler.full_body_is_garbage = True
    with pytest.raises(Exception):  # noqa: PT011
        reader.read_subset(0, FAR, 2, FAR + 2)

    Handler.serve_ranges = True
    Handler.full_body_is_garbage = False
    out = reader.read_subset(0, FAR, 2, FAR + 2)
    assert out.shape == (2, 2)
    assert out.flatten().tolist() == _window(0, FAR)
    reader.close()


def test_failed_fallback_leaves_the_reader_closable_and_sized(degrading_server):
    url, Handler = degrading_server
    reader = torchfits.open_subset_reader(url, hdu=0)
    Handler.serve_ranges = False
    Handler.full_body_is_garbage = True
    with pytest.raises(Exception):  # noqa: PT011
        reader.read_subset(0, FAR, 2, FAR + 2)
    assert reader.shape == (N, N)
    assert reader.hdu == 0
    reader.close()  # must not raise


@pytest.mark.skipif(
    subject_at_least("1.4.0"),
    reason="torchfits 1.3.x only: its HTTP SubsetReader swapped in a full "
    "download when a server began answering 416. In 1.4.0 a reader (or a "
    "read_subset) of a URL whose headers are already in the range cache "
    "raises HttpRangeNotSatisfied naming the URL instead; a server that "
    "refuses Range from the first request is still downloaded whole",
)
def test_successful_fallback_still_swaps_in_the_local_reader(
    monkeypatch, tmp_path, degrading_server
):
    """The recovery path itself keeps working: a 416 with a good full body."""
    url, Handler = degrading_server
    reader = torchfits.open_subset_reader(url, hdu=0)
    Handler.serve_ranges = False  # forces the full-file route
    out = reader.read_subset(0, FAR, 2, FAR + 2)
    assert out.shape == (2, 2)
    assert out.flatten().tolist() == _window(0, FAR)
    # Second call now goes through the local CFITSIO reader, not HTTP.
    assert reader.read_subset(1, FAR + 1, 3, FAR + 3).flatten().tolist() == (
        _window(1, FAR + 1)
    )
    reader.close()
