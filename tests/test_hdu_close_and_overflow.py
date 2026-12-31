"""Closed TensorHDU access, prefetch errors, and NAXIS overflow."""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import threading
from unittest import mock

import numpy as np
import pytest
import torch

import torchfits
from astropy.io import fits as afits
from torchfits._hdu.tensor_hdu import TensorHDU
from torchfits.data import remote as remote_mod
from torchfits_harness import subject_at_least
from torchfits_1x import IS_1X, module_1x, only_1x


def _extension_subprocess_env() -> dict[str, str]:
    """A fresh interpreter does not inherit this process's loaded libtorch.

    The extension links libc10 without an rpath. ``scripts/cibw_test.sh``
    exports the same directory for wheel tests; crash-isolation children
    need it too, or ``import torchfits._C`` dies before the code under test.
    """
    lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    env = os.environ.copy()
    key = (
        "DYLD_FALLBACK_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
    )
    prev = env.get(key, "")
    env[key] = lib if not prev else lib + os.pathsep + prev
    return env


def test_tensor_hdu_to_tensor_raises_after_close():
    handle = mock.Mock()
    hdu = TensorHDU(file_handle=handle, hdu_index=0)
    hdu.mark_closed()
    with pytest.raises(RuntimeError, match="closed"):
        hdu.to_tensor()
    handle.close.assert_not_called()


@contextlib.contextmanager
def _patched_cpp(side_effect=None):
    """Yield a mock standing in for ``torchfits._C``.

    ``import torchfits._C`` is what binds the extension as an attribute on the
    package, and ``mock.patch`` needs that attribute to exist -- in a process
    that never imported it, a bare ``mock.patch("torchfits._C")`` raises
    AttributeError before the test body runs.
    """
    module_1x("torchfits._C")

    with mock.patch("torchfits._C") as cpp:
        cpp.read_full.side_effect = (
            side_effect
            if side_effect is not None
            else (lambda *a, **k: torch.zeros(2, 2))
        )
        yield cpp


def test_a_read_after_close_never_reaches_cpp():
    """A refused read must not touch C++ at all, whoever closed the HDU."""
    handle = mock.Mock()
    hdu = TensorHDU(file_handle=handle, hdu_index=0)
    with _patched_cpp() as cpp:
        assert hdu.to_tensor().shape == (2, 2)
        assert cpp.read_full.call_count == 1
        closer = threading.Thread(target=hdu.mark_closed)
        closer.start()
        closer.join(10)
        with pytest.raises(RuntimeError, match="closed"):
            hdu.to_tensor()
        assert cpp.read_full.call_count == 1, (
            f"to_tensor reached C++ after mark_closed(): {cpp.read_full.call_args_list}"
        )
        handle.close.assert_not_called()


def test_close_while_another_thread_reads(tmp_path):
    """A close never spoils a read in flight, and is never missed after it.

    Each read opens the file for itself, so one that began before the close may
    end after it, with the right pixels. Once ``close()`` has returned, a read
    that begins is refused.
    """
    path = str(tmp_path / "closing.fits")
    pixels = np.arange(256 * 256, dtype=np.float32).reshape(256, 256)
    afits.writeto(path, pixels)
    expected = torch.from_numpy(pixels)
    errors: list[str] = []

    def reader(hdu, barrier, closed) -> None:
        barrier.wait(10)
        while True:
            began_after_close = closed.is_set()
            try:
                got = hdu.to_tensor()
            except RuntimeError as exc:
                if "closed" not in str(exc):
                    errors.append(f"unexpected refusal: {exc!r}")
                return
            except BaseException as exc:  # noqa: BLE001 — collected, asserted below
                errors.append(f"unexpected outcome: {exc!r}")
                return
            if not torch.equal(got, expected):
                errors.append("a read beside close() returned wrong pixels")
            if began_after_close:
                errors.append("a read that began after close() was served")
                return

    for _ in range(25):
        hdul = torchfits.open(path)
        barrier = threading.Barrier(3)
        closed = threading.Event()
        threads = [
            threading.Thread(target=reader, args=(hdul[0], barrier, closed))
            for _ in range(2)
        ]
        for t in threads:
            t.start()
        barrier.wait(10)
        hdul.close()
        closed.set()
        for t in threads:
            t.join(10)
            assert not t.is_alive(), "close/read race deadlocked"
    assert not errors, errors[:3]


def test_prefetch_error_surfaces_on_resolve(tmp_path, fits_http):
    """A failed background prefetch is re-raised by the next resolve.

    The failure is produced the way a user hits it: a prefetch whose download
    fails (the loopback server answers 404), then a resolve of the same URL.
    The resolve must raise that stored error, not silently start another
    download: no GET may reach the server after the prefetch reported its
    failure (the ``RuntimeWarning`` it emits once the error is stored).
    """
    import time
    import warnings

    server = fits_http({})
    server.fail["/missing.fits"] = 404
    url = server.url("missing.fits")
    cache = tmp_path / "cache"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        remote_mod.prefetch_urls([url], cache_dir=cache)
        deadline = time.monotonic() + 10
        while not any("prefetch failed" in str(w.message) for w in caught):
            assert time.monotonic() < deadline, "the prefetch never reported"
            time.sleep(0.01)
    fetched = len(server.gets())
    assert fetched >= 1

    with pytest.raises(OSError, match="404"):
        remote_mod.resolve_local_path(url, cache_dir=cache)
    assert len(server.gets()) == fetched, "resolve retried the download"


def test_mutation_barrier_does_not_clear_global_cache(tmp_path):
    """Editing one table invalidates that path only; other files stay cached."""
    import torchfits

    image = str(tmp_path / "a.fits")
    table = str(tmp_path / "b.fits")
    # Compressed, because 2.0 does not keep the pixels of a plain image.
    torchfits.write(image, torch.ones(4, 4), overwrite=True, compress=True)
    torchfits.write(table, {"X": torch.arange(3, dtype=torch.int32)}, overwrite=True)
    torchfits.clear_file_cache()
    for _ in range(1 if IS_1X else 2):  # 2.0 keeps what is read a second time
        torchfits.read(image, hdu=1, return_header=True, cache_capacity=8)
    assert torchfits.get_cache_performance()["cache_size"] == 1

    torchfits.table.append_rows(table, {"X": [7]}, hdu=1)
    assert torchfits.get_cache_performance()["cache_size"] == 1

    torchfits.read(image, hdu=1, return_header=True, cache_capacity=8)
    assert torchfits.get_cache_performance()["hits"] == 1


def test_tensor_hdu_data_after_close_raises_typed_error():
    """The .data property must report closure like to_tensor does (r6b)."""
    handle = mock.Mock()
    hdu = TensorHDU(file_handle=handle, hdu_index=0)
    _ = hdu.data
    hdu.mark_closed()
    with pytest.raises(RuntimeError, match="closed"):
        hdu.data
    # In-memory HDUs never had a handle: that stays a ValueError.
    inmem = TensorHDU(data=torch.zeros(2))
    with pytest.raises(ValueError, match="No file handle"):
        inmem.data


def test_tensor_hdu_reopens_revalidate_source_path():
    """to_tensor()/chunks() re-open source_path; the SSRF guard must run
    before CFITSIO sees the URL (r6b; cfitsio-http-ssrf re-validate-before-open)."""
    from torchfits.http_util import HttpBlockedError

    handle = mock.Mock()
    hdu = TensorHDU(
        data=None,
        header=None,
        file_handle=handle,
        hdu_index=0,
        source_path="http://127.0.0.1:1/x.fits",
    )
    # 2.0 takes only a local file here: "a URL is not a local file".
    with pytest.raises((HttpBlockedError, ValueError)):
        hdu.to_tensor()
    with pytest.raises((HttpBlockedError, ValueError)):
        list(hdu.chunks((2,)))
    handle.read_subset.assert_not_called()


def test_table_data_accessor_preserves_rank():
    from torchfits._hdu.table_hdu import TableDataAccessor, TableHDU

    col = torch.ones(5, 1)
    hdu = TableHDU({"COL": col})
    acc = TableDataAccessor(hdu)
    assert acc["COL"].shape == (5,)


def test_pathological_naxis_product_raises(tmp_path):
    """Absurd NAXISn values must fail before under-allocating a buffer.

    torchfits 1.3 stopped at its native NAXIS-product guard. 1.4.0 checks the
    declared data size against the file first and refuses the file as
    truncated (``TruncatedFITSError``, a ``RuntimeError`` too) before any
    allocation, so the guard is not reached for a file this short.
    """
    cards = [
        f"{'SIMPLE':<8}= {'T':>20}",
        f"{'BITPIX':<8}= {-32:>20}",
        f"{'NAXIS':<8}= {2:>20}",
        f"{'NAXIS1':<8}= {2**30:>20}",
        f"{'NAXIS2':<8}= {2**30:>20}",
        "END",
    ]
    hdr = "".join(c.ljust(80) for c in cards).encode("ascii")
    hdr += b" " * ((2880 - (len(hdr) % 2880)) % 2880)
    path = tmp_path / "overflow.fits"
    path.write_bytes(hdr)
    if subject_at_least("1.4.0"):
        with pytest.raises(torchfits.TruncatedFITSError, match="truncated") as exc:
            torchfits.read_tensor(str(path), hdu=0)
        assert isinstance(exc.value, RuntimeError)
        return
    with pytest.raises(RuntimeError, match="NAXIS product overflow"):
        torchfits.read_tensor(str(path), hdu=0)


def test_hostile_naxis_subset_reader_never_crashes(tmp_path):
    """A 2D image whose NAXIS1*NAXIS2 byte count wraps size_t arithmetic in
    the mmap length must not segfault the interpreter on the first cutout
    (r9b-02). NAXIS1=6148914691236517205, NAXIS2=3, BITPIX=8 gives exactly
    SIZE_MAX pixels, so `map_len = nbytes + page_offset` wrapped to a few
    KB and the copy read past the mapping."""
    cards = [
        f"{'SIMPLE':<8}= {'T':>20}",
        f"{'BITPIX':<8}= {8:>20}",
        f"{'NAXIS':<8}= {2:>20}",
        f"{'NAXIS1':<8}= {6148914691236517205:>20}",
        f"{'NAXIS2':<8}= {3:>20}",
        "END",
    ]
    hdr = "".join(c.ljust(80) for c in cards).encode("ascii")
    hdr += b" " * ((2880 - (len(hdr) % 2880)) % 2880)
    path = tmp_path / "hostile_naxis.fits"
    path.write_bytes(hdr + bytes(range(256)) * 11)

    code = (
        "import torch\n"
        "import numpy as np, sys\n"
        "import torchfits\n"
        "try:\n"
        "    reader = torchfits.open_subset_reader(sys.argv[1], hdu=0)\n"
        "    out = reader(0, 0, 4, 3)\n"
        "except Exception as exc:\n"
        "    print('RAISED', type(exc).__name__)\n"
        "else:\n"
        "    print('OK', tuple(np.asarray(out).shape))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code, str(path)],
        capture_output=True,
        timeout=120,
        env=_extension_subprocess_env(),
    )
    assert proc.returncode == 0, (
        f"subset reader crashed the interpreter (rc={proc.returncode}): "
        f"{proc.stderr.decode(errors='replace')[-400:]}"
    )
    assert b"RAISED" in proc.stdout or b"OK" in proc.stdout


@only_1x
def test_fitsfile_handle_thread_safe_reads_and_close(tmp_path):
    """One FITSFile handle shared across Python threads must return each
    requested HDU's data — not whatever HDU the racing CHDU cursor landed on
    — and close() must not free the handle mid-read (r9b-03). Runs in a
    subprocess so a use-after-free cannot take down the test session."""
    path = tmp_path / "three_hdu.fits"
    afits.HDUList(
        [
            afits.PrimaryHDU(data=np.zeros((8, 8), np.float32)),
            afits.ImageHDU(data=np.ones((8, 8), np.float32)),
            afits.ImageHDU(data=np.full((8, 8), 2.0, np.float32)),
        ]
    ).writeto(path)
    code = (
        "import torch\n"
        "import numpy as np, threading, sys\n"
        "from torchfits import _cpp\n"
        "fh = _cpp.open_fits_file(sys.argv[1], 'r')\n"
        "barrier = threading.Barrier(3)\n"
        "errs = []\n"
        "def worker(h):\n"
        "    barrier.wait()\n"
        "    for _ in range(500):\n"
        "        try:\n"
        "            t = np.asarray(_cpp.read_full(fh, h, True))\n"
        "        except Exception as exc:\n"
        "            errs.append(f'hdu {h}: {type(exc).__name__}: {exc}')\n"
        "            return\n"
        "        if t.shape != (8, 8) or abs(float(t.mean()) - h) > 1e-6:\n"
        "            errs.append(f'hdu {h}: mean {float(t.mean())} shape {t.shape}')\n"
        "            return\n"
        "ts = [threading.Thread(target=worker, args=(h,)) for h in (0, 1, 2)]\n"
        "for t in ts: t.start()\n"
        "for t in ts: t.join()\n"
        "fh2 = _cpp.open_fits_file(sys.argv[1], 'r')\n"
        "def closer():\n"
        "    for _ in range(200):\n"
        "        try: _cpp.read_full(fh2, 0, True)\n"
        "        except RuntimeError: pass\n"
        "ct = threading.Thread(target=closer)\n"
        "ct.start()\n"
        "fh2.close()\n"
        "ct.join()\n"
        "print('ANOMALIES', len(errs))\n"
        "for e in errs[:5]: print(' ', e)\n"
        "raise SystemExit(1 if errs else 0)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code, str(path)],
        capture_output=True,
        timeout=180,
        env=_extension_subprocess_env(),
    )
    assert proc.returncode == 0, (
        f"concurrent handle use raced (rc={proc.returncode}): "
        f"{proc.stdout.decode(errors='replace')[-400:]}"
        f"{proc.stderr.decode(errors='replace')[-400:]}"
    )
