"""A-18 registry race pin (r4c-01): HDUList deregistration must use cache_lock.

``HDUList.close`` used to read-modify-write ``caches._open_hdulist_registry``
without the registry lock, so a close racing an open (or an invalidation) could
lose the concurrent registration or resurrect a closed handle (lost update).
Every registry access must now happen under ``caches.cache_lock``, and a list
must go on hearing of changes whatever else opens and closes its file.
"""

from __future__ import annotations

import gc
import os
import threading

import numpy as np
import torch
from astropy.io import fits

import torchfits
from torchfits._io_engine import caches
from torchfits._io_engine.hdu_api import open_hdulist


class _TrackingRegistry(dict):
    """dict proxy recording accesses made outside ``caches.cache_lock``.

    A *snapshot* access (``get`` / ``items``) followed by a write is where the
    pre-fix close() lost concurrent updates.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.unlocked: list[str] = []

    def _check(self, op: str) -> None:
        if caches.cache_lock._is_owned():
            return
        self.unlocked.append(op)

    def get(self, key, default=None):
        value = super().get(key, default)
        self._check("get")
        return value

    def items(self):
        value = list(super().items())
        self._check("items")
        return value

    def pop(self, key, *default):
        self._check("pop")
        return super().pop(key, *default)

    def setdefault(self, key, default=None):
        self._check("setdefault")
        return super().setdefault(key, default)

    def __setitem__(self, key, value):
        self._check("__setitem__")
        super().__setitem__(key, value)

    def __getitem__(self, key):
        self._check("__getitem__")
        return super().__getitem__(key)


def _write_mef(path: str) -> None:
    img = fits.ImageHDU(np.zeros((4, 4), dtype=np.float32))
    fits.HDUList([fits.PrimaryHDU(), img]).writeto(path, overwrite=True)


def test_registry_access_is_serialized_under_cache_lock(monkeypatch, tmp_path):
    """Concurrent open/close/invalidate must never touch the registry unlocked."""
    path = str(tmp_path / "race.fits")
    _write_mef(path)
    real = os.path.realpath(path)

    tracking = _TrackingRegistry()
    monkeypatch.setattr(caches, "_open_hdulist_registry", tracking)

    errors: list[BaseException] = []

    def open_close() -> None:
        try:
            for _ in range(10):
                hdul = open_hdulist(path)
                hdul.close()
        except BaseException as exc:  # noqa: BLE001 — surfaced via errors below
            errors.append(exc)

    def churn() -> None:
        try:
            for _ in range(10):
                caches.invalidate_path_caches(path)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=open_close) for _ in range(4)] + [
        threading.Thread(target=churn) for _ in range(2)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"concurrent registry churn failed: {errors[:3]}"
    assert tracking.unlocked == [], (
        f"registry accessed outside cache_lock: {tracking.unlocked[:5]}"
    )
    # End state: every handle is closed, so nothing may remain registered.
    with caches.cache_lock:
        gc.collect()
        alive = [ref for ref in tracking.get(real, []) if ref() is not None]
        assert alive == []
    # The file is still perfectly usable afterwards.
    data = torchfits.read(path, hdu=1)
    assert data.numel() == 16


def test_lists_that_open_and_close_leave_the_others_following_the_file(tmp_path):
    """A list that others were opened and closed beside still hears of a change.

    A close that lost another list's entry (or brought back a closed one) left
    that list reading the file as it was before a mutation.
    """
    path = str(tmp_path / "followed.fits")
    torchfits.table.write(
        path, {"A": torch.arange(6, dtype=torch.int32)}, overwrite=True
    )
    errors: list[BaseException] = []

    def churn() -> None:
        try:
            for _ in range(20):
                torchfits.open(path).close()
        except BaseException as exc:  # noqa: BLE001 — surfaced via errors below
            errors.append(exc)

    threads = [threading.Thread(target=churn) for _ in range(4)]
    with torchfits.open(path) as before:
        for t in threads:
            t.start()
        with torchfits.open(path) as during:
            for t in threads:
                t.join()
            assert not errors, f"concurrent open/close failed: {errors[:3]}"
            for hdul in (before, during):
                assert hdul[1]["A"].tolist() == [0, 1, 2, 3, 4, 5]

            torchfits.table.update_rows(path, {"A": [7, 8]}, slice(0, 2), hdu=1)
            for hdul in (before, during):
                assert hdul[1]["A"].tolist() == [7, 8, 2, 3, 4, 5]
            torchfits.table.append_rows(path, {"A": [9]}, hdu=1)
            for hdul in (before, during):
                assert hdul[1]["A"].tolist() == [7, 8, 2, 3, 4, 5, 9]
