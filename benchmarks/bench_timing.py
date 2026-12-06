"""Shared wall-clock timers with optional peak RSS / CUDA alloc samples."""

from __future__ import annotations

import gc
import os
import threading
import time
from typing import Any, Callable

import numpy as np

try:
    import psutil

    _PROC = psutil.Process()
except Exception:  # pragma: no cover - optional in minimal envs
    psutil = None  # type: ignore[assignment]
    _PROC = None


def _rss_mb() -> float | None:
    if _PROC is None:
        return None
    try:
        return float(_PROC.memory_info().rss) / (1024.0 * 1024.0)
    except Exception:
        return None


def _cuda_alloc_mb() -> float | None:
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        return float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
    except Exception:
        return None


def _cuda_reset() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        return


class _RssPeakSampler:
    """Background RSS peak tracker for the duration of a timed call."""

    def __init__(self, *, interval_s: float = 0.01) -> None:
        self._interval_s = interval_s
        self._stop = threading.Event()
        self._peak: float | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "_RssPeakSampler":
        self._peak = _rss_mb()
        self._stop.clear()
        if _PROC is None:
            return self
        self._thread = threading.Thread(
            target=self._run, name="bench-rss-sampler", daemon=True
        )
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        # Capture a final sample in case peak occurred after last tick.
        last = _rss_mb()
        if last is not None:
            self._peak = last if self._peak is None else max(self._peak, last)

    def _run(self) -> None:
        while not self._stop.wait(self._interval_s):
            sample = _rss_mb()
            if sample is None:
                continue
            self._peak = sample if self._peak is None else max(self._peak, sample)

    @property
    def peak_mb(self) -> float | None:
        return self._peak


def adaptive_settings() -> tuple[float, float, int] | None:
    """Return ``(ci_target, budget_s, max_runs)`` when adaptive timing is on.

    ``TORCHFITS_BENCH_CI_TARGET`` (relative 95 % CI half-width of the median,
    e.g. ``0.03``) turns it on: ``runs`` becomes a minimum and sampling goes on
    in interleaved rounds until every method's CI is narrower than the target,
    ``TORCHFITS_BENCH_CASE_BUDGET_S`` (default 2 s) of timed calls is spent, or
    ``TORCHFITS_BENCH_MAX_RUNS`` (default 200) rounds have run.
    ``bench_all.py --ci-target`` sets these for every domain it runs.
    """
    raw = os.environ.get("TORCHFITS_BENCH_CI_TARGET", "").strip()
    if not raw:
        return None
    try:
        target = float(raw)
        budget = float(os.environ.get("TORCHFITS_BENCH_CASE_BUDGET_S", "2") or 2)
        max_runs = int(os.environ.get("TORCHFITS_BENCH_MAX_RUNS", "200") or 200)
    except ValueError:
        return None
    if target <= 0:
        return None
    return target, budget, max_runs


def _keep_sampling(
    samples: dict[str, list[float]], done_runs: int, spent_s: float
) -> bool:
    settings = adaptive_settings()
    if settings is None:
        return False
    target, budget, max_runs = settings
    if done_runs >= max_runs or spent_s >= budget:
        return False
    from benchmarks.bench_stats import converged

    live = {k: v for k, v in samples.items() if v}
    return bool(live) and not converged(live, ci_target=target)


def _auto_sync_device(fn: Callable[[], Any]) -> str | None:
    """Best-effort device detection so GPU work is never timed un-synced."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return None


def time_median(
    fn: Callable[[], Any],
    *,
    runs: int,
    warmup: int,
    sync_device: str | None = "auto",
) -> tuple[float | None, float | None, float | None, str | None]:
    """Return (median_s, peak_rss_mb, peak_cuda_mb, error).

    ``sync_device='auto'`` (default) detects CUDA/MPS and synchronizes after
    every call; async GPU tails therefore cannot escape timing (M16).
    Under adaptive timing (:func:`adaptive_settings`) ``runs`` is a minimum.
    """
    if sync_device == "auto":
        sync_device = _auto_sync_device(fn)

    def _sync() -> None:
        if not sync_device:
            return
        try:
            import torch

            if sync_device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize()
            elif sync_device == "mps" and hasattr(torch, "mps"):
                torch.mps.synchronize()
        except Exception:
            return

    for _ in range(max(0, warmup)):
        try:
            _ = fn()
            _sync()
        except Exception as exc:
            return None, None, None, str(exc)

    times: list[float] = []
    done = 0
    while done < max(1, runs) or _keep_sampling({"fn": times}, done, sum(times)):
        done += 1
        gc.collect()
        _cuda_reset()
        # Time without RSS sampler — background sampling woke mid-CFITSIO and
        # invented 1–5% ranking flips. Peak RSS is probed once after timing.
        t0 = time.perf_counter()
        try:
            _ = fn()
            _sync()
        except Exception as exc:
            return None, None, None, str(exc)
        times.append(time.perf_counter() - t0)

    if not times:
        return None, None, None, "no_samples"

    peak_rss: float | None = None
    peak_cuda: float | None = None
    gc.collect()
    _cuda_reset()
    with _RssPeakSampler() as sampler:
        try:
            _ = fn()
            _sync()
        except Exception:
            pass
    peak_rss = sampler.peak_mb
    peak_cuda = _cuda_alloc_mb()
    return float(np.median(times)), peak_rss, peak_cuda, None


def time_medians_interleaved(
    methods: dict[str, Callable[[], Any]],
    *,
    runs: int,
    warmup: int,
    sync_device: str | None = "auto",
    samples_out: dict[str, list[float]] | None = None,
) -> dict[str, tuple[float | None, float | None, float | None, str | None]]:
    """Round-robin timing; returns name -> (median_s, peak_rss_mb, peak_cuda_mb, err).

    ``sync_device='auto'`` synchronizes CUDA/MPS after every call; the
    interleaving shuffle uses a fixed seed so runs are reproducible (M16).
    Under adaptive timing (:func:`adaptive_settings`) ``runs`` is a minimum.
    ``samples_out``, when given, receives every timed sample per method for
    callers that report a spread as well as the median.
    """
    if sync_device == "auto":
        sync_device = _auto_sync_device(lambda: None)
    rng = np.random.default_rng(20260101)

    def _sync() -> None:
        if not sync_device:
            return
        try:
            import torch

            if sync_device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize()
            elif sync_device == "mps" and hasattr(torch, "mps"):
                torch.mps.synchronize()
        except Exception:
            return

    names = list(methods.keys())
    samples: dict[str, list[float]] = {name: [] for name in names}
    rss_peaks: dict[str, list[float]] = {name: [] for name in names}
    cuda_peaks: dict[str, list[float]] = {name: [] for name in names}
    errors: dict[str, str | None] = {name: None for name in names}
    # Soft-skip peers that fail warmup; do not poison the whole interleaved set.
    for name in names:
        for _ in range(max(0, warmup)):
            try:
                methods[name]()
                _sync()
            except Exception as exc:
                errors[name] = str(exc)
                break

    gc.collect()
    done = 0
    while done < max(1, runs) or _keep_sampling(
        {n: samples[n] for n in names if errors[n] is None},
        done,
        sum(sum(v) for v in samples.values()),
    ):
        done += 1
        order = names[:]
        rng.shuffle(order)
        for name in order:
            if errors[name] is not None:
                continue
            _cuda_reset()
            try:
                t0 = time.perf_counter()
                methods[name]()
                _sync()
                samples[name].append(time.perf_counter() - t0)
            except Exception as exc:
                errors[name] = str(exc)

    # Untimed RSS/CUDA probe per method (same definition as time_median).
    for name in names:
        if errors[name] is not None or not samples[name]:
            continue
        gc.collect()
        _cuda_reset()
        with _RssPeakSampler() as sampler:
            try:
                methods[name]()
                _sync()
            except Exception:
                pass
        if sampler.peak_mb is not None:
            rss_peaks[name].append(sampler.peak_mb)
        cu = _cuda_alloc_mb()
        if cu is not None:
            cuda_peaks[name].append(cu)

    if samples_out is not None:
        samples_out.update({name: list(samples[name]) for name in names})
    out: dict[str, tuple[float | None, float | None, float | None, str | None]] = {}
    for name in names:
        if errors[name] is not None or not samples[name]:
            out[name] = (None, None, None, errors[name] or "no_samples")
        else:
            peak_rss = float(max(rss_peaks[name])) if rss_peaks[name] else None
            peak_cuda = float(max(cuda_peaks[name])) if cuda_peaks[name] else None
            out[name] = (float(np.median(samples[name])), peak_rss, peak_cuda, None)
    return out
