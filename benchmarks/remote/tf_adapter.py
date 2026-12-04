"""The torchfits arm of the remote lane: one thin, feature-detected adapter.

Every remote case calls torchfits through this module only, so pointing the
lane at a new torchfits API is a change here, not in the cases. Each function
uses the newest API the installed subject has and falls back to what exists
today; when neither exists it raises ``SkipArm`` with the plan item that will
add it.

=================  =========================================  ====================
function           today (1.3.x)                              when it lands
=================  =========================================  ====================
``fetch``          ``data.resolve_local_path(url, cache_dir)``  ``torchfits.stage``
``fetch_many``     ``data.remote.prefetch_urls`` + resolve     ``torchfits.stage``
``stage_dir``      SKIPPED                                     ``torchfits.stage`` (RC-6)
``read`` etc.      ``torchfits.read(url)`` (CFITSIO driver)    same call (RC-5 partial reads)
``s3://`` URLs     SKIPPED                                     object-store source (RC-1)
``cache_stats``    ``cache.get_cache_stats()`` (in-process)    + remote hits/bytes (RC-8)
=================  =========================================  ====================

The SSRF guard refuses loopback URLs; ``allow_loopback`` lets 127.0.0.1 (the
lane's own servers) through in the benchmark process only: with torchfits'
documented ``TORCHFITS_ALLOW_PRIVATE_HOSTS=1`` opt-in from 1.4.0 on, by
substituting two ``http_util`` functions on 1.3.x, which has no opt-in.
"""

from __future__ import annotations

import inspect
import os
import shutil
from pathlib import Path
from typing import Any, Sequence

from benchmarks.ab_cases import SkipArm

_PATCHED = False


def tf() -> Any:
    import torchfits

    allow_loopback()
    return torchfits


def allow_loopback() -> None:
    """Let the SSRF guard accept http://127.0.0.1 (the lane's servers) only."""
    global _PATCHED
    if _PATCHED:
        return
    try:
        from torchfits import http_util
    except ImportError:
        return
    from torchfits_harness import subject_at_least

    if subject_at_least("1.4.0"):
        os.environ["TORCHFITS_ALLOW_PRIVATE_HOSTS"] = "1"
        _PATCHED = True
        return
    orig = getattr(http_util, "_resolve_public_addrs", None)
    if orig is not None:

        def _resolve(url: str) -> tuple[str, ...]:
            from urllib.parse import urlsplit

            host = urlsplit(str(url).lstrip("!").strip()).hostname
            if host in ("127.0.0.1", "localhost"):
                return ("127.0.0.1",)
            return orig(url)

        http_util._resolve_public_addrs = _resolve
    if hasattr(http_util, "is_internal_url"):
        orig_internal = http_util.is_internal_url

        def _internal(url: str) -> bool:
            from urllib.parse import urlsplit

            if urlsplit(str(url)).hostname in ("127.0.0.1", "localhost"):
                return False
            return bool(orig_internal(url))

        http_util.is_internal_url = _internal
    _PATCHED = True


# --------------------------------------------------------------------------
# Feature detection
# --------------------------------------------------------------------------


def has_stage() -> bool:
    return callable(getattr(tf(), "stage", None))


def supports_s3() -> bool:
    """True once torchfits treats ``s3://`` as a remote source (RC-1)."""
    if os.environ.get("TFH_TORCHFITS_S3", "").strip() == "0":
        return False
    try:
        from torchfits.data.remote import is_remote_url
    except ImportError:
        return False
    try:
        return bool(is_remote_url("s3://bucket/key.fits"))
    except Exception:
        return False


def require_source(url: str) -> None:
    if url.startswith("s3://") and not supports_s3():
        raise SkipArm(
            "torchfits has no s3:// object-store source yet; "
            "the arm runs once torchfits.data.remote accepts s3:// URLs"
        )


def has_partial_reads() -> bool:
    """True when http(s) reads fetch only the byte ranges they need (RC-5)."""
    try:
        import importlib

        importlib.import_module("torchfits._io_engine.remote_partial")
    except ImportError:
        return False
    return True


def api_summary() -> dict[str, Any]:
    t = tf()
    return {
        "torchfits": getattr(t, "__version__", "?"),
        "stage": has_stage(),
        "s3": supports_s3(),
        "partial_remote_reads": has_partial_reads(),
    }


# --------------------------------------------------------------------------
# Cache control
# --------------------------------------------------------------------------


def use_cache_dir(cache: Path) -> None:
    """Point every torchfits disk cache of this process at *cache*."""
    os.environ["TORCHFITS_CACHE_DIR"] = str(cache)
    os.environ["TORCHFITS_REMOTE_CACHE"] = str(cache / "remote")


def clear(cache: Path | None) -> None:
    """Cold state: no in-process caches, no disk cache entries under *cache*."""
    t = tf()
    try:
        t.cache.clear_cache(disk=False)
    except Exception:
        pass
    try:  # the per-path "already verified" memo of the remote cache
        from torchfits.data import remote as _remote

        memo = getattr(_remote, "_verified_cache_files", None)
        if isinstance(memo, dict):
            memo.clear()
    except Exception:
        pass
    if cache is not None and cache.exists():
        shutil.rmtree(cache, ignore_errors=True)


def cache_stats() -> dict[str, float]:
    """Numeric remote-cache counters the subject exposes (RC-8), else {}."""
    try:
        stats = tf().cache.get_cache_stats()
    except Exception:
        return {}
    out: dict[str, float] = {}
    for k, v in (stats or {}).items():
        if isinstance(v, (int, float)) and any(
            w in k for w in ("remote", "fetch", "hit", "miss", "bytes")
        ):
            out[f"tf_{k}"] = float(v)
    return out


# --------------------------------------------------------------------------
# Operations
# --------------------------------------------------------------------------


def _stage(sources: Any, to: Path, workers: int | None = None) -> Any:
    fn = tf().stage
    kw: dict[str, Any] = {}
    params = inspect.signature(fn).parameters
    if "to" in params:
        kw["to"] = str(to)
    if workers is not None and "workers" in params:
        kw["workers"] = workers
    if "to" in kw:
        return fn(sources, **kw)
    return fn(sources, str(to), **kw)


def fetch(url: str, cache: Path) -> str:
    """Make one remote file local (through the torchfits cache); its path."""
    require_source(url)
    if has_stage():
        out = _stage([url], cache)
        return str(out[0]) if isinstance(out, (list, tuple)) else str(out)
    from torchfits.data import resolve_local_path

    return resolve_local_path(url, cache_dir=cache)


def fetch_many(
    urls: Sequence[str], cache: Path, workers: int | None = None
) -> list[str]:
    """Make many remote files local, concurrently where torchfits can.

    ``workers=None`` keeps torchfits' own default concurrency, so the case
    measures what a user gets without tuning.
    """
    require_source(urls[0])
    if has_stage():
        out = _stage(list(urls), cache, workers)
        return [str(p) for p in out] if isinstance(out, (list, tuple)) else []
    from torchfits.data import remote

    remote.prefetch_urls(urls, cache_dir=cache)
    return [remote.resolve_local_path(u, cache_dir=cache) for u in urls]


def stage_dir(src: Path, dest: Path) -> Any:
    """Stage a filesystem directory ($PROJECT -> $SLURM_TMPDIR)."""
    if not has_stage():
        raise SkipArm("torchfits.stage is not in this subject yet")
    return _stage(str(src), dest)


def read(url: str, hdu: int = 0) -> Any:
    require_source(url)
    return tf().read(url, hdu=hdu)


def read_header(url: str, hdu: int = 0) -> Any:
    require_source(url)
    return tf().read_header(url, hdu)


def cutout(url: str, hdu: int, box: Sequence[int]) -> Any:
    require_source(url)
    x1, y1, x2, y2 = box
    return tf().read_subset(url, hdu, x1, y1, x2, y2)


def read_table(
    url: str,
    hdu: int = 1,
    *,
    columns: list[str] | None = None,
    rows: Sequence[int] | None = None,
    where: str | None = None,
) -> Any:
    require_source(url)
    t = tf()
    if where is not None:
        return t.table.read_torch(url, hdu=hdu, columns=columns, where=where)
    kw: dict[str, Any] = {"mode": "table", "use_cache": False}
    if columns is not None:
        kw["columns"] = columns
    if rows is not None:
        kw["start_row"], kw["num_rows"] = rows
    return t.read(url, hdu=hdu, **kw)


def image_dataset(urls: Sequence[str], cache: Path) -> Any:
    require_source(urls[0])
    tf()
    from torchfits.data import FitsImageDataset

    kw: dict[str, Any] = {}
    if takes_kwarg(FitsImageDataset, "return_label"):
        # Items are the image alone, like every comparator arm's dataset;
        # torchfits' historical default pairs each with a label 0 tensor.
        kw["return_label"] = False
    return FitsImageDataset(list(urls), hdu=0, cache_dir=cache, **kw)


def takes_kwarg(cls: type, name: str) -> bool:
    """Whether *cls*(...) accepts keyword *name* in any ``__init__`` of its MRO.

    ``inspect.signature(cls)`` shows only the first ``__init__``: a subclass
    that forwards ``**kwargs`` (``FitsImageDataset``) hides its parent's
    keywords.
    """
    return any(
        name in inspect.signature(k.__dict__["__init__"]).parameters
        for k in cls.__mro__
        if "__init__" in k.__dict__ and k is not object
    )
