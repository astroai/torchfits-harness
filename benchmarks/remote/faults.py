"""Fault matrix for the torchfits remote path (plan RC-7).

Each scenario arms one fault rule on the HTTP server, runs one torchfits
operation (``fetch`` into the cache, or ``read`` to a tensor), then repeats
it once the way a user would retry, and checks the invariant RC-7 asks for:
never a corrupt or partial cache entry — every attempt either returns the
exact bytes/values or raises a typed error, and any file at its final cache
path is byte-identical to the source -- or, for torchfits' byte-range cache
of partial reads (a sparse file plus an index of the ranges it holds),
every range the index claims is.

``run_matrix`` returns one row per scenario and operation; ``bench-remote
--faults`` prints it, and ``tests/test_remote_lane.py`` asserts the
invariant.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.remote.httpserver import ctl


@dataclass(frozen=True)
class Scenario:
    name: str
    faults: tuple[dict[str, Any], ...]
    expect: str  # what RC-7 wants: "retry" (succeed by itself) or "error"
    env: tuple[tuple[str, str], ...] = ()


SCENARIOS: tuple[Scenario, ...] = (
    Scenario("503 once", ({"kind": "status", "status": 503, "times": 1},), "retry"),
    Scenario(
        "429 once, Retry-After 0.2",
        ({"kind": "status", "status": 429, "retry_after": 0.2, "times": 1},),
        "retry",
    ),
    Scenario("500 always", ({"kind": "status", "status": 500, "times": -1},), "error"),
    Scenario(
        "truncated body once",
        ({"kind": "truncate", "after_bytes": 1 << 20, "times": 1},),
        "retry",
    ),
    Scenario(
        "connection reset once",
        ({"kind": "reset", "after_bytes": 1 << 20, "times": 1},),
        "retry",
    ),
    Scenario(
        "truncated, then Range ignored",
        (
            {"kind": "truncate", "after_bytes": 1 << 20, "times": 1},
            {"kind": "ignore_range", "on": "range", "times": -1},
        ),
        "retry",
    ),
    Scenario(
        "stall past the timeout once",
        ({"kind": "stall", "stall_s": 3.0, "times": 1},),
        "retry",
        (("TORCHFITS_HTTP_TIMEOUT", "1"),),
    ),
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _attempt(op: str, url: str, cache: Path, src: Path) -> tuple[str, str]:
    """('ok'|'error'|'WRONG', detail)."""
    from benchmarks.remote import tf_adapter as tfa

    try:
        if op == "fetch":
            out = Path(tfa.fetch(url, cache))
            if _sha(out) != _sha(src):
                return "WRONG", f"returned {out.name} differs from the source"
            return "ok", ""
        got = tfa.read(url, 0)
        from astropy.io import fits

        want = fits.getdata(src, 0)
        if not np.array_equal(np.asarray(got), want):
            return "WRONG", "tensor differs from the source"
        return "ok", ""
    except Exception as exc:  # the type is the finding
        return "error", f"{type(exc).__module__}.{type(exc).__name__}: {str(exc)[:90]}"


# torchfits' byte-range cache (partial remote reads, RC-5) keeps one sparse
# data file per remote file and version, ``<digest>-<version>[-<nonce>].fits``,
# plus an index ``<digest>.json`` listing the byte ranges it holds. The data
# file is *meant* to differ from the source outside those ranges (holes).
_RANGE_DATA = re.compile(r"^[0-9a-f]{32}-[0-9a-f]{12}(-[0-9a-f]{16})?\.fits$")


def _range_index(path: Path) -> dict[str, Any] | None:
    """The parsed range-cache index at *path*, or None if it is not one."""
    if not re.fullmatch(r"[0-9a-f]{32}\.json", path.name):
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict) or not isinstance(raw.get("data"), str):
        return None
    if not isinstance(raw.get("ranges"), list):
        return None
    return raw


def _bad_range_entry(index: Path, raw: dict[str, Any], src: bytes) -> str | None:
    """Why the range-cache entry *index* describes is corrupt, or None.

    Valid: the index's size is the source's and every range it claims holds
    exactly the source's bytes. The rest of the sparse file (holes, bytes
    nothing claims) is never read, so it does not count.
    """
    data = index.parent / raw["data"]
    if not data.is_file():
        return None  # an index without its file is a miss, not an entry
    if raw.get("size") != len(src):
        return f"{data.name} (index size {raw.get('size')} != {len(src)})"
    if data.stat().st_size != len(src):
        return f"{data.name} (file size {data.stat().st_size} != {len(src)})"
    with data.open("rb") as fh:
        for item in raw["ranges"]:
            start, end = int(item[0]), int(item[1])
            if not 0 <= start < end <= len(src):
                return f"{data.name} (claims [{start}, {end}) outside the file)"
            fh.seek(start)
            if fh.read(end - start) != src[start:end]:
                return f"{data.name} (bytes [{start}, {end}) differ from the source)"
    return None


def _corrupt_entries(cache: Path, src: Path) -> list[str]:
    """Cache entries that would serve bytes differing from the source.

    Whole-file entries (anything that looks final: not .partial/.lock/.meta/
    .tmp) must equal the source byte for byte. A byte-range cache entry is a
    sparse data file plus its JSON index: it is corrupt only when a range
    the index claims differs from the source (see :func:`_bad_range_entry`).
    """
    bad: list[str] = []
    if not cache.exists():
        return bad
    body = src.read_bytes()
    want = hashlib.sha256(body).hexdigest()
    sparse: set[Path] = set()
    for p in cache.rglob("*.json"):
        raw = _range_index(p) if p.is_file() else None
        if raw is None:
            continue
        sparse.add(p.parent / raw["data"])
        why = _bad_range_entry(p, raw, body)
        if why is not None:
            bad.append(why)
    for p in cache.rglob("*"):
        if not p.is_file() or p.name.startswith("."):
            continue
        if any(s in p.name for s in (".partial", ".lock", ".meta", ".tmp")):
            continue
        if p in sparse or _RANGE_DATA.match(p.name):
            # A range-cache data file: checked through its index above; one
            # no index names is unreferenced bytes no reader ever trusts.
            continue
        if p.suffix in (".fits", ".fz", ".gz") and _sha(p) != want:
            bad.append(p.name)
    return bad


def run_matrix(
    http_base: str,
    data_dir: Path,
    rel: str,
    work: Path,
    ops: tuple[str, ...] = ("fetch", "read"),
) -> list[dict[str, Any]]:
    from benchmarks.remote import tf_adapter as tfa

    src = data_dir / rel
    url = f"{http_base}/{rel}"
    rows = []
    saved = {k: os.environ.get(k) for s in SCENARIOS for k, _ in s.env}
    try:
        for sc in SCENARIOS:
            for op in ops:
                cache = work / f"cache-{abs(hash((sc.name, op)))}"
                shutil.rmtree(cache, ignore_errors=True)
                cache.mkdir(parents=True)
                tfa.use_cache_dir(cache)
                tfa.clear(None)
                for k, v in sc.env:
                    os.environ[k] = v
                ctl(http_base, "faults", list(sc.faults))
                ctl(http_base, "reset", {})
                t0 = time.perf_counter()
                first, detail1 = _attempt(op, url, cache, src)
                dt = time.perf_counter() - t0
                corrupt1 = _corrupt_entries(cache, src)
                second, detail2 = _attempt(op, url, cache, src)
                corrupt2 = _corrupt_entries(cache, src)
                ctl(http_base, "faults", None, method="DELETE")
                for k, _ in sc.env:
                    if saved[k] is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = saved[k]  # type: ignore[assignment]
                stats = ctl(http_base, "stats")
                rows.append(
                    {
                        "scenario": sc.name,
                        "operation": op,
                        "rc7_wants": sc.expect,
                        "first": first,
                        "first_detail": detail1,
                        "first_s": round(dt, 3),
                        "retry": second,
                        "retry_detail": detail2,
                        "requests": stats["requests"],
                        "corrupt_entries": ", ".join(corrupt1 + corrupt2),
                        "invariant_ok": "WRONG" not in (first, second)
                        and not (corrupt1 or corrupt2),
                        "meets_rc7": (first == "ok") == (sc.expect == "retry")
                        and "WRONG" not in (first, second)
                        and not (corrupt1 or corrupt2),
                    }
                )
                shutil.rmtree(cache, ignore_errors=True)
    finally:
        try:
            ctl(http_base, "faults", None, method="DELETE")
        except Exception:
            pass
    return rows


def render(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| scenario | op | RC-7 wants | first attempt | user retry | requests | corrupt entry | meets RC-7 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        first = r["first"] + (f" ({r['first_detail']})" if r["first_detail"] else "")
        lines.append(
            f"| {r['scenario']} | {r['operation']} | {r['rc7_wants']} | {first} | "
            f"{r['retry']} | {r['requests']} | {r['corrupt_entries'] or 'none'} | "
            f"{'yes' if r['meets_rc7'] else 'no'} |"
        )
    return "\n".join(lines)
