"""The remote lane: case registry shape and the RC-7 integrity invariant.

The registry checks run without a subject. The fault-matrix test drives the
installed torchfits through every fault scenario in
``benchmarks/remote/faults.py`` against an in-process HTTP server and asserts
the invariant the remote path must keep: an attempt either returns the
exact data or raises, and no file at a final cache path is ever corrupt or
partial. Whether a fault is *retried* (rather than surfaced) is reported by
``bench-remote --faults``, not asserted here, until RC-7 lands.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.ab_cases import CASES, registry, suite_cases  # noqa: E402
from benchmarks.remote.cases import REMOTE_CASES  # noqa: E402


@pytest.mark.independent
def test_remote_suite_is_separate_and_complete() -> None:
    ids = [c.case_id for c in registry()]
    assert len(ids) == len(set(ids))
    assert {c.case_id for c in suite_cases("remote")} == {
        c.case_id for c in REMOTE_CASES
    }
    assert not any("remote" in c.suites for c in CASES)
    assert not any({"gate", "standard"} & set(c.suites) for c in REMOTE_CASES)
    ops = {(c.case_id.split("_")[0], c.operation) for c in REMOTE_CASES}
    for need in [
        ("http", "first_byte"),
        ("http", "fetch"),
        ("http", "cutout"),
        ("http", "projection"),
        ("http", "row_slice"),
        ("http", "where"),
        ("http", "fetch_many"),
        ("http", "first_batch"),
        ("http", "epoch"),
        ("s3", "fetch"),
        ("s3", "fetch_many"),
        ("s3", "epoch"),
        ("fs", "stage"),
    ]:
        assert need in ops, need
    for c in REMOTE_CASES:
        assert "torchfits" in c.impls, c.case_id
        assert len(c.impls) >= 3, c.case_id  # torchfits + at least two workflows
        assert c.domain == "remote" and c.fixture == ""
    # Every S3 transfer case has the CLI comparators the plan names.
    s3_fetch = next(c for c in REMOTE_CASES if c.case_id == "s3_fetch_large_cold")
    assert {"s5cmd", "awscli", "rclone", "s3fs", "obstore"} <= set(s3_fetch.impls)


@pytest.mark.independent
def test_unset_environment_skips_with_a_reason(tmp_path: Path, monkeypatch) -> None:
    from benchmarks.ab_cases import SkipArm

    monkeypatch.delenv("TFH_REMOTE_HTTP", raising=False)
    monkeypatch.delenv("TFH_REMOTE_DATA", raising=False)
    case = next(c for c in REMOTE_CASES if c.case_id == "http_fetch_large_cold")
    with pytest.raises(SkipArm, match="bench-remote"):
        case.impls["fsspec"](tmp_path, tmp_path)


@pytest.fixture
def restore_subject_state():
    """Undo what the remote lane's torchfits adapter does to this process.

    ``run_matrix`` drives torchfits in process: ``tf_adapter`` points the
    cache variables at the test's directory and lets the SSRF guard accept
    loopback, for the life of the process. Left in place they leaked into
    every later test (test_security's loopback refusals passed the guard
    and hit the network).
    """
    import os

    torchfits = pytest.importorskip("torchfits")
    from torchfits import http_util

    from benchmarks.remote import tf_adapter

    saved_env = dict(os.environ)
    saved = {
        name: getattr(http_util, name)
        for name in ("_resolve_public_addrs", "is_internal_url")
        if hasattr(http_util, name)
    }
    try:
        yield torchfits
    finally:
        os.environ.clear()
        os.environ.update(saved_env)
        for name, value in saved.items():
            setattr(http_util, name, value)
        tf_adapter._PATCHED = False


def test_fault_matrix_never_leaves_a_corrupt_cache_entry(
    tmp_path: Path, restore_subject_state
) -> None:
    from benchmarks.remote import datasets
    from benchmarks.remote.faults import run_matrix
    from benchmarks.remote.httpserver import RemoteHTTPServer

    data = tmp_path / "data"
    data.mkdir()
    # A 4 MB image is enough for the 1 MB truncation/reset points.
    datasets._big_f32(data / "img.fits", (1024, 1024))
    srv = RemoteHTTPServer(data).start()
    try:
        rows = run_matrix(srv.url, data, "img.fits", tmp_path / "work")
    finally:
        srv.stop()
    bad = [r for r in rows if not r["invariant_ok"]]
    assert not bad, bad


@pytest.mark.independent
def test_corrupt_entry_check_understands_the_range_cache(tmp_path: Path) -> None:
    """A sparse range-cache data file whose index claims only correct bytes
    is a valid entry; one claiming a range with wrong bytes is corrupt."""
    import json

    from benchmarks.remote.faults import _corrupt_entries

    src = tmp_path / "src.fits"
    body = bytes(range(256)) * 4096  # 1 MiB
    src.write_bytes(body)
    cache = tmp_path / "cache"
    ranges = cache / "ranges"
    ranges.mkdir(parents=True)
    digest = "0123456789abcdef" * 2
    data = ranges / f"{digest}-a1b2c3d4e5f6-0011223344556677.fits"
    claimed = [[0, 65536], [500_000, 600_000]]
    with data.open("wb") as fh:
        fh.truncate(len(body))  # sparse: holes read as zeros
        for start, end in claimed:
            fh.seek(start)
            fh.write(body[start:end])
    index = ranges / f"{digest}.json"
    index.write_text(
        json.dumps(
            {"version": 1, "size": len(body), "data": data.name, "ranges": claimed}
        )
    )
    # A whole-file entry of the remote cache, correct.
    (cache / ("f" * 32 + ".fits")).write_bytes(body)
    assert _corrupt_entries(cache, src) == []

    # A hole the index does not claim may hold anything.
    with data.open("r+b") as fh:
        fh.seek(300_000)
        fh.write(b"junk")
    assert _corrupt_entries(cache, src) == []

    # A claimed range whose bytes differ is corrupt.
    with data.open("r+b") as fh:
        fh.seek(550_000)
        fh.write(b"junk")
    assert [data.name in b for b in _corrupt_entries(cache, src)] == [True]

    # So is an index claiming bytes of a file of another size.
    data.write_bytes(body[:1000])
    assert len(_corrupt_entries(cache, src)) == 1

    # And a wrong whole-file entry, as before.
    data.unlink()
    (cache / ("e" * 32 + ".fits")).write_bytes(body[:-1] + b"x")
    assert _corrupt_entries(cache, src) == ["e" * 32 + ".fits"]


class _NoTraffic:
    kind = "vos"

    def stats(self) -> dict[str, float]:
        return {}


def test_a_copy_that_lands_short_is_an_error(tmp_path: Path) -> None:
    """An empty VOSpace node or a nested copy must not score as a fast fetch."""
    from benchmarks.remote.cases import Call

    dest = tmp_path / "dest"
    dest.mkdir()

    def landed(_: object) -> int:
        return sum(p.stat().st_size for p in dest.iterdir() if p.is_file())

    def copy(nested: bool, size: int) -> None:
        d = dest / "small" if nested else dest
        d.mkdir(exist_ok=True)
        (d / "a.fits").write_bytes(b"\0" * size)

    call = Call(
        lambda: copy(False, 2880), _NoTraffic(), payload_bytes=2880, landed=landed
    )
    call()
    assert call.metrics()["payload_bytes"] == 2880

    for nested, size in ((False, 0), (True, 2880)):
        for p in dest.rglob("*.fits"):
            p.unlink()
        call = Call(
            lambda: copy(nested, size), _NoTraffic(), payload_bytes=2880, landed=landed
        )
        call()
        with pytest.raises(RuntimeError, match="bytes landed, expected 2880"):
            call.metrics()


def test_takes_kwarg_sees_a_parent_keyword_behind_kwargs():
    """The loader arms drop torchfits' default label when the subject takes
    ``return_label``; ``FitsImageDataset`` forwards ``**kwargs`` to its parent,
    which ``inspect.signature`` alone does not show."""
    from benchmarks.remote.tf_adapter import takes_kwarg

    class Parent:
        def __init__(self, paths, return_label=True):
            pass

    class Child(Parent):
        def __init__(self, paths, **kwargs):
            super().__init__(paths, **kwargs)

    assert takes_kwarg(Child, "return_label")
    assert not takes_kwarg(Child, "labels")
    from torchfits.data import FitsImageDataset

    assert takes_kwarg(FitsImageDataset, "return_label")
