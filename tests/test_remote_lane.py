"""The remote lane: case registry shape and the RC-7 integrity invariant.

The registry checks run without a subject. The fault-matrix test drives the
installed torchfits through every fault scenario in
``benchmarks/remote/faults.py`` against an in-process HTTP server and asserts
the invariant plan RC-7 makes non-negotiable: an attempt either returns the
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


def test_fault_matrix_never_leaves_a_corrupt_cache_entry(tmp_path: Path) -> None:
    pytest.importorskip("torchfits")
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
