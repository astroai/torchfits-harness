from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Reads only this repository; runs without a torchfits subject.
pytestmark = pytest.mark.independent


def test_upstream_parity_manifest_references_existing_local_paths() -> None:
    manifest_path = ROOT / "benchmarks" / "replays" / "upstream_sources.json"
    benchmark_doc_path = ROOT / "docs" / "benchmarks.md"

    assert manifest_path.exists()
    assert benchmark_doc_path.exists()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    upstreams = {entry["upstream"] for entry in manifest}
    assert {
        "fitsio",
        "astropy.io.fits",
        "CFITSIO",
        "CCfits",
        "EleFits",
        "qfits",
        "sfitsio",
    }.issubset(upstreams)

    for entry in manifest:
        for relpath in entry["local"].get("tests", []):
            assert (ROOT / relpath).exists(), (
                f"Missing test path from manifest: {relpath}"
            )
        for relpath in entry["local"].get("replays", []):
            assert (ROOT / relpath).exists(), (
                f"Missing replay path from manifest: {relpath}"
            )


def test_every_replay_test_is_registered_in_the_manifest() -> None:
    """A replay suite nobody inventories is invisible to the parity matrix."""
    manifest = json.loads(
        (ROOT / "benchmarks" / "replays" / "upstream_sources.json").read_text(
            encoding="utf-8"
        )
    )
    registered = {
        relpath for entry in manifest for relpath in entry["local"].get("replays", [])
    }
    on_disk = {
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "tests").glob("test_replay_*.py")
    }
    assert on_disk, "no replay suites found"
    assert on_disk == registered, (
        f"unregistered replays: {sorted(on_disk - registered)}; "
        f"stale manifest entries: {sorted(registered - on_disk)}"
    )

