"""Host-scorecard platform labels must come from the data, not the run-id tag."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import patch_bench_docs as pdoc  # noqa: E402

# Reads only this repository; runs without a torchfits subject.
pytestmark = pytest.mark.independent


def _run_dir(base: Path, name: str, *, host: str, device: str | None) -> Path:
    """Build a minimal run dir (results.csv) under the test's tmp_path."""
    d = base / name
    d.mkdir()
    if device is None:
        md = ""
        if host == "macbook":
            md = '{"device": "mps"}'
    else:
        md = (
            '{"file_type": "compressed", '
            f'"io_transport": "disk->cpu->{device}", '
            f'"device": "{device}"}}'
        )
    with (d / "results.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["host", "metadata"])
        w.writeheader()
        w.writerow({"host": host, "metadata": md})
    return d


def test_cuda_run_labels_cuda(tmp_path: Path) -> None:
    """A run whose rows ran on cuda must stay CUDA even if named *_cpu_*."""
    d = _run_dir(
        tmp_path, "exhaustive_cpu_20260801_000000", host="node-cuda", device="cuda"
    )
    assert pdoc._host_label(d / "results.csv") == "Linux x86_64 / CUDA"


def test_mps_named_run_without_device_is_cpu(tmp_path: Path) -> None:
    """An exhaustive_mps_* tag alone must not imply MPS: local bench script
    uses that tag on any platform, and a run with no device observed is CPU."""
    d = _run_dir(
        tmp_path, "exhaustive_mps_20260801_000000", host="flexterm", device=None
    )
    assert pdoc._host_label(d / "results.csv") == "Linux x86_64 / CPU"


def test_cpu_host_token_wins_over_mps_tag(tmp_path: Path) -> None:
    """Host column token (CANFAR container names) beats the run-id tag."""
    d = _run_dir(
        tmp_path,
        "exhaustive_mps_20260801_000000",
        host="torchfits-gpu-exhaustive-cpu-20260801_000000",
        device=None,
    )
    assert pdoc._host_label(d / "results.csv") == "Linux x86_64 / CPU"


def test_real_mps_device_still_labels_mps(tmp_path: Path) -> None:
    """A genuine MPS run (device in metadata) keeps the macOS label even when
    the run-id tag does not mention mps."""
    d = _run_dir(
        tmp_path, "exhaustive_cpu_20260801_000000", host="macbook", device="mps"
    )
    assert pdoc._host_label(d / "results.csv") == "macOS arm64 / MPS"


def test_highlights_follow_csv_case_ids(tmp_path: Path) -> None:
    """Image rows use one colon; a dtype_fair sample must not become the time."""
    import render_bench_highlights as highlights

    fields = [
        "case_id",
        "library",
        "method",
        "status",
        "comparable",
        "mmap_target",
        "time_s",
    ]
    rows = [
        ("large_float32_2d:read_full", "torchfits", "torchfits", "True", "on", "0.010"),
        (
            "large_float32_2d:read_full",
            "torchfits",
            "torchfits",
            "True",
            "off",
            "0.050",
        ),
        (
            "large_float32_2d::read_full_gpu",
            "torchfits",
            "torchfits_device",
            "True",
            "on",
            "0.020",
        ),
        (
            "large_float32_2d::read_full_gpu",
            "torchfits",
            "torchfits_dtype_fair_device",
            "False",
            "on",
            "0.001",
        ),
        (
            "large_float32_2d::read_full_gpu",
            "torchfits",
            "torchfits_specialized_device",
            "True",
            "on",
            "0.030",
        ),
        (
            "repeated_cutouts_50x_100x100:repeated_cutouts_50x_100x100",
            "torchfits",
            "torchfits",
            "True",
            "n/a",
            "0.040",
        ),
    ]
    with (tmp_path / "results.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for case_id, library, method, comparable, mmap_target, time_s in rows:
            writer.writerow(
                {
                    "case_id": case_id,
                    "library": library,
                    "method": method,
                    "status": "OK",
                    "comparable": comparable,
                    "mmap_target": mmap_target,
                    "time_s": time_s,
                }
            )
    text = highlights.render_highlights(tmp_path)
    assert "Large tensor read (Float32 2D, 16.0 MB)" in text
    assert "10.00 ms" in text
    assert "50.00 ms" not in text
    assert "20.00 ms" in text
    assert "30.00 ms" in text
    assert "1.00 ms" not in text
    assert "Repeated cutouts (50x 100x100)" in text
    repeated = next(
        line
        for line in text.splitlines()
        if line.startswith("| Repeated cutouts (50x 100x100) |")
    )
    assert "| — |" in repeated



def test_deficit_rows_name_the_torchfits_method(tmp_path: Path) -> None:
    """One case lags in both families (default and specialized); without the
    method the table showed two identical-looking rows."""
    import render_bench_deficits as deficits

    fields = ["host", "case_label", "torchfits_method", "mmap_target", "lag_ratio"]
    with (tmp_path / "d.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for method, lag in (("torchfits", "1.02"), ("torchfits_specialized", "1.03")):
            writer.writerow(
                {
                    "host": "node-cpu",
                    "case_label": "compressed_hcompress_1 [read_full]",
                    "torchfits_method": method,
                    "mmap_target": "off",
                    "lag_ratio": lag,
                }
            )
    rows = [
        line
        for line in deficits.render_deficits(tmp_path / "d.csv").splitlines()
        if "compressed_hcompress_1" in line
    ]
    # Largest lag first, and each row says which torchfits arm lagged.
    assert ["`torchfits_specialized`" in rows[0], "`torchfits`" in rows[1]] == [
        True,
        True,
    ]
