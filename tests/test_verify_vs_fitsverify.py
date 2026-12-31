"""Cross-check ``torchfits verify`` against NASA HEASARC's ``fitsverify``.

``torchfits verify`` is checksum-scoped by default: it reads DATASUM/CHECKSUM
through the native reader and never shells out.  ``fitsverify`` also checks
FITS structure, so the two agree on pass/fail only for fixtures that differ in
checksum integrity or truncation. ``torchfits verify --strict`` adds the
standard checks; the second half of this module asserts it gives fitsverify's
verdict on every byte-level fixture of torchfits' own strict tests.

``fitsverify`` is not a Python package.  Install it from conda-forge
(``conda install -c conda-forge fitsverify``) or from HEASoft; the test skips
when the binary is absent, so CI without FTOOLS still runs.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import torchfits

FITSVERIFY = shutil.which("fitsverify")
pytestmark = pytest.mark.skipif(
    FITSVERIFY is None,
    reason="fitsverify (HEASoft/FTOOLS) is not installed",
)


def _torchfits_verify(path: Path, *options: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "torchfits.cli", "verify", *options, str(path)],
        capture_output=True,
        text=True,
        check=False,
    )


def _fitsverify(path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [FITSVERIFY, "-q", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )


def _write_clean(path: Path, *, checksum: bool) -> None:
    torchfits.write(
        str(path),
        torch.arange(16, dtype=torch.float32).reshape(4, 4),
        checksum=checksum,
        overwrite=True,
    )


def _write_bad_checksum(path: Path) -> None:
    _write_clean(path, checksum=True)
    payload = bytearray(path.read_bytes())
    payload[2880] ^= 0xFF  # first data byte; header CHECKSUM/DATASUM stay
    path.write_bytes(payload)


def _write_truncated(path: Path) -> None:
    """Without the second half of the 64 bytes of pixels."""
    _write_clean(path, checksum=True)
    path.write_bytes(path.read_bytes()[:2912])


@pytest.mark.parametrize(
    ("name", "writer", "expected_pass"),
    [
        ("clean", lambda path: _write_clean(path, checksum=True), True),
        ("no_checksum", lambda path: _write_clean(path, checksum=False), True),
        ("checksum_mismatch", _write_bad_checksum, False),
        ("truncated", _write_truncated, False),
    ],
)
def test_verify_verdict_matches_fitsverify(tmp_path, name, writer, expected_pass):
    path = tmp_path / f"{name}.fits"
    writer(path)

    ours = _torchfits_verify(path)
    theirs = _fitsverify(path)

    assert (ours.returncode == 0) is expected_pass, (
        f"torchfits verify exit {ours.returncode} for {name}\n"
        f"stdout:\n{ours.stdout}\nstderr:\n{ours.stderr}"
    )
    assert (theirs.returncode == 0) is expected_pass, (
        f"fitsverify exit {theirs.returncode} for {name}\n"
        f"stdout:\n{theirs.stdout}\nstderr:\n{theirs.stderr}"
    )


def test_verify_strict_reports_a_file_cut_inside_its_fill(tmp_path):
    """All pixels are there, and only zeros of the last 2880 bytes are missing.

    The sums still fit then, so without ``--strict`` 2.0 finds nothing wrong.
    """
    path = tmp_path / "fill.fits"
    _write_clean(path, checksum=True)
    path.write_bytes(path.read_bytes()[:3000])
    assert _fitsverify(path).returncode != 0
    assert _torchfits_verify(path, "--strict").returncode != 0


def test_verify_is_self_contained(tmp_path):
    """The library must not invoke fitsverify; only this harness does."""
    path = tmp_path / "clean.fits"
    _write_clean(path, checksum=True)
    result = _torchfits_verify(path)
    assert result.returncode == 0
    assert "fitsverify" not in result.stdout
    assert "fitsverify" not in result.stderr


# -- `torchfits verify --strict` against fitsverify (torchfits FN-12) ---------
#
# The byte-level fixtures of torchfits' tests/test_cli_verify_strict.py
# (copied in verify_fixtures.py): valid files, one standard error each, one
# warning each. fitsverify's own counts are the oracle: a file it reports
# errors in must fail `verify --strict` (exit 4, or 3 when CFITSIO cannot
# open it at all), and a file with warnings only must pass.

import json  # noqa: E402
import re  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_fixtures as vf  # noqa: E402

STRICT_CASES = (
    [(f"good_{k}", v, "ok") for k, v in sorted(vf.GOOD.items())]
    + [(f"error_{k}", v[0], "error") for k, v in sorted(vf.ERRORS.items())]
    + [(f"warning_{k}", v[0], "warning") for k, v in sorted(vf.WARNINGS.items())]
)
#: Warnings torchfits reports that fitsverify does not (both pass the file).
TORCHFITS_ONLY_WARNINGS = {"warning_same_extname"}


def _fitsverify_counts(path: Path) -> tuple[int, int]:
    """(warnings, errors) from `fitsverify -q` (its exit code mixes both)."""
    out = _fitsverify(path).stdout
    if "verification OK" in out:
        return 0, 0
    m = re.search(r"(\d+) warnings? and (\d+) errors?", out)
    assert m, out
    return int(m.group(1)), int(m.group(2))


def _has_strict() -> bool:
    r = subprocess.run(
        [sys.executable, "-m", "torchfits.cli", "verify", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    return "--strict" in r.stdout


HAS_STRICT = _has_strict()


@pytest.mark.skipif(not HAS_STRICT, reason="this torchfits has no `verify --strict`")
@pytest.mark.parametrize(
    ("name", "data", "kind"), STRICT_CASES, ids=[c[0] for c in STRICT_CASES]
)
def test_strict_verdict_matches_fitsverify(tmp_path, name, data, kind):
    path = tmp_path / f"{name}.fits"
    path.write_bytes(data)
    warnings, errors = _fitsverify_counts(path)
    ours = subprocess.run(
        [
            sys.executable,
            "-m",
            "torchfits.cli",
            "verify",
            "--strict",
            "-f",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    detail = (
        f"fitsverify: {warnings} warnings, {errors} errors\n{ours.stdout}{ours.stderr}"
    )
    if kind == "error":
        assert errors > 0, detail
        assert ours.returncode in (3, 4), detail
        return
    assert errors == 0, detail
    assert ours.returncode == 0, detail
    issues = [i for r in json.loads(ours.stdout) for i in r["issues"]]
    if kind == "ok":
        assert warnings == 0 and issues == [], detail
    else:
        assert issues and all(i["severity"] == "warning" for i in issues), detail
        if name not in TORCHFITS_ONLY_WARNINGS:
            assert warnings > 0, detail


def test_strict_flag_is_what_makes_standard_errors_fail(tmp_path):
    """Without --strict, verify stays checksum-scoped (exit 0 on a fill error)."""
    path = tmp_path / "dfill.fits"
    path.write_bytes(vf.ERRORS["dfill"][0])
    assert _fitsverify_counts(path)[1] > 0
    assert _torchfits_verify(path).returncode == 0
