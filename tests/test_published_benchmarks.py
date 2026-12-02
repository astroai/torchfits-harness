"""Published benchmark pages moved here from torchfits."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Reads only this repository; runs without a torchfits subject.
pytestmark = pytest.mark.independent


def test_benchmark_run_ids_match_published_assets() -> None:
    """Every run ID the benchmarks page cites must have published CSVs.

    The API-freeze skill's Phase 5 used to send a reviewer after a
    `BENCH_SNAPSHOT` marker in `docs/benchmarks.md` and a matching
    `benchmarks_results/<run-id>/` directory. The marker exists nowhere in the
    repository, `benchmarks_results/` is gitignored local scratch, and the README
    has no performance table at all -- so the phase could only ever end in "the
    thing you were asked to check is not here". The published CSVs are mirrored
    under `docs/assets/bench/<run-id>/`, which is tracked, so the claim is checkable and is checked here.
    """
    doc = (ROOT / "docs" / "benchmarks.md").read_text(encoding="utf-8")
    assets = ROOT / "docs" / "assets" / "bench"
    assert assets.is_dir(), f"published benchmark assets are missing: {assets}"
    cited = set(re.findall(r"(20\d{6}_\d{6})", doc))
    assert cited, "no run IDs found in docs/benchmarks.md; the check is vacuous"
    published = [p.name for p in assets.iterdir() if p.is_dir()]

    missing = sorted(i for i in cited if not any(i in name for name in published))
    assert not missing, (
        f"docs/benchmarks.md cites run IDs with nothing published under "
        f"docs/assets/bench/: {missing}"
    )
    # Every file the page links or names under docs/assets/bench/ must exist
    # (a placeholder such as `<run-id>` is neither); named runs
    # (`final-1.4.0`) are cited by linking a file in their directory.
    links = re.findall(r"\]\((assets/bench/[^)\s]+)\)", doc)
    links += re.findall(r"`docs/(assets/bench/[\w.-]+/[^`\s]+)`", doc)
    assert links, "the page links no published benchmark file; vacuous"
    broken = sorted(link for link in links if not (ROOT / "docs" / link).exists())
    assert not broken, f"docs/benchmarks.md links files that do not exist: {broken}"
    linked = {link.split("/")[2] for link in links}
    orphan = sorted(
        name
        for name in published
        if name not in linked and not any(name.endswith(i) for i in cited)
    )
    assert not orphan, (
        f"docs/assets/bench/ holds run data the benchmarks page never cites: "
        f"{orphan} -- either cite them or drop the directories"
    )


def test_headline_names_the_version_a_named_run_measured() -> None:
    """A named scorecard run records the version its candidate reported
    (`meta.json`); the headline citing it must say so. `final-1.4.0` was
    headlined as the 1.4.0 release candidate while its candidate -- the
    pre-rc1 tree -- reported 1.3.3, and its page says "Candidate: torchfits
    1.3.3"."""
    import json

    doc = (ROOT / "docs" / "benchmarks.md").read_text(encoding="utf-8")
    headline = _headline(doc)
    named = sorted(set(re.findall(r"\]\(assets/bench/([^/)\s]+)/scorecard\.md\)", doc)))
    assert named, "no named scorecard run is linked; this check is vacuous"
    for run in named:
        meta = json.loads(
            (ROOT / "docs" / "assets" / "bench" / run / "meta.json").read_text()
        )
        version = meta["subjects"]["candidate"]["torchfits"]
        assert f"candidate is reported as torchfits {version}" in headline, (
            f"the headline cites run {run}, whose candidate reported torchfits "
            f"{version}, without saying so"
        )


def test_bench_report_workflow_publishes_the_csvs_it_cites() -> None:
    """The automated benchmark PR must not be born red.

    `bench-report.yml` runs bench-all under a `ci_<timestamp>` run id, feeds it
    to `scripts/patch_bench_docs.py`, which writes that run id into the
    benchmarks page, then opens a PR that stages `docs/benchmarks.md` only --
    the CSVs go to a workflow artifact, which expires. So the page cites a run
    with nothing published, and `test_benchmark_run_ids_match_published_assets`
    (added in the .cursor/ review) fails on the very PR the workflow exists to
    produce, in the `docs-contract` job that runs on every PR. The workflow can
    only ever open an unmergeable PR.

    The fix is the documented policy rather than a test relaxation: commit the
    CSVs under `docs/assets/bench/<run-id>/`, which is what the page already
    says happens ("published with each release and mirrored under
    docs/assets/bench/<run-id>/") and what the seven tracked run directories are.
    """
    workflow = (ROOT / ".github" / "workflows" / "bench-report.yml").read_text(
        encoding="utf-8"
    )
    staged = re.findall(r"git add ([^\n]+)", workflow)
    assert staged, "bench-report.yml stages nothing; the harness below is vacuous"
    publishes = any("docs/assets/bench" in entry for entry in staged)
    assert publishes, (
        "bench-report.yml writes a run id into docs/benchmarks.md but stages no "
        "docs/assets/bench/<run-id>/ CSVs for it, so the PR it opens fails "
        f"test_benchmark_run_ids_match_published_assets. Staged: {staged}"
    )


def _headline(doc: str) -> str:
    """The opening blockquote -- the hand-written summary claim block."""
    quoted = [
        line[2:].strip() if line.startswith("> ") else line[1:].strip()
        for line in doc.splitlines()
        if line.startswith(">")
    ]
    assert quoted, "docs/benchmarks.md has no opening blockquote headline"
    return " ".join(quoted)


def test_every_generated_block_names_the_torchfits_version() -> None:
    """`scripts/patch_bench_docs.py` labels each block it writes with the
    torchfits version the runs measured (`--torchfits-version`); results.csv
    does not record it, so an unlabelled block is a number nobody can place.
    """
    doc = (ROOT / "docs" / "benchmarks.md").read_text(encoding="utf-8")
    blocks = re.findall(
        r"<!-- BENCH_(\w+)_BEGIN -->\n(.*?)<!-- BENCH_\1_END -->", doc, re.S
    )
    assert {name for name, _ in blocks} == {
        "IOPATH",
        "HIGHLIGHTS",
        "DEFICITS",
        "HOSTS",
    }, f"unexpected generated blocks: {[name for name, _ in blocks]}"
    unlabelled = [
        name
        for name, body in blocks
        if not re.match(r"_Measured torchfits \d+\.\d+\.\d+\S*; run `", body)
    ]
    assert not unlabelled, f"generated blocks without a torchfits version: {unlabelled}"
