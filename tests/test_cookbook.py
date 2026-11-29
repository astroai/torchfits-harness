"""The usability cookbook (plan §H6): every task has a recipe per library,
and every recipe runs and does its task (checked, not just executed)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import cookbook  # noqa: E402

PYTHON_LIBS = ("torchfits", "astropy", "fitsio")


def test_every_task_has_a_recipe_or_a_reason() -> None:
    titles = [t.title for t in cookbook.TASKS]
    # The task names torchfits' cookbook page uses (docs/cookbook.md there).
    assert titles == [
        "Open / inspect",
        "Read image",
        "Cutout",
        "Read table subset",
        "Filter",
        "Convert",
        "Write",
        "Compress",
        "Edit header",
        "Verify",
        "Append rows",
        "Build a DataLoader",
    ]
    have = {(r.task, r.library) for r in cookbook.RECIPES}
    for task in cookbook.TASKS:
        for lib in PYTHON_LIBS:
            assert (task.id, lib) in have or (
                task.id,
                lib,
            ) in cookbook.NOT_APPLICABLE, (
                task.id,
                lib,
            )
    assert cookbook.Recipe("x", "y", "import a\n\n# c\nb()\n").lines() == 2


def test_every_recipe_runs_and_does_its_task() -> None:
    pytest.importorskip("torchfits")
    rows = cookbook.run(budget_s=0.0, max_n=1)
    errors = [
        (r["task"], r["library"], r.get("note")) for r in rows if r["status"] == "error"
    ]
    assert not errors, errors
    md = cookbook.render(rows)
    assert "| Read image |" in md and "fewest lines" in md
