#!/usr/bin/env python
"""Fail when any module under tests/ does not collect against the subject.

    pixi run test-collect      # also the first step of `pixi run test`

`pixi run test` runs a fast subset; a test elsewhere in tests/ that imports a
torchfits name the installed subject no longer has would otherwise go
unnoticed until a whole-directory run (`pixi run test-all`). Collection
imports every module in about three seconds; on success this prints one
line, on failure pytest's collection errors.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "tests", "--collect-only", "-qq"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    if proc.returncode != 0:
        sys.stdout.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        print(
            "test-collect: tests/ does not collect against the installed "
            "torchfits; fix or gate the modules above",
            file=sys.stderr,
        )
        return proc.returncode
    counts = [ln for ln in lines if ln.startswith("tests/") and ": " in ln]
    total = sum(int(ln.rsplit(": ", 1)[1]) for ln in counts)
    print(f"test-collect: {total} tests in {len(counts)} modules collect")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
