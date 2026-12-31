# torchfits-harness

This repository owns the measured evidence for torchfits: benchmarks,
upstream parity, scorecards, and CANFAR evaluation.

Torchfits owns the library, wheels, usage docs (cookbook, migration guides,
format coverage) and tests that do not import astropy or fitsio. Link to its
pages; do not copy usage docs here. Astropy and fitsio are comparators here,
not torchfits dependencies. Every published number names the torchfits
version it measured.

## Subject

torchfits is not in `pixi.toml` or `pixi.lock`; install the subject
explicitly. Pixi installs this package (editable) and leaves the subject alone:

```bash
pixi run subject /path/to/torchfits-*.whl   # wheel, path or pip spec, --no-deps
pixi run subject-local                      # build ../torchfits into a temp dir
```

Do not add torchfits back to the lock, do not path-depend on a
torchfits checkout, do not put a torchfits checkout on `PYTHONPATH`, and do
not vendor CFITSIO. Record the subject with `python -c "import torchfits_harness; print(torchfits_harness.subject())"`.

The suite runs with torchfits 1.x and with 2.0, which is written in Rust and has
no `torchfits._C`, `_core` or `_cpp`. Test what a user calls, on public functions.
A test of the inside of 1.x gets its module from `module_1x()` in
`tests/torchfits_1x.py`, which skips with 2.0; `IS_1X` is for a result that
differs on purpose.

Pixi sets `PYTHONNOUSERSITE=1`. Do not install into `~/.local`.

## Verify

| When | Command |
|---|---|
| During edits | `pixi run test` (collects all of `tests/`, runs a fast subset) |
| Before committing test changes, after a new subject | `pixi run test-all` (every test, ~4 min) |
| A new subject, against real files | `pixi run sweep-fetch --most 1`, `pixi run sweep -j 4 --deep` ([docs/sweep.md](docs/sweep.md)) |
| Bounded comparison | `pixi run bench-cpp` |
| Candidate vs baseline build | `pixi run bench-gate --candidate <wheel>` |
| Larger suites | `pixi run bench-fits`, `pixi run bench-all` |

Do not auto-run full benchmark suites or launch CANFAR jobs.

Tests that read `src/torchfits/cpp_src`, `extern/cfitsio`, or `tests/cpp`
belong in torchfits.

CANFAR bench, verify and lane launchers install a torchfits wheel inside the
session. The CANFAR test matrix (`scripts/launch_canfar_matrix_tests.sh`)
builds torchfits from a checkout and runs torchfits' own suite.
`subject-local`, `coverage-cpp` and the lanes' `real-data` lane also build
from a checkout. `pixi run bench-cfitsio-direct` needs the vendored CFITSIO tree
from a torchfits checkout and exits here without it.
