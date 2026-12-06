# CANFAR test matrix (per-CPython, per-device)

torchfits' suite ships with the source tree, not in the wheel. So the only
way to answer "does this pass on 3.15 on a GPU" is to build the checkout on
that interpreter and run `tests/` there, which is what these two scripts do.
This is a test matrix, not a bench: it compiles torchfits (from
`TORCHFITS_MT_REPO`/`TORCHFITS_MT_REF`, `astroai/torchfits` `main` by default)
and runs torchfits' own suite (`TORCHFITS_MT_SUITE=torchfits`; `harness` or
`both` adds this repo's tests). The bench, verify and lane launchers install
a wheel instead.

```bash
bash scripts/launch_canfar_matrix_tests.sh                      # 10 legs: 3.11-3.15 x devices cpu,cuda (CUDA flavor cu130)
bash scripts/launch_canfar_matrix_tests.sh --pythons 3.13 --devices cpu
TORCHFITS_MT_REAL_DATA=1 bash scripts/launch_canfar_matrix_tests.sh \
    --pythons 3.11 --devices cpu                                # + both CFHT samples (~8 GB)
bash scripts/launch_canfar_matrix_tests.sh \
    --collect-only benchmarks_results/canfar_matrix_tests_<run>  # read an earlier run
```

One session per (CPython, device), on `images.canfar.net/astroai/base`.

## What a leg provisions, and why

| Need | How | Why not the obvious thing |
|---|---|---|
| CPython | `uv venv --python 3.x` | The image ships 3.11-3.14 only; uv fetches 3.15 without a conda solve. |
| torch | `torch==2.14.1` (`TORCHFITS_MT_TORCH`) from `whl/cpu` or `whl/${TORCHFITS_MT_CU}` (cu130) | One pinned torch per run, so a red leg is the interpreter or the device, not a torch upgrade. |
| zlib | image prefix if usable, else build 1.3.1 | `find_package(ZLIB REQUIRED)` fails on the image: the runtime is there, the headers are not. |
| bzip2 | image prefix if usable, else build 1.0.8 **with `-fPIC`** | Without it CFITSIO compiles BZIP2_1 out and six tests skip; without `-fPIC` the static archive cannot link into the extension. |
| CFHT samples | both fetch scripts, into `$SCRATCH` | The tests skip without them, which silently shrinks the run. The checkout is symlinked at `benchmarks_data`, so the tests' own resolution is untouched. |

The suite runs from the harness checkout, not from the repository root: a test
that only passes from one CWD is a bug, and this is the cheapest place to see
it. `-rs` records why anything skipped.

## Result, 2026-10-22 (torchfits 1.3.0 at `73b3be9`, torch 2.14.1; not yet re-run on 1.4.0rc3)

| Legs | Suite |
|---|---|
| 3.11-3.15 x cpu, cuda (cu130), no samples | 912 passed, 32 skipped, ~2.5 min per leg |
| 3.11 cpu and 3.15 cu130, samples + bzip2 | 939 passed, 5 skipped, ~2.6 min per leg |

The five remaining skips are platform- or network-conditional (`nm -m` and the
Homebrew `libomp` cases are macOS-only, KMP is set on Darwin, the spawn hazard
is macOS, one index probe needs the network). `cuda_available` was `True` with
CUDA 13.0 on every GPU leg.

## Rules

- Resolve paths from the script or `ROOT`, never the CWD: the suite runs from the harness checkout, so a CWD-relative path scans nothing.
- Skip per dataset, not only when every sample is absent.
- Parse `canfar info` with `awk`, not `sed '\s'` (BSD sed has no `\s`).

`canfar logs` returns only the tail of a session, so a leg keeps its own
`build.log`, `pytest-*.log` and fetch logs under `/scratch/torchfits-matrix-tests/<tag>/`.

## The verify lane

`scripts/canfar_verify_incontainer.sh` answers a different question: it installs
the **released wheel** (`TORCHFITS_WHEEL`, or `torchfits>=1.3.0`) and runs all of
`tests/` plus a bounded bench. It is the only lane that runs every test, so it
is where contract tests that still poke a previous release's internals surface.

Result, 2026-10-24 (torchfits 1.3.0, harness `be24d72`; not yet re-run on
1.4.0rc3): 2663 passed, 189 skipped, 17 deselected, 5 xfailed in 5:06;
`RESULT: PASS`.

Rule: contract tests that poke torchfits internals track the release the
lane installs; a test pinned to an older release's internals is updated, not
skipped.
