# torchfits-harness

Benchmarks, upstream parity, scorecards and CANFAR evaluation for
[torchfits](https://github.com/astroai/torchfits): the measured evidence.
The library, wheels, usage docs and tests that do not import astropy or
fitsio stay in torchfits.

This repo compares an installed torchfits wheel with astropy and fitsio. Four
opt-in lanes build torchfits from a checkout instead: `subject-local` (a wheel
from `../torchfits`, with that checkout's own pixi env), `coverage-cpp` (an
instrumented build), the CANFAR test matrix
(`scripts/launch_canfar_matrix_tests.sh`: one build per CPython and device,
running torchfits' own suite by default) and the CANFAR `real-data` lane
(torchfits' real-data tests in its dev env). This repo carries no CFITSIO
source: the oracle and direct-CFITSIO lanes use the vendored tree of a
torchfits checkout (the CANFAR lanes run its `extern/vendor.sh`).

## Run

```bash
pixi install
pixi run subject /path/to/torchfits-*.whl   # or a pip spec: torchfits, torchfits==1.4.0
pixi run test          # collect all of tests/, then a ~30 s subset
pixi run test-all      # every test under tests/ (~4 min)
pixi run bench-cpp     # bounded C++ backend comparison
pixi run corpus-fetch  # CI tier: real archive files + synthetic layouts, gitignored
pixi run corpus-test   # bit-exact parity against CFITSIO direct, fitsio, astropy
pixi run sweep-fetch --most 1 && pixi run sweep -j 4 --deep  # any FITS files: list everything odd
pixi run bench-gate --candidate dist/torchfits-*.whl  # PR gate vs the latest release
pixi run bench-remote  # remote lane: local HTTP + MinIO servers, cold/warm caches
```

torchfits is the subject under test, not a locked dependency: `pixi install`
does not install it and later `pixi run`s do not replace it. `pixi run subject`
installs a wheel, path or pip spec with `pip --no-deps`; `pixi run
subject-local` builds a wheel from a sibling `../torchfits` checkout (or
`TORCHFITS_SOURCE`) with that checkout's own pixi env and installs it. Tests
stop with an instruction when no subject is installed, and every pytest run
prints the torchfits version and path it tested.

`pixi run bench-fits`, `pixi run bench-fitstable`, and `pixi run bench-all`
run the larger suites in this same environment. Full suites are opt-in.
`pixi run bench-corpus` times the fetched archive files against astropy and
fitsio, and `pixi run replay-test` replays the upstream suites' documented
behaviour.

## Docs

| | |
|---|---|
| [Benchmarks](docs/benchmarks.md) | Methodology and published results |
| [Parity](docs/parity.md) | Bit-exact corpus reads, fitsverify on written files, upstream replays |
| [Sweep](docs/sweep.md) | 2,342 real files that no test knows: what 1.4.2 and 2.0 do with them |
| [Cookbook](docs/cookbook.md) | Lines of code and time per common task, per library (`pixi run cookbook`) |
| [Tour](docs/tour.md) | A tested walkthrough of the CLI and API on a real archive file |
| [Coverage](docs/coverage.md) | Public-surface, Python and C/C++ coverage lanes |
| [Public surface](docs/public-surface.md) | Generated: symbols no test exercises |
| [CANFAR lanes](docs/canfar-lanes.md) | Parity gates, replays, benchmarks and real-archive paths in one CANFAR session |
| [CANFAR test matrix](docs/canfar-test-matrix.md) | torchfits' own suite built per CPython and device on CANFAR |

Usage lives in torchfits: the
[cookbook](https://github.com/astroai/torchfits/blob/main/docs/cookbook.md)
(one tabbed page per task: torchfits, CLI, astropy, fitsio), migration from
[astropy](https://github.com/astroai/torchfits/blob/main/docs/migrate-astropy.md)
and [fitsio](https://github.com/astroai/torchfits/blob/main/docs/migrate-fitsio.md),
and [FITS format coverage](https://github.com/astroai/torchfits/blob/main/docs/compatibility.md#fits-format-coverage).
