# torchfits-harness

Benchmarks, upstream parity, migration notes, and CANFAR evaluation for
[torchfits](https://github.com/astroai/torchfits).

The library, wheels, and tests that do not import astropy or fitsio stay in
torchfits. This repo compares an installed torchfits wheel with astropy and
fitsio. Apart from the opt-in `coverage-cpp` lane — which builds a checkout you
point it at — it does not compile torchfits or vendor CFITSIO.

## Run

```bash
pixi install
pixi run subject /path/to/torchfits-*.whl   # or a pip spec: torchfits, torchfits==1.3.1
pixi run test          # collect all of tests/, then a ~30 s subset
pixi run test-all      # every test under tests/ (~4 min)
pixi run bench-cpp     # bounded C++ backend comparison
pixi run corpus-fetch  # CI tier: real archive files + synthetic layouts, gitignored
pixi run corpus-test   # bit-exact parity against CFITSIO direct, fitsio, astropy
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
| [Parity](docs/parity.md) | Behavior compared with astropy and fitsio |
| [Cookbook](docs/cookbook.md) | Common tasks in torchfits, astropy, fitsio and the CLI tools: lines and time (`pixi run cookbook`) |
| [Tour](docs/tour.md) | A tested walkthrough of the CLI and API on a real archive file |
| [Coverage](docs/coverage.md) | Public-surface, Python and C/C++ coverage lanes |
| [API overhead](docs/api-overhead.md) | Measured per-call costs and a proposal |
| [Public surface](docs/public-surface.md) | Generated: symbols no test exercises |
| [From astropy](docs/migration_astropy.md) | Migration notes |
| [From fitsio](docs/migration_fitsio.md) | Migration notes |
