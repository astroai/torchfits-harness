# torchfits performance scorecard

> **Caveat:** this run measured the pre-rc1 tree at 986b00d (version string
> 1.3.3), not a 1.4.0 release candidate; it is being re-run on 1.4.0rc3.

Run `final-1.4.0` (standard suite, re-rendered), 2026-11-29T18:24:13+0000, Linux x86_64, 271.2 s. Candidate: torchfits 1.3.3 (this env), torch 2.14.1.
Comparators: astropy 8.0.2; cfitsio 4.06 (libcfitsio.so.4.6.4); fitsio 1.4.2; fitsverify CFITSIO 4.06 (libcfitsio.so.4.6.4); fpack 1.7.0 (Dec 2013) CFITSIO version 4.060; funpack 1.7.0 (Dec 2013) CFITSIO version 4.060; imcopy CFITSIO 4.06 (libcfitsio.so.4.6.4).
Release `r1.3.3`: torchfits 1.3.3.

Verdicts: ratio = torchfits time / comparator time (below 1: torchfits faster), 95 % CI paired by round; **loss** when the ratio exceeds 1 + floor and the CI lies above 1, **win** when it is below 1 / (1 + floor) and the CI lies below 1, **tie** otherwise. Noise floor: `benchmarks/baselines/gate-noise-floor-linux-x86_64.csv` (same-session floors) × 1.5, never below 5%; cases the floor file has not measured use their domain's 90th percentile.

## Summary

28 cases scored against the fastest comparator: **20 win, 3 tie, 5 loss**; geomean ratio 0.880.

## Per comparator

| comparator | cases | win | tie | loss | not run | geomean ratio |
|---|---|---|---|---|---|---|
| astropy | 24 | 24 | 0 | 0 | 0 | 0.125 |
| cfitsio | 23 | 19 | 3 | 1 | 0 | 0.539 |
| fitsio | 23 | 21 | 2 | 0 | 0 | 0.330 |
| fitsverify | 1 | 0 | 0 | 1 | 0 | 19.597 |
| fpack | 1 | 0 | 0 | 1 | 0 | 12.033 |
| funpack | 1 | 0 | 0 | 1 | 0 | 12.608 |
| imcopy | 1 | 0 | 0 | 1 | 0 | 22.786 |

## Per case (torchfits vs the fastest comparator)

| case | what | torchfits | fastest comparator | its time | ratio | 95% CI | floor | verdict |
|---|---|---|---|---|---|---|---|---|
| cli_header_300 | print a 300-card header (astropy fitsheader) | 117 ms | astropy | 300 ms | 0.390 | 0.37–0.42 | 24% | win |
| compressed_gzip2_int32 | GZIP_2 512x512 int32 | 1.18 ms | cfitsio | 3.2 ms | 0.368 | 0.35–0.38 | 5% | win |
| compressed_hcompress_int16 | HCOMPRESS_1 512x512 int16 | 2.32 ms | cfitsio | 6.85 ms | 0.338 | 0.33–0.36 | 5% | win |
| compressed_rice_int16 | RICE_1 1024x1024 int16 | 2.51 ms | cfitsio | 7.62 ms | 0.329 | 0.32–0.35 | 5% | win |
| compressed_write_gzip2_int16 | write GZIP_2 512x512 int16 | 6.98 ms | cfitsio | 21.2 ms | 0.330 | 0.31–0.35 | 5% | win |
| compressed_write_rice_int16 | write RICE_1 1024x1024 int16 | 5.66 ms | cfitsio | 10.7 ms | 0.530 | 0.50–0.60 | 5% | win |
| cutout_large_64 | 64x64 cutout of 2048x2048 float32 | 40.6 µs | cfitsio | 58.5 µs | 0.693 | 0.68–0.71 | 27% | win |
| cutout_rice_100 | 100x100 cutout of RICE 1024x1024 int16 | 345 µs | fitsio | 740 µs | 0.466 | 0.45–0.49 | 5% | win |
| header_300_cards | primary header, 300 cards | 121 µs | cfitsio | 49.9 µs | 2.417 | 2.37–2.51 | 5% | **loss** |
| image_cube_float32 | 16x256x256 float32 cube | 639 µs | cfitsio | 863 µs | 0.741 | 0.72–0.76 | 17% | win |
| image_large_float32 | 2048x2048 float32 (16 MB) | 4.36 ms | cfitsio | 5.55 ms | 0.785 | 0.66–0.84 | 20% | win |
| image_medium_float32 | 1024x1024 float32 | 602 µs | cfitsio | 812 µs | 0.741 | 0.72–0.76 | 17% | win |
| image_medium_uint8 | 1024x1024 uint8 | 107 µs | cfitsio | 115 µs | 0.932 | 0.88–1.00 | 17% | tie |
| image_mef_ext5 | MEF, read extension 5 of 8 | 26.6 µs | cfitsio | 51.9 µs | 0.513 | 0.50–0.53 | 7% | win |
| image_scaled_int16 | 1024x1024 int16, BSCALE/BZERO | 721 µs | cfitsio | 792 µs | 0.911 | 0.86–0.96 | 7% | win |
| image_small_int16 | 64x64 int16 | 20.9 µs | cfitsio | 20.5 µs | 1.018 | 1.01–1.03 | 7% | tie |
| image_write_float32 | write 1024x1024 float32 | 2.35 ms | cfitsio | 2.77 ms | 0.848 | 0.81–0.87 | 17% | win |
| loader_epoch_64 | DataLoader epoch, 64 x 64x64 float32 files | 2.42 ms | cfitsio | 2.48 ms | 0.972 | 0.94–1.04 | 11% | tie |
| table_large_projection | 200k rows, 2 of 8 cols | 679 µs | astropy | 3.81 ms | 0.178 | 0.15–0.20 | 9% | win |
| table_large_read | 200k rows x 8 cols | 1.58 ms | cfitsio | 5.57 ms | 0.284 | 0.23–0.34 | 9% | win |
| table_large_rows | 1k-row window of 200k | 41.9 µs | cfitsio | 69.2 µs | 0.605 | 0.59–0.62 | 7% | win |
| table_large_where | where MAG > 25 (~8% keep) on 200k rows | 1.04 ms | astropy | 4.31 ms | 0.242 | 0.22–0.27 | 32% | win |
| table_small_projection | 1k rows, 2 of 8 cols | 29.9 µs | cfitsio | 107 µs | 0.280 | 0.27–0.29 | 26% | win |
| table_small_read | 1k rows x 8 cols | 40.3 µs | cfitsio | 69.6 µs | 0.579 | 0.57–0.59 | 17% | win |
| cli_verify_mef | standard conformance of a 9-HDU MEF (fitsverify) | 110 ms | fitsverify | 5.63 ms | 19.597 | 19.02–20.78 | 24% | **loss** |
| cli_compress_rice | compress 1024x1024 int16 to RICE_1 (fpack) | 190 ms | fpack | 15.8 ms | 12.033 | 11.19–12.78 | 24% | **loss** |
| cli_decompress_rice | expand RICE_1 1024x1024 int16 (funpack) | 211 ms | funpack | 16.8 ms | 12.608 | 9.96–13.73 | 24% | **loss** |
| cli_cutout_large | 256x256 cutout of 2048x2048 float32 to a file (imcopy) | 163 ms | imcopy | 7.17 ms | 22.786 | 15.15–23.81 | 24% | **loss** |

## Earlier releases

Candidate against each release (win = the candidate is faster).

| release | version | cases | win | tie | regression | geomean ratio |
|---|---|---|---|---|---|---|
| r1.3.3 | 1.3.3 | 27 | 17 | 10 | 0 | 0.552 |

No regression beyond the noise floor.

## Deficits

Every case torchfits loses beyond the noise floor, against any comparator; causes and accepted reasons come from `benchmarks/baselines/deficit_causes.json`.

| case | vs | ratio | measured cause | accepted reason |
|---|---|---|---|---|
| cli_cutout_large | imcopy | 22.79 | Python CLI floor: interpreter start (~12 ms) + `torchfits.cli.main` imports with every subcommand module (~80 ms) + numpy and the torchfits I/O layer (~45 ms) = ~0.13 s per process before any work; no torch import since the torch-free CLI paths (torchfits 1.4.0); imcopy reads the 256x256 section in ~7 ms | yes for 1.4.0: same as cli_compress_rice (in process, torchfits.read_subset beats CFITSIO direct: cutout_large_64) |
| cli_verify_mef | fitsverify | 19.60 | no torch import here: interpreter start (~20 ms) + CLI module imports (~65 ms, python -X importtime) + the --strict structural walk in Python (~35 ms) against fitsverify's C binary (~5 ms) | Python CLI floor; per-file cost amortises with `torchfits verify -J` over many files |
| cli_decompress_rice | funpack | 12.61 | Python CLI floor: interpreter start (~12 ms) + `torchfits.cli.main` imports with every subcommand module (~80 ms) + numpy and the torchfits I/O layer (~45 ms) = ~0.13 s per process before any work; no torch import since the torch-free CLI paths (torchfits 1.4.0); funpack is a C binary (~17 ms) | yes for 1.4.0: same as cli_compress_rice |
| cli_compress_rice | fpack | 12.03 | Python CLI floor: interpreter start (~12 ms) + `torchfits.cli.main` imports with every subcommand module (~80 ms) + numpy and the torchfits I/O layer (~45 ms) = ~0.13 s per process before any work; no torch import since the torch-free CLI paths (torchfits 1.4.0); the RICE encode itself is ~10 ms. fpack is a C binary (~16 ms total) | yes for 1.4.0: a Python process cannot start in a C binary's 15 ms; per-file cost amortises with `torchfits compress -J` over many files or `torchfits.write(compress=...)` in process. lazy subcommand imports (~-50 ms) are planned before the final 1.4.0 |
| header_300_cards | cfitsio | 2.42 | the CFITSIO-direct arm returns ffhdr2str's raw 80-char card string without parsing; torchfits builds a typed Header from the 300 cards (it beats astropy and fitsio, which also parse) | yes: a raw string is the floor, not a parsed header |

## Arms not run

| case | arm | status | reason |
|---|---|---|---|
| cli_verify_mef | r1.3.3 | SKIPPED | this torchfits has no `verify` --strict |

## Comparators with no driver here

| comparator | why |
|---|---|
| STILTS | not on conda-forge (checked `pixi search stilts`); the decision limits comparators to conda-forge/PyPI packages. The jar and openjdk are fetchable, so a later release can add it as an opt-in lane |
| nom.tam.fits | Java, Maven-only; not on conda-forge or PyPI (outside the decision) |
| CCfits | conda-forge has ccfits 2.6, but a C++ driver needs a compiler toolchain in this env and CCfits is not in the 1.4.0 decision; CFITSIO direct covers the C ceiling it would measure |
| EleFits | not on conda-forge or PyPI |
| fitsio (Rust crate) / fitsrs | crates.io only (needs cargo); not on conda-forge or PyPI |
| FITSIO.jl | Julia package; outside the conda-forge/PyPI decision |

