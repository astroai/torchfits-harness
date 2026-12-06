# torchfits performance scorecard

Run `scorecard_linux_x86_64_20261206_065747` (standard suite, profile full), 2026-12-06T06:57:51+0000, Linux x86_64, 200.0 s. Candidate: torchfits 1.4.0rc4 (this env), torch 2.14.1.
Comparators: astropy 8.0.3; cfitsio 4.06 (libcfitsio.so.4.6.4); fitsio 1.4.2; fitsverify CFITSIO 4.06 (libcfitsio.so.4.6.4); fpack 1.7.0 (Dec 2013) CFITSIO version 4.060; funpack 1.7.0 (Dec 2013) CFITSIO version 4.060; imcopy CFITSIO 4.06 (libcfitsio.so.4.6.4).
Release `r1.3.3`: torchfits 1.3.3.

Verdicts: ratio = torchfits time / comparator time (below 1: torchfits faster), 95 % CI paired by round; **loss** when the ratio exceeds 1 + floor and the CI lies above 1, **win** when it is below 1 / (1 + floor) and the CI lies below 1, **tie** otherwise. Noise floor: `benchmarks/baselines/gate-noise-floor-linux-x86_64.csv` (same-session floors) × 1.5, never below 5%; cases the floor file has not measured use their domain's 90th percentile.

## Summary

30 cases scored against the fastest comparator: **23 win, 3 tie, 4 loss**; geomean ratio 0.722.

## Per comparator

| comparator | cases | win | tie | loss | not run | geomean ratio |
|---|---|---|---|---|---|---|
| astropy | 26 | 26 | 0 | 0 | 0 | 0.123 |
| cfitsio | 25 | 22 | 3 | 0 | 0 | 0.456 |
| fitsio | 25 | 25 | 0 | 0 | 0 | 0.290 |
| fitsverify | 1 | 0 | 0 | 1 | 0 | 13.819 |
| fpack | 1 | 0 | 0 | 1 | 0 | 7.846 |
| funpack | 1 | 0 | 0 | 1 | 0 | 8.333 |
| imcopy | 1 | 0 | 0 | 1 | 0 | 18.016 |

## Per case (torchfits vs the fastest comparator)

| case | what | torchfits | fastest comparator | its time | ratio | 95% CI | floor | verdict |
|---|---|---|---|---|---|---|---|---|
| cli_header_300 | print a 300-card header (astropy fitsheader) | 75 ms | astropy | 297 ms | 0.253 | 0.25–0.26 | 24% | win |
| compressed_gzip2_int32 | GZIP_2 512x512 int32 | 1.78 ms | cfitsio | 4.22 ms | 0.421 | 0.42–0.42 | 5% | win |
| compressed_hcompress_int16 | HCOMPRESS_1 512x512 int16 | 2.62 ms | fitsio | 7.31 ms | 0.358 | 0.36–0.36 | 5% | win |
| compressed_rice_int16 | RICE_1 1024x1024 int16 | 2.27 ms | cfitsio | 7.92 ms | 0.287 | 0.29–0.29 | 5% | win |
| compressed_write_gzip2_int16 | write GZIP_2 512x512 int16 | 10.3 ms | fitsio | 24.6 ms | 0.419 | 0.42–0.42 | 5% | win |
| compressed_write_rice_int16 | write RICE_1 1024x1024 int16 | 5.95 ms | cfitsio | 12.6 ms | 0.473 | 0.47–0.51 | 5% | win |
| cutout_large_64 | 64x64 cutout of 2048x2048 float32 | 82.3 µs | cfitsio | 171 µs | 0.481 | 0.47–0.49 | 27% | win |
| cutout_rice_100 | 100x100 cutout of RICE 1024x1024 int16 | 413 µs | cfitsio | 825 µs | 0.501 | 0.50–0.50 | 5% | win |
| header_300_cards | primary header, 300 cards | 11.6 µs | cfitsio | 80.8 µs | 0.143 | 0.14–0.14 | 5% | win |
| image_cube_float32 | 16x256x256 float32 cube | 300 µs | cfitsio | 664 µs | 0.452 | 0.45–0.46 | 17% | win |
| image_large_float32 | 2048x2048 float32 (16 MB) | 1.51 ms | cfitsio | 2.91 ms | 0.518 | 0.51–0.54 | 20% | win |
| image_medium_float32 | 1024x1024 float32 | 312 µs | cfitsio | 666 µs | 0.469 | 0.46–0.48 | 17% | win |
| image_medium_uint8 | 1024x1024 uint8 | 93.9 µs | cfitsio | 96.9 µs | 0.969 | 0.93–1.00 | 17% | tie |
| image_mef_ext5 | MEF, read extension 5 of 8 | 62.1 µs | cfitsio | 107 µs | 0.580 | 0.57–0.59 | 7% | win |
| image_scaled_int16 | 1024x1024 int16, BSCALE/BZERO | 377 µs | cfitsio | 723 µs | 0.522 | 0.51–0.54 | 7% | win |
| image_small_int16 | 64x64 int16 | 34.1 µs | cfitsio | 49.1 µs | 0.695 | 0.69–0.70 | 7% | win |
| image_write_float32 | write 1024x1024 float32 | 1.87 ms | astropy | 2.9 ms | 0.648 | 0.63–0.65 | 17% | win |
| loader_epoch_64 | DataLoader epoch, 64 x 64x64 float32 files | 3.1 ms | cfitsio | 4.35 ms | 0.714 | 0.71–0.72 | 11% | win |
| loader_workers_rice | DataLoader epoch, 4 persistent workers, 16 RICE 1024x1024 int16 files | 50.5 ms | cfitsio | 56 ms | 0.901 | 0.90–0.90 | 11% | tie |
| table_large_projection | 200k rows, 2 of 8 cols | 750 µs | astropy | 3.75 ms | 0.200 | 0.20–0.20 | 9% | win |
| table_large_read | 200k rows x 8 cols | 1.51 ms | cfitsio | 1.85 ms | 0.814 | 0.78–0.84 | 9% | win |
| table_large_rows | 1k-row window of 200k | 85.5 µs | cfitsio | 134 µs | 0.639 | 0.64–0.64 | 7% | win |
| table_large_where | where MAG > 25 (~8% keep) on 200k rows | 816 µs | astropy | 3.93 ms | 0.208 | 0.20–0.21 | 32% | win |
| table_narrow_read | 100k rows x 4 narrow cols | 336 µs | cfitsio | 300 µs | 1.119 | 1.11–1.13 | 26% | tie |
| table_small_projection | 1k rows, 2 of 8 cols | 67.7 µs | cfitsio | 198 µs | 0.343 | 0.34–0.34 | 26% | win |
| table_small_read | 1k rows x 8 cols | 82.1 µs | cfitsio | 137 µs | 0.598 | 0.59–0.60 | 17% | win |
| cli_verify_mef | standard conformance of a 9-HDU MEF (fitsverify) | 82.8 ms | fitsverify | 5.99 ms | 13.819 | 13.70–14.06 | 24% | **loss** |
| cli_compress_rice | compress 1024x1024 int16 to RICE_1 (fpack) | 146 ms | fpack | 18.6 ms | 7.846 | 7.67–7.94 | 24% | **loss** |
| cli_decompress_rice | expand RICE_1 1024x1024 int16 (funpack) | 146 ms | funpack | 17.5 ms | 8.333 | 7.98–8.46 | 24% | **loss** |
| cli_cutout_large | 256x256 cutout of 2048x2048 float32 to a file (imcopy) | 136 ms | imcopy | 7.53 ms | 18.016 | 17.76–18.96 | 24% | **loss** |

## Earlier releases

Candidate against each release (win = the candidate is faster).

| release | version | cases | win | tie | regression | geomean ratio |
|---|---|---|---|---|---|---|
| r1.3.3 | 1.3.3 | 29 | 22 | 7 | 0 | 0.481 |

No regression beyond the noise floor.

## Deficits

Every case torchfits loses beyond the noise floor, against any comparator; causes and accepted reasons come from `benchmarks/baselines/deficit_causes.json`.

| case | vs | ratio | measured cause | accepted reason |
|---|---|---|---|---|
| cli_cutout_large | imcopy | 18.02 | Python CLI floor (torchfits 1.4.0rc3, python -X importtime): interpreter start (~10 ms) + imports (~80 ms: numpy ~32 ms, torchfits.cli.common ~14 ms, the torchfits I/O layer and _C ~15 ms; subcommand modules load lazily and torch is never imported) = ~0.1 s per process before any work; imcopy reads the 256x256 section in ~7 ms | yes for 1.4.0: same as cli_compress_rice (in process, torchfits.read_subset beats CFITSIO direct: cutout_large_64) |
| cli_verify_mef | fitsverify | 13.82 | no torch import here: interpreter start (~20 ms) + CLI module imports (~65 ms, python -X importtime) + the --strict structural walk in Python (~35 ms) against fitsverify's C binary (~5 ms) | Python CLI floor; per-file cost amortises with `torchfits verify -J` over many files |
| cli_decompress_rice | funpack | 8.33 | Python CLI floor (torchfits 1.4.0rc3, python -X importtime): interpreter start (~10 ms) + imports (~80 ms: numpy ~32 ms, torchfits.cli.common ~14 ms, the torchfits I/O layer and _C ~15 ms; subcommand modules load lazily and torch is never imported) = ~0.1 s per process before any work; funpack is a C binary (~17 ms) | yes for 1.4.0: same as cli_compress_rice |
| cli_compress_rice | fpack | 7.85 | Python CLI floor (torchfits 1.4.0rc3, python -X importtime): interpreter start (~10 ms) + imports (~80 ms: numpy ~32 ms, torchfits.cli.common ~14 ms, the torchfits I/O layer and _C ~15 ms; subcommand modules load lazily and torch is never imported) = ~0.1 s per process before any work; the RICE encode itself is ~10 ms. fpack is a C binary (~16 ms total) | yes for 1.4.0: a Python process cannot start in a C binary's 15 ms; per-file cost amortises with `torchfits compress -J` over many files or `torchfits.write(compress=...)` in process |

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

