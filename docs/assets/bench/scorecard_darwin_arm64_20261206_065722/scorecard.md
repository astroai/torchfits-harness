# torchfits performance scorecard

Run `scorecard_darwin_arm64_rc4r12_20261206_065722` (standard suite, profile full), 2026-12-05T23:58:36-0700, Darwin arm64, 262.4 s. Candidate: torchfits 1.4.0rc4 (this env), torch 2.14.1.
Comparators: astropy 8.0.3; cfitsio 4.06 (libcfitsio.4.6.4.dylib); fitsio 1.4.2; fitsverify CFITSIO 4.06 (libcfitsio.4.6.4.dylib); fpack 1.7.0 (Dec 2013) CFITSIO version 4.060; funpack 1.7.0 (Dec 2013) CFITSIO version 4.060; imcopy CFITSIO 4.06 (libcfitsio.4.6.4.dylib).
Release `r1.3.3`: torchfits 1.3.3.

Verdicts: ratio = torchfits time / comparator time (below 1: torchfits faster), 95 % CI paired by round; **loss** when the ratio exceeds 1 + floor and the CI lies above 1, **win** when it is below 1 / (1 + floor) and the CI lies below 1, **tie** otherwise. Noise floor: `benchmarks/baselines/gate-noise-floor-darwin-arm64.csv` (same-session floors) × 1.5, never below 5%; cases the floor file has not measured use their domain's 90th percentile.

## Summary

30 cases scored against the fastest comparator: **23 win, 3 tie, 4 loss**; geomean ratio 0.581.

## Per comparator

| comparator | cases | win | tie | loss | not run | geomean ratio |
|---|---|---|---|---|---|---|
| astropy | 26 | 25 | 1 | 0 | 0 | 0.133 |
| cfitsio | 25 | 23 | 2 | 0 | 0 | 0.392 |
| fitsio | 25 | 24 | 1 | 0 | 0 | 0.264 |
| fitsverify | 1 | 0 | 0 | 1 | 0 | 4.578 |
| fpack | 1 | 0 | 0 | 1 | 0 | 4.628 |
| funpack | 1 | 0 | 0 | 1 | 0 | 3.996 |
| imcopy | 1 | 0 | 0 | 1 | 0 | 6.752 |

## Per case (torchfits vs the fastest comparator)

| case | what | torchfits | fastest comparator | its time | ratio | 95% CI | floor | verdict |
|---|---|---|---|---|---|---|---|---|
| cli_header_300 | print a 300-card header (astropy fitsheader) | 50.1 ms | astropy | 169 ms | 0.296 | 0.29–0.30 | 5% | win |
| compressed_gzip2_int32 | GZIP_2 512x512 int32 | 873 µs | cfitsio | 2.82 ms | 0.310 | 0.30–0.32 | 5% | win |
| compressed_hcompress_int16 | HCOMPRESS_1 512x512 int16 | 1.56 ms | fitsio | 5.31 ms | 0.294 | 0.29–0.30 | 5% | win |
| compressed_rice_int16 | RICE_1 1024x1024 int16 | 1.04 ms | cfitsio | 5.88 ms | 0.176 | 0.17–0.18 | 5% | win |
| compressed_write_gzip2_int16 | write GZIP_2 512x512 int16 | 6.16 ms | cfitsio | 18.2 ms | 0.339 | 0.34–0.34 | 6% | win |
| compressed_write_rice_int16 | write RICE_1 1024x1024 int16 | 6.2 ms | cfitsio | 7.9 ms | 0.785 | 0.78–0.80 | 5% | win |
| cutout_large_64 | 64x64 cutout of 2048x2048 float32 | 62.2 µs | cfitsio | 143 µs | 0.435 | 0.43–0.44 | 6% | win |
| cutout_rice_100 | 100x100 cutout of RICE 1024x1024 int16 | 454 µs | cfitsio | 593 µs | 0.766 | 0.76–0.79 | 5% | win |
| header_300_cards | primary header, 300 cards | 7.62 µs | cfitsio | 70.5 µs | 0.108 | 0.11–0.11 | 5% | win |
| image_cube_float32 | 16x256x256 float32 cube | 217 µs | cfitsio | 398 µs | 0.545 | 0.53–0.57 | 9% | win |
| image_large_float32 | 2048x2048 float32 (16 MB) | 1.68 ms | cfitsio | 1.69 ms | 0.992 | 0.97–1.01 | 5% | tie |
| image_medium_float32 | 1024x1024 float32 | 212 µs | cfitsio | 390 µs | 0.544 | 0.53–0.56 | 5% | win |
| image_medium_uint8 | 1024x1024 uint8 | 64.4 µs | cfitsio | 69.3 µs | 0.929 | 0.91–0.97 | 11% | tie |
| image_mef_ext5 | MEF, read extension 5 of 8 | 52 µs | cfitsio | 66.4 µs | 0.782 | 0.76–0.80 | 18% | win |
| image_scaled_int16 | 1024x1024 int16, BSCALE/BZERO | 251 µs | cfitsio | 543 µs | 0.462 | 0.45–0.48 | 5% | win |
| image_small_int16 | 64x64 int16 | 38.4 µs | cfitsio | 46 µs | 0.836 | 0.81–0.85 | 5% | win |
| image_write_float32 | write 1024x1024 float32 | 4.17 ms | astropy | 5.48 ms | 0.761 | 0.51–1.00 | 5% | tie |
| loader_epoch_64 | DataLoader epoch, 64 x 64x64 float32 files | 2.84 ms | fitsio | 3.23 ms | 0.879 | 0.87–0.89 | 5% | win |
| loader_workers_rice | DataLoader epoch, 4 persistent workers, 16 RICE 1024x1024 int16 files | 13.5 ms | fitsio | 28.1 ms | 0.480 | 0.46–0.50 | 5% | win |
| table_large_projection | 200k rows, 2 of 8 cols | 331 µs | astropy | 2.21 ms | 0.150 | 0.15–0.15 | 5% | win |
| table_large_read | 200k rows x 8 cols | 741 µs | cfitsio | 1.92 ms | 0.385 | 0.37–0.39 | 5% | win |
| table_large_rows | 1k-row window of 200k | 35.7 µs | cfitsio | 87.6 µs | 0.408 | 0.40–0.42 | 5% | win |
| table_large_where | where MAG > 25 (~8% keep) on 200k rows | 403 µs | astropy | 2.18 ms | 0.184 | 0.18–0.19 | 27% | win |
| table_narrow_read | 100k rows x 4 narrow cols | 129 µs | cfitsio | 332 µs | 0.388 | 0.38–0.40 | 21% | win |
| table_small_projection | 1k rows, 2 of 8 cols | 22.6 µs | fitsio | 118 µs | 0.191 | 0.19–0.21 | 15% | win |
| table_small_read | 1k rows x 8 cols | 34 µs | cfitsio | 91.9 µs | 0.370 | 0.36–0.38 | 5% | win |
| cli_verify_mef | standard conformance of a 9-HDU MEF (fitsverify) | 54.1 ms | fitsverify | 11.8 ms | 4.578 | 4.55–4.64 | 5% | **loss** |
| cli_compress_rice | compress 1024x1024 int16 to RICE_1 (fpack) | 93.4 ms | fpack | 20.2 ms | 4.628 | 4.47–4.71 | 5% | **loss** |
| cli_decompress_rice | expand RICE_1 1024x1024 int16 (funpack) | 92.1 ms | funpack | 23.1 ms | 3.996 | 3.84–4.13 | 7% | **loss** |
| cli_cutout_large | 256x256 cutout of 2048x2048 float32 to a file (imcopy) | 86.8 ms | imcopy | 12.9 ms | 6.752 | 6.56–6.99 | 5% | **loss** |

## Earlier releases

Candidate against each release (win = the candidate is faster).

| release | version | cases | win | tie | regression | geomean ratio |
|---|---|---|---|---|---|---|
| r1.3.3 | 1.3.3 | 29 | 26 | 3 | 0 | 0.450 |

No regression beyond the noise floor.

## Deficits

Every case torchfits loses beyond the noise floor, against any comparator; causes and accepted reasons come from `benchmarks/baselines/deficit_causes.json`.

| case | vs | ratio | measured cause | accepted reason |
|---|---|---|---|---|
| cli_cutout_large | imcopy | 6.75 | Python CLI floor (torchfits 1.4.0rc3, python -X importtime): interpreter start (~10 ms) + imports (~80 ms: numpy ~32 ms, torchfits.cli.common ~14 ms, the torchfits I/O layer and _C ~15 ms; subcommand modules load lazily and torch is never imported) = ~0.1 s per process before any work; imcopy reads the 256x256 section in ~7 ms | yes for 1.4.0: same as cli_compress_rice (in process, torchfits.read_subset beats CFITSIO direct: cutout_large_64) |
| cli_compress_rice | fpack | 4.63 | Python CLI floor (torchfits 1.4.0rc3, python -X importtime): interpreter start (~10 ms) + imports (~80 ms: numpy ~32 ms, torchfits.cli.common ~14 ms, the torchfits I/O layer and _C ~15 ms; subcommand modules load lazily and torch is never imported) = ~0.1 s per process before any work; the RICE encode itself is ~10 ms. fpack is a C binary (~16 ms total) | yes for 1.4.0: a Python process cannot start in a C binary's 15 ms; per-file cost amortises with `torchfits compress -J` over many files or `torchfits.write(compress=...)` in process |
| cli_verify_mef | fitsverify | 4.58 | no torch import here: interpreter start (~20 ms) + CLI module imports (~65 ms, python -X importtime) + the --strict structural walk in Python (~35 ms) against fitsverify's C binary (~5 ms) | Python CLI floor; per-file cost amortises with `torchfits verify -J` over many files |
| cli_decompress_rice | funpack | 4.00 | Python CLI floor (torchfits 1.4.0rc3, python -X importtime): interpreter start (~10 ms) + imports (~80 ms: numpy ~32 ms, torchfits.cli.common ~14 ms, the torchfits I/O layer and _C ~15 ms; subcommand modules load lazily and torch is never imported) = ~0.1 s per process before any work; funpack is a C binary (~17 ms) | yes for 1.4.0: same as cli_compress_rice |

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

