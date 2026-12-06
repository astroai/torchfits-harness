# torchfits performance scorecard

Run `scorecard_linux_x86_64_lanes_rc4r12_scorecard_b_20261206_065611-cpu` (standard suite, profile full), 2026-12-06T09:43:44+0000, Linux x86_64, 245.8 s. Candidate: torchfits 1.4.0rc4 (this env), torch 2.14.1.
Comparators: astropy 8.0.3; cfitsio 4.06 (libcfitsio.so.4.6.4); fitsio 1.4.2; fitsverify CFITSIO 4.06 (libcfitsio.so.4.6.4); fpack 1.7.0 (Dec 2013) CFITSIO version 4.060; funpack 1.7.0 (Dec 2013) CFITSIO version 4.060; imcopy CFITSIO 4.06 (libcfitsio.so.4.6.4).
Release `r1.3.3`: torchfits 1.3.3.

Verdicts: ratio = torchfits time / comparator time (below 1: torchfits faster), 95 % CI paired by round; **loss** when the ratio exceeds 1 + floor and the CI lies above 1, **win** when it is below 1 / (1 + floor) and the CI lies below 1, **tie** otherwise. Noise floor: `/scratch/torchfits-harness/lanes_rc4r12_scorecard_b_20261206_065611-cpu/gate-noise-floor-linux-x86_64.csv` (same-session floors) × 1.5, never below 5%; cases the floor file has not measured use their domain's 90th percentile.

## Summary

30 cases scored against the fastest comparator: **25 win, 1 tie, 4 loss**; geomean ratio 0.653.

## Per comparator

| comparator | cases | win | tie | loss | not run | geomean ratio |
|---|---|---|---|---|---|---|
| astropy | 26 | 26 | 0 | 0 | 0 | 0.109 |
| cfitsio | 25 | 24 | 1 | 0 | 0 | 0.436 |
| fitsio | 25 | 24 | 1 | 0 | 0 | 0.284 |
| fitsverify | 1 | 0 | 0 | 1 | 0 | 11.804 |
| fpack | 1 | 0 | 0 | 1 | 0 | 5.218 |
| funpack | 1 | 0 | 0 | 1 | 0 | 5.038 |
| imcopy | 1 | 0 | 0 | 1 | 0 | 12.602 |

## Per case (torchfits vs the fastest comparator)

| case | what | torchfits | fastest comparator | its time | ratio | 95% CI | floor | verdict |
|---|---|---|---|---|---|---|---|---|
| cli_header_300 | print a 300-card header (astropy fitsheader) | 164 ms | astropy | 459 ms | 0.356 | 0.35–0.36 | 5% | win |
| compressed_gzip2_int32 | GZIP_2 512x512 int32 | 1.97 ms | cfitsio | 5.43 ms | 0.363 | 0.36–0.37 | 11% | win |
| compressed_hcompress_int16 | HCOMPRESS_1 512x512 int16 | 4.24 ms | fitsio | 11 ms | 0.385 | 0.38–0.39 | 5% | win |
| compressed_rice_int16 | RICE_1 1024x1024 int16 | 2.66 ms | fitsio | 11.4 ms | 0.234 | 0.23–0.23 | 6% | win |
| compressed_write_gzip2_int16 | write GZIP_2 512x512 int16 | 15.6 ms | fitsio | 34.2 ms | 0.457 | 0.44–0.48 | 5% | win |
| compressed_write_rice_int16 | write RICE_1 1024x1024 int16 | 17.8 ms | cfitsio | 17.1 ms | 1.043 | 1.03–1.06 | 5% | tie |
| cutout_large_64 | 64x64 cutout of 2048x2048 float32 | 64.2 µs | cfitsio | 107 µs | 0.603 | 0.59–0.61 | 15% | win |
| cutout_rice_100 | 100x100 cutout of RICE 1024x1024 int16 | 438 µs | cfitsio | 1.14 ms | 0.383 | 0.38–0.39 | 5% | win |
| header_300_cards | primary header, 300 cards | 12.3 µs | cfitsio | 70.5 µs | 0.175 | 0.17–0.18 | 26% | win |
| image_cube_float32 | 16x256x256 float32 cube | 686 µs | cfitsio | 1.01 ms | 0.676 | 0.67–0.68 | 5% | win |
| image_large_float32 | 2048x2048 float32 (16 MB) | 2.64 ms | cfitsio | 3.9 ms | 0.677 | 0.67–0.68 | 5% | win |
| image_medium_float32 | 1024x1024 float32 | 683 µs | cfitsio | 1.01 ms | 0.678 | 0.68–0.68 | 5% | win |
| image_medium_uint8 | 1024x1024 uint8 | 126 µs | cfitsio | 139 µs | 0.903 | 0.90–0.91 | 6% | win |
| image_mef_ext5 | MEF, read extension 5 of 8 | 46.3 µs | cfitsio | 87.7 µs | 0.528 | 0.53–0.53 | 7% | win |
| image_scaled_int16 | 1024x1024 int16, BSCALE/BZERO | 415 µs | cfitsio | 1.07 ms | 0.386 | 0.38–0.39 | 5% | win |
| image_small_int16 | 64x64 int16 | 22.3 µs | fitsio | 32.2 µs | 0.693 | 0.69–0.70 | 6% | win |
| image_write_float32 | write 1024x1024 float32 | 2.96 ms | cfitsio | 3.18 ms | 0.933 | 0.90–0.95 | 5% | win |
| loader_epoch_64 | DataLoader epoch, 64 x 64x64 float32 files | 2.65 ms | fitsio | 3.17 ms | 0.837 | 0.83–0.85 | 6% | win |
| loader_workers_rice | DataLoader epoch, 4 persistent workers, 16 RICE 1024x1024 int16 files | 80.9 ms | cfitsio | 126 ms | 0.641 | 0.62–0.65 | 6% | win |
| table_large_projection | 200k rows, 2 of 8 cols | 774 µs | astropy | 5.8 ms | 0.134 | 0.13–0.14 | 5% | win |
| table_large_read | 200k rows x 8 cols | 1.31 ms | cfitsio | 7.75 ms | 0.169 | 0.17–0.17 | 147% | win |
| table_large_rows | 1k-row window of 200k | 60.1 µs | cfitsio | 114 µs | 0.527 | 0.52–0.53 | 15% | win |
| table_large_where | where MAG > 25 (~8% keep) on 200k rows | 1.54 ms | astropy | 5.64 ms | 0.274 | 0.24–0.28 | 9% | win |
| table_narrow_read | 100k rows x 4 narrow cols | 334 µs | cfitsio | 726 µs | 0.460 | 0.45–0.47 | 5% | win |
| table_small_projection | 1k rows, 2 of 8 cols | 38.6 µs | cfitsio | 174 µs | 0.221 | 0.22–0.22 | 9% | win |
| table_small_read | 1k rows x 8 cols | 56.7 µs | cfitsio | 115 µs | 0.494 | 0.49–0.50 | 9% | win |
| cli_verify_mef | standard conformance of a 9-HDU MEF (fitsverify) | 171 ms | fitsverify | 14.5 ms | 11.804 | 11.62–12.18 | 5% | **loss** |
| cli_compress_rice | compress 1024x1024 int16 to RICE_1 (fpack) | 273 ms | fpack | 52.3 ms | 5.218 | 5.09–5.47 | 5% | **loss** |
| cli_decompress_rice | expand RICE_1 1024x1024 int16 (funpack) | 255 ms | funpack | 50.6 ms | 5.038 | 4.96–5.07 | 6% | **loss** |
| cli_cutout_large | 256x256 cutout of 2048x2048 float32 to a file (imcopy) | 246 ms | imcopy | 19.5 ms | 12.602 | 11.88–13.07 | 5% | **loss** |

## Earlier releases

Candidate against each release (win = the candidate is faster).

| release | version | cases | win | tie | regression | geomean ratio |
|---|---|---|---|---|---|---|
| r1.3.3 | 1.3.3 | 29 | 24 | 5 | 0 | 0.486 |

No regression beyond the noise floor.

## Deficits

Every case torchfits loses beyond the noise floor, against any comparator; causes and accepted reasons come from `benchmarks/baselines/deficit_causes.json`.

| case | vs | ratio | measured cause | accepted reason |
|---|---|---|---|---|
| cli_cutout_large | imcopy | 12.60 | Python CLI floor (torchfits 1.4.0rc3, python -X importtime): interpreter start (~10 ms) + imports (~80 ms: numpy ~32 ms, torchfits.cli.common ~14 ms, the torchfits I/O layer and _C ~15 ms; subcommand modules load lazily and torch is never imported) = ~0.1 s per process before any work; imcopy reads the 256x256 section in ~7 ms | yes for 1.4.0: same as cli_compress_rice (in process, torchfits.read_subset beats CFITSIO direct: cutout_large_64) |
| cli_verify_mef | fitsverify | 11.80 | no torch import here: interpreter start (~20 ms) + CLI module imports (~65 ms, python -X importtime) + the --strict structural walk in Python (~35 ms) against fitsverify's C binary (~5 ms) | Python CLI floor; per-file cost amortises with `torchfits verify -J` over many files |
| cli_compress_rice | fpack | 5.22 | Python CLI floor (torchfits 1.4.0rc3, python -X importtime): interpreter start (~10 ms) + imports (~80 ms: numpy ~32 ms, torchfits.cli.common ~14 ms, the torchfits I/O layer and _C ~15 ms; subcommand modules load lazily and torch is never imported) = ~0.1 s per process before any work; the RICE encode itself is ~10 ms. fpack is a C binary (~16 ms total) | yes for 1.4.0: a Python process cannot start in a C binary's 15 ms; per-file cost amortises with `torchfits compress -J` over many files or `torchfits.write(compress=...)` in process |
| cli_decompress_rice | funpack | 5.04 | Python CLI floor (torchfits 1.4.0rc3, python -X importtime): interpreter start (~10 ms) + imports (~80 ms: numpy ~32 ms, torchfits.cli.common ~14 ms, the torchfits I/O layer and _C ~15 ms; subcommand modules load lazily and torch is never imported) = ~0.1 s per process before any work; funpack is a C binary (~17 ms) | yes for 1.4.0: same as cli_compress_rice |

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

