# torchfits performance scorecard

Run `scorecard_linux_aarch64_20261206_070440` (standard suite, profile full), 2026-12-06T07:04:42+0000, Linux aarch64, 120.6 s. Candidate: torchfits 1.4.0rc4 (this env), torch 2.14.1.
Comparators: astropy 8.0.3; cfitsio 4.06 (libcfitsio.so.4.6.4); fitsio 1.4.2; fitsverify CFITSIO 4.06 (libcfitsio.so.4.6.4); fpack 1.7.0 (Dec 2013) CFITSIO version 4.060; funpack 1.7.0 (Dec 2013) CFITSIO version 4.060; imcopy CFITSIO 4.06 (libcfitsio.so.4.6.4).
Release `r1.3.3`: torchfits 1.3.3.

Verdicts: ratio = torchfits time / comparator time (below 1: torchfits faster), 95 % CI paired by round; **loss** when the ratio exceeds 1 + floor and the CI lies above 1, **win** when it is below 1 / (1 + floor) and the CI lies below 1, **tie** otherwise. Noise floor: `benchmarks/baselines/gate-noise-floor-linux-aarch64.csv` (same-session floors) × 1.5, never below 5%; cases the floor file has not measured use their domain's 90th percentile.

## Summary

30 cases scored against the fastest comparator: **24 win, 2 tie, 4 loss**; geomean ratio 0.611.

## Per comparator

| comparator | cases | win | tie | loss | not run | geomean ratio |
|---|---|---|---|---|---|---|
| astropy | 26 | 26 | 0 | 0 | 0 | 0.112 |
| cfitsio | 25 | 23 | 2 | 0 | 0 | 0.373 |
| fitsio | 25 | 25 | 0 | 0 | 0 | 0.253 |
| fitsverify | 1 | 0 | 0 | 1 | 0 | 15.739 |
| fpack | 1 | 0 | 0 | 1 | 0 | 7.626 |
| funpack | 1 | 0 | 0 | 1 | 0 | 6.864 |
| imcopy | 1 | 0 | 0 | 1 | 0 | 17.901 |

## Per case (torchfits vs the fastest comparator)

| case | what | torchfits | fastest comparator | its time | ratio | 95% CI | floor | verdict |
|---|---|---|---|---|---|---|---|---|
| cli_header_300 | print a 300-card header (astropy fitsheader) | 43.6 ms | astropy | 164 ms | 0.266 | 0.26–0.27 | 5% | win |
| compressed_gzip2_int32 | GZIP_2 512x512 int32 | 952 µs | cfitsio | 3.21 ms | 0.297 | 0.30–0.30 | 5% | win |
| compressed_hcompress_int16 | HCOMPRESS_1 512x512 int16 | 1.41 ms | cfitsio | 5.3 ms | 0.266 | 0.27–0.27 | 5% | win |
| compressed_rice_int16 | RICE_1 1024x1024 int16 | 800 µs | fitsio | 6.24 ms | 0.128 | 0.13–0.13 | 5% | win |
| compressed_write_gzip2_int16 | write GZIP_2 512x512 int16 | 5.67 ms | fitsio | 19 ms | 0.299 | 0.30–0.30 | 5% | win |
| compressed_write_rice_int16 | write RICE_1 1024x1024 int16 | 2.88 ms | fitsio | 8 ms | 0.360 | 0.36–0.38 | 5% | win |
| cutout_large_64 | 64x64 cutout of 2048x2048 float32 | 22.9 µs | fitsio | 73.4 µs | 0.311 | 0.31–0.31 | 19% | win |
| cutout_rice_100 | 100x100 cutout of RICE 1024x1024 int16 | 154 µs | fitsio | 606 µs | 0.254 | 0.25–0.26 | 5% | win |
| header_300_cards | primary header, 300 cards | 6.79 µs | cfitsio | 49.4 µs | 0.137 | 0.14–0.14 | 5% | win |
| image_cube_float32 | 16x256x256 float32 cube | 278 µs | cfitsio | 286 µs | 0.971 | 0.96–0.98 | 10% | tie |
| image_large_float32 | 2048x2048 float32 (16 MB) | 975 µs | cfitsio | 1.02 ms | 0.959 | 0.95–0.97 | 8% | tie |
| image_medium_float32 | 1024x1024 float32 | 266 µs | cfitsio | 288 µs | 0.924 | 0.91–0.94 | 8% | win |
| image_medium_uint8 | 1024x1024 uint8 | 54.7 µs | cfitsio | 59.7 µs | 0.916 | 0.91–0.92 | 5% | win |
| image_mef_ext5 | MEF, read extension 5 of 8 | 28.5 µs | cfitsio | 42.2 µs | 0.675 | 0.67–0.68 | 8% | win |
| image_scaled_int16 | 1024x1024 int16, BSCALE/BZERO | 196 µs | cfitsio | 759 µs | 0.259 | 0.26–0.26 | 5% | win |
| image_small_int16 | 64x64 int16 | 12.8 µs | fitsio | 19 µs | 0.672 | 0.67–0.67 | 9% | win |
| image_write_float32 | write 1024x1024 float32 | 1.18 ms | cfitsio | 1.55 ms | 0.760 | 0.75–0.77 | 8% | win |
| loader_epoch_64 | DataLoader epoch, 64 x 64x64 float32 files | 1.26 ms | fitsio | 1.52 ms | 0.829 | 0.82–0.83 | 5% | win |
| loader_workers_rice | DataLoader epoch, 4 persistent workers, 16 RICE 1024x1024 int16 files | 19.4 ms | fitsio | 32.7 ms | 0.594 | 0.57–0.61 | 5% | win |
| table_large_projection | 200k rows, 2 of 8 cols | 301 µs | astropy | 1.96 ms | 0.153 | 0.15–0.16 | 5% | win |
| table_large_read | 200k rows x 8 cols | 488 µs | cfitsio | 1.55 ms | 0.316 | 0.31–0.32 | 5% | win |
| table_large_rows | 1k-row window of 200k | 32.5 µs | cfitsio | 62.6 µs | 0.519 | 0.52–0.52 | 8% | win |
| table_large_where | where MAG > 25 (~8% keep) on 200k rows | 379 µs | astropy | 2.08 ms | 0.182 | 0.18–0.21 | 5% | win |
| table_narrow_read | 100k rows x 4 narrow cols | 122 µs | cfitsio | 317 µs | 0.385 | 0.38–0.39 | 6% | win |
| table_small_projection | 1k rows, 2 of 8 cols | 21.8 µs | fitsio | 77.9 µs | 0.280 | 0.28–0.28 | 5% | win |
| table_small_read | 1k rows x 8 cols | 30.3 µs | cfitsio | 62.8 µs | 0.483 | 0.48–0.49 | 5% | win |
| cli_verify_mef | standard conformance of a 9-HDU MEF (fitsverify) | 47.4 ms | fitsverify | 3.01 ms | 15.739 | 15.28–15.98 | 5% | **loss** |
| cli_compress_rice | compress 1024x1024 int16 to RICE_1 (fpack) | 79.2 ms | fpack | 10.4 ms | 7.626 | 7.54–7.80 | 5% | **loss** |
| cli_decompress_rice | expand RICE_1 1024x1024 int16 (funpack) | 79.3 ms | funpack | 11.6 ms | 6.864 | 6.82–6.98 | 5% | **loss** |
| cli_cutout_large | 256x256 cutout of 2048x2048 float32 to a file (imcopy) | 74.3 ms | imcopy | 4.15 ms | 17.901 | 17.29–18.25 | 5% | **loss** |

## Earlier releases

Candidate against each release (win = the candidate is faster).

| release | version | cases | win | tie | regression | geomean ratio |
|---|---|---|---|---|---|---|
| r1.3.3 | 1.3.3 | 29 | 24 | 5 | 0 | 0.422 |

No regression beyond the noise floor.

## Deficits

Every case torchfits loses beyond the noise floor, against any comparator; causes and accepted reasons come from `benchmarks/baselines/deficit_causes.json`.

| case | vs | ratio | measured cause | accepted reason |
|---|---|---|---|---|
| cli_cutout_large | imcopy | 17.90 | Python CLI floor (torchfits 1.4.0rc3, python -X importtime): interpreter start (~10 ms) + imports (~80 ms: numpy ~32 ms, torchfits.cli.common ~14 ms, the torchfits I/O layer and _C ~15 ms; subcommand modules load lazily and torch is never imported) = ~0.1 s per process before any work; imcopy reads the 256x256 section in ~7 ms | yes for 1.4.0: same as cli_compress_rice (in process, torchfits.read_subset beats CFITSIO direct: cutout_large_64) |
| cli_verify_mef | fitsverify | 15.74 | no torch import here: interpreter start (~20 ms) + CLI module imports (~65 ms, python -X importtime) + the --strict structural walk in Python (~35 ms) against fitsverify's C binary (~5 ms) | Python CLI floor; per-file cost amortises with `torchfits verify -J` over many files |
| cli_compress_rice | fpack | 7.63 | Python CLI floor (torchfits 1.4.0rc3, python -X importtime): interpreter start (~10 ms) + imports (~80 ms: numpy ~32 ms, torchfits.cli.common ~14 ms, the torchfits I/O layer and _C ~15 ms; subcommand modules load lazily and torch is never imported) = ~0.1 s per process before any work; the RICE encode itself is ~10 ms. fpack is a C binary (~16 ms total) | yes for 1.4.0: a Python process cannot start in a C binary's 15 ms; per-file cost amortises with `torchfits compress -J` over many files or `torchfits.write(compress=...)` in process |
| cli_decompress_rice | funpack | 6.86 | Python CLI floor (torchfits 1.4.0rc3, python -X importtime): interpreter start (~10 ms) + imports (~80 ms: numpy ~32 ms, torchfits.cli.common ~14 ms, the torchfits I/O layer and _C ~15 ms; subcommand modules load lazily and torch is never imported) = ~0.1 s per process before any work; funpack is a C binary (~17 ms) | yes for 1.4.0: same as cli_compress_rice |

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

