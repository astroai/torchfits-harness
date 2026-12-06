# torchfits performance scorecard

Run `scorecard_linux_x86_64_lanes_rc4r11_scorecard_b_20261206_030421-cpu` (standard suite, profile full), 2026-12-06T03:18:31+0000, Linux x86_64, 305.6 s. Candidate: torchfits 1.4.0rc4 (this env), torch 2.14.1.
Comparators: astropy 8.0.3; cfitsio 4.06 (libcfitsio.so.4.6.4); fitsio 1.4.2; fitsverify CFITSIO 4.06 (libcfitsio.so.4.6.4); fpack 1.7.0 (Dec 2013) CFITSIO version 4.060; funpack 1.7.0 (Dec 2013) CFITSIO version 4.060; imcopy CFITSIO 4.06 (libcfitsio.so.4.6.4).
Release `r1.3.3`: torchfits 1.3.3.

Verdicts: ratio = torchfits time / comparator time (below 1: torchfits faster), 95 % CI paired by round; **loss** when the ratio exceeds 1 + floor and the CI lies above 1, **win** when it is below 1 / (1 + floor) and the CI lies below 1, **tie** otherwise. Noise floor: `/scratch/torchfits-harness/lanes_rc4r11_scorecard_b_20261206_030421-cpu/gate-noise-floor-linux-x86_64.csv` (same-session floors) × 1.5, never below 5%; cases the floor file has not measured use their domain's 90th percentile.

## Summary

30 cases scored against the fastest comparator: **23 win, 2 tie, 5 loss**; geomean ratio 0.664.

## Per comparator

| comparator | cases | win | tie | loss | not run | geomean ratio |
|---|---|---|---|---|---|---|
| astropy | 26 | 26 | 0 | 0 | 0 | 0.115 |
| cfitsio | 25 | 23 | 1 | 1 | 0 | 0.421 |
| fitsio | 25 | 23 | 2 | 0 | 0 | 0.285 |
| fitsverify | 1 | 0 | 0 | 1 | 0 | 10.889 |
| fpack | 1 | 0 | 0 | 1 | 0 | 5.208 |
| funpack | 1 | 0 | 0 | 1 | 0 | 4.876 |
| imcopy | 1 | 0 | 0 | 1 | 0 | 11.489 |

## Per case (torchfits vs the fastest comparator)

| case | what | torchfits | fastest comparator | its time | ratio | 95% CI | floor | verdict |
|---|---|---|---|---|---|---|---|---|
| cli_header_300 | print a 300-card header (astropy fitsheader) | 157 ms | astropy | 424 ms | 0.371 | 0.37–0.42 | 5% | win |
| compressed_gzip2_int32 | GZIP_2 512x512 int32 | 1.94 ms | fitsio | 6.1 ms | 0.317 | 0.31–0.33 | 5% | win |
| compressed_hcompress_int16 | HCOMPRESS_1 512x512 int16 | 3.55 ms | fitsio | 11 ms | 0.324 | 0.32–0.35 | 10% | win |
| compressed_rice_int16 | RICE_1 1024x1024 int16 | 2.67 ms | fitsio | 12.6 ms | 0.212 | 0.15–0.24 | 8% | win |
| compressed_write_gzip2_int16 | write GZIP_2 512x512 int16 | 15.3 ms | fitsio | 34.2 ms | 0.448 | 0.44–0.46 | 9% | win |
| compressed_write_rice_int16 | write RICE_1 1024x1024 int16 | 17.1 ms | fitsio | 16.9 ms | 1.015 | 0.99–1.05 | 6% | tie |
| cutout_large_64 | 64x64 cutout of 2048x2048 float32 | 96.9 µs | cfitsio | 108 µs | 0.900 | 0.87–0.92 | 5% | win |
| cutout_rice_100 | 100x100 cutout of RICE 1024x1024 int16 | 482 µs | cfitsio | 1.24 ms | 0.388 | 0.33–0.40 | 7% | win |
| header_300_cards | primary header, 300 cards | 13.3 µs | cfitsio | 108 µs | 0.124 | 0.12–0.14 | 41% | win |
| image_cube_float32 | 16x256x256 float32 cube | 991 µs | cfitsio | 1.52 ms | 0.652 | 0.63–0.66 | 6% | win |
| image_large_float32 | 2048x2048 float32 (16 MB) | 6.77 ms | cfitsio | 7.61 ms | 0.890 | 0.75–0.93 | 5% | win |
| image_medium_float32 | 1024x1024 float32 | 994 µs | cfitsio | 1.12 ms | 0.884 | 0.70–0.94 | 8% | win |
| image_medium_uint8 | 1024x1024 uint8 | 185 µs | cfitsio | 207 µs | 0.895 | 0.86–0.90 | 10% | win |
| image_mef_ext5 | MEF, read extension 5 of 8 | 70.2 µs | cfitsio | 86.5 µs | 0.812 | 0.78–0.82 | 41% | tie |
| image_scaled_int16 | 1024x1024 int16, BSCALE/BZERO | 425 µs | cfitsio | 1.11 ms | 0.382 | 0.28–0.40 | 5% | win |
| image_small_int16 | 64x64 int16 | 29.8 µs | cfitsio | 34.2 µs | 0.871 | 0.65–0.94 | 14% | win |
| image_write_float32 | write 1024x1024 float32 | 5.34 ms | cfitsio | 3.96 ms | 1.349 | 1.31–1.42 | 8% | **loss** |
| loader_epoch_64 | DataLoader epoch, 64 x 64x64 float32 files | 2.47 ms | fitsio | 5.36 ms | 0.462 | 0.45–0.60 | 5% | win |
| loader_workers_rice | DataLoader epoch, 4 persistent workers, 16 RICE 1024x1024 int16 files | 70.2 ms | fitsio | 127 ms | 0.551 | 0.52–0.56 | 5% | win |
| table_large_projection | 200k rows, 2 of 8 cols | 631 µs | cfitsio | 7.12 ms | 0.089 | 0.09–0.09 | 27% | win |
| table_large_read | 200k rows x 8 cols | 2.6 ms | cfitsio | 6.6 ms | 0.394 | 0.35–0.40 | 31% | win |
| table_large_rows | 1k-row window of 200k | 85.5 µs | cfitsio | 161 µs | 0.530 | 0.51–0.69 | 5% | win |
| table_large_where | where MAG > 25 (~8% keep) on 200k rows | 1.59 ms | fitsio | 8.55 ms | 0.186 | 0.18–0.20 | 9% | win |
| table_narrow_read | 100k rows x 4 narrow cols | 399 µs | cfitsio | 612 µs | 0.651 | 0.56–0.67 | 6% | win |
| table_small_projection | 1k rows, 2 of 8 cols | 54.2 µs | cfitsio | 262 µs | 0.207 | 0.20–0.21 | 9% | win |
| table_small_read | 1k rows x 8 cols | 78.5 µs | cfitsio | 169 µs | 0.466 | 0.45–0.48 | 6% | win |
| cli_verify_mef | standard conformance of a 9-HDU MEF (fitsverify) | 168 ms | fitsverify | 15.4 ms | 10.889 | 10.59–10.96 | 5% | **loss** |
| cli_compress_rice | compress 1024x1024 int16 to RICE_1 (fpack) | 268 ms | fpack | 51.5 ms | 5.208 | 5.05–5.38 | 5% | **loss** |
| cli_decompress_rice | expand RICE_1 1024x1024 int16 (funpack) | 246 ms | funpack | 50.4 ms | 4.876 | 4.77–4.99 | 5% | **loss** |
| cli_cutout_large | 256x256 cutout of 2048x2048 float32 to a file (imcopy) | 234 ms | imcopy | 20.4 ms | 11.489 | 11.04–11.60 | 5% | **loss** |

## Earlier releases

Candidate against each release (win = the candidate is faster).

| release | version | cases | win | tie | regression | geomean ratio |
|---|---|---|---|---|---|---|
| r1.3.3 | 1.3.3 | 29 | 21 | 4 | 4 | 0.474 |

Regressions beyond the noise floor:

| release | case | release time | candidate | ratio | verdict |
|---|---|---|---|---|---|
| r1.3.3 | image_cube_float32 | 742 µs | 991 µs | 1.335 | loss |
| r1.3.3 | image_medium_uint8 | 163 µs | 185 µs | 1.132 | loss |
| r1.3.3 | table_large_read | 1.77 ms | 2.6 ms | 1.467 | loss |
| r1.3.3 | table_large_where | 1.38 ms | 1.59 ms | 1.150 | loss |

## Deficits

Every case torchfits loses beyond the noise floor, against any comparator; causes and accepted reasons come from `benchmarks/baselines/deficit_causes.json`.

| case | vs | ratio | measured cause | accepted reason |
|---|---|---|---|---|
| cli_cutout_large | imcopy | 11.49 | Python CLI floor (torchfits 1.4.0rc3, python -X importtime): interpreter start (~10 ms) + imports (~80 ms: numpy ~32 ms, torchfits.cli.common ~14 ms, the torchfits I/O layer and _C ~15 ms; subcommand modules load lazily and torch is never imported) = ~0.1 s per process before any work; imcopy reads the 256x256 section in ~7 ms | yes for 1.4.0: same as cli_compress_rice (in process, torchfits.read_subset beats CFITSIO direct: cutout_large_64) |
| cli_verify_mef | fitsverify | 10.89 | no torch import here: interpreter start (~20 ms) + CLI module imports (~65 ms, python -X importtime) + the --strict structural walk in Python (~35 ms) against fitsverify's C binary (~5 ms) | Python CLI floor; per-file cost amortises with `torchfits verify -J` over many files |
| cli_compress_rice | fpack | 5.21 | Python CLI floor (torchfits 1.4.0rc3, python -X importtime): interpreter start (~10 ms) + imports (~80 ms: numpy ~32 ms, torchfits.cli.common ~14 ms, the torchfits I/O layer and _C ~15 ms; subcommand modules load lazily and torch is never imported) = ~0.1 s per process before any work; the RICE encode itself is ~10 ms. fpack is a C binary (~16 ms total) | yes for 1.4.0: a Python process cannot start in a C binary's 15 ms; per-file cost amortises with `torchfits compress -J` over many files or `torchfits.write(compress=...)` in process |
| cli_decompress_rice | funpack | 4.88 | Python CLI floor (torchfits 1.4.0rc3, python -X importtime): interpreter start (~10 ms) + imports (~80 ms: numpy ~32 ms, torchfits.cli.common ~14 ms, the torchfits I/O layer and _C ~15 ms; subcommand modules load lazily and torch is never imported) = ~0.1 s per process before any work; funpack is a C binary (~17 ms) | yes for 1.4.0: same as cli_compress_rice |
| image_write_float32 | cfitsio | 1.35 | cause not measured yet | — |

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

