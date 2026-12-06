# torchfits performance scorecard

Run `scorecard_linux_x86_64_lanes_rc4r12_scorecard_a_20261206_065541-cpu` (standard suite, profile full), 2026-12-06T09:42:38+0000, Linux x86_64, 253.2 s. Candidate: torchfits 1.4.0rc4 (this env), torch 2.14.1.
Comparators: astropy 8.0.3; cfitsio 4.06 (libcfitsio.so.4.6.4); fitsio 1.4.2; fitsverify CFITSIO 4.06 (libcfitsio.so.4.6.4); fpack 1.7.0 (Dec 2013) CFITSIO version 4.060; funpack 1.7.0 (Dec 2013) CFITSIO version 4.060; imcopy CFITSIO 4.06 (libcfitsio.so.4.6.4).
Release `r1.3.3`: torchfits 1.3.3.

Verdicts: ratio = torchfits time / comparator time (below 1: torchfits faster), 95 % CI paired by round; **loss** when the ratio exceeds 1 + floor and the CI lies above 1, **win** when it is below 1 / (1 + floor) and the CI lies below 1, **tie** otherwise. Noise floor: `/scratch/torchfits-harness/lanes_rc4r12_scorecard_a_20261206_065541-cpu/gate-noise-floor-linux-x86_64.csv` (same-session floors) × 1.5, never below 5%; cases the floor file has not measured use their domain's 90th percentile.

## Summary

30 cases scored against the fastest comparator: **21 win, 5 tie, 4 loss**; geomean ratio 0.706.

## Per comparator

| comparator | cases | win | tie | loss | not run | geomean ratio |
|---|---|---|---|---|---|---|
| astropy | 26 | 26 | 0 | 0 | 0 | 0.116 |
| cfitsio | 25 | 21 | 4 | 0 | 0 | 0.477 |
| fitsio | 25 | 23 | 2 | 0 | 0 | 0.268 |
| fitsverify | 1 | 0 | 0 | 1 | 0 | 11.859 |
| fpack | 1 | 0 | 0 | 1 | 0 | 4.979 |
| funpack | 1 | 0 | 0 | 1 | 0 | 4.709 |
| imcopy | 1 | 0 | 0 | 1 | 0 | 12.679 |

## Per case (torchfits vs the fastest comparator)

| case | what | torchfits | fastest comparator | its time | ratio | 95% CI | floor | verdict |
|---|---|---|---|---|---|---|---|---|
| cli_header_300 | print a 300-card header (astropy fitsheader) | 148 ms | astropy | 399 ms | 0.372 | 0.37–0.38 | 5% | win |
| compressed_gzip2_int32 | GZIP_2 512x512 int32 | 1.94 ms | cfitsio | 5.34 ms | 0.363 | 0.36–0.36 | 15% | win |
| compressed_hcompress_int16 | HCOMPRESS_1 512x512 int16 | 4.11 ms | fitsio | 10.7 ms | 0.383 | 0.38–0.38 | 10% | win |
| compressed_rice_int16 | RICE_1 1024x1024 int16 | 2.66 ms | fitsio | 11.4 ms | 0.234 | 0.23–0.24 | 9% | win |
| compressed_write_gzip2_int16 | write GZIP_2 512x512 int16 | 15.1 ms | cfitsio | 35.2 ms | 0.430 | 0.42–0.45 | 5% | win |
| compressed_write_rice_int16 | write RICE_1 1024x1024 int16 | 16.4 ms | cfitsio | 16.3 ms | 1.005 | 0.97–1.03 | 5% | tie |
| cutout_large_64 | 64x64 cutout of 2048x2048 float32 | 64.1 µs | cfitsio | 109 µs | 0.589 | 0.59–0.59 | 5% | win |
| cutout_rice_100 | 100x100 cutout of RICE 1024x1024 int16 | 442 µs | cfitsio | 1.14 ms | 0.386 | 0.38–0.40 | 18% | win |
| header_300_cards | primary header, 300 cards | 22.6 µs | cfitsio | 90.7 µs | 0.249 | 0.24–0.25 | 19% | win |
| image_cube_float32 | 16x256x256 float32 cube | 643 µs | cfitsio | 935 µs | 0.688 | 0.69–0.69 | 5% | win |
| image_large_float32 | 2048x2048 float32 (16 MB) | 5.97 ms | fitsio | 5.84 ms | 1.022 | 0.81–1.03 | 5% | tie |
| image_medium_float32 | 1024x1024 float32 | 642 µs | cfitsio | 931 µs | 0.690 | 0.69–0.69 | 5% | win |
| image_medium_uint8 | 1024x1024 uint8 | 120 µs | cfitsio | 126 µs | 0.954 | 0.95–0.96 | 5% | tie |
| image_mef_ext5 | MEF, read extension 5 of 8 | 45.6 µs | cfitsio | 84.8 µs | 0.538 | 0.54–0.54 | 5% | win |
| image_scaled_int16 | 1024x1024 int16, BSCALE/BZERO | 413 µs | cfitsio | 1.03 ms | 0.402 | 0.40–0.41 | 5% | win |
| image_small_int16 | 64x64 int16 | 22.4 µs | fitsio | 32.5 µs | 0.691 | 0.69–0.69 | 22% | win |
| image_write_float32 | write 1024x1024 float32 | 3.06 ms | cfitsio | 3.18 ms | 0.962 | 0.93–0.98 | 5% | tie |
| loader_epoch_64 | DataLoader epoch, 64 x 64x64 float32 files | 3.76 ms | cfitsio | 4.11 ms | 0.916 | 0.86–1.02 | 13% | tie |
| loader_workers_rice | DataLoader epoch, 4 persistent workers, 16 RICE 1024x1024 int16 files | 76.7 ms | cfitsio | 121 ms | 0.635 | 0.62–0.64 | 21% | win |
| table_large_projection | 200k rows, 2 of 8 cols | 683 µs | astropy | 5.43 ms | 0.126 | 0.12–0.13 | 7% | win |
| table_large_read | 200k rows x 8 cols | 1.23 ms | cfitsio | 4.32 ms | 0.285 | 0.27–0.29 | 8% | win |
| table_large_rows | 1k-row window of 200k | 105 µs | cfitsio | 157 µs | 0.670 | 0.64–0.69 | 5% | win |
| table_large_where | where MAG > 25 (~8% keep) on 200k rows | 1.48 ms | astropy | 5.38 ms | 0.275 | 0.26–0.29 | 5% | win |
| table_narrow_read | 100k rows x 4 narrow cols | 332 µs | cfitsio | 548 µs | 0.606 | 0.58–0.61 | 5% | win |
| table_small_projection | 1k rows, 2 of 8 cols | 68.4 µs | cfitsio | 239 µs | 0.286 | 0.27–0.30 | 5% | win |
| table_small_read | 1k rows x 8 cols | 100 µs | cfitsio | 157 µs | 0.640 | 0.61–0.65 | 5% | win |
| cli_verify_mef | standard conformance of a 9-HDU MEF (fitsverify) | 159 ms | fitsverify | 13.4 ms | 11.859 | 11.70–11.96 | 5% | **loss** |
| cli_compress_rice | compress 1024x1024 int16 to RICE_1 (fpack) | 243 ms | fpack | 48.9 ms | 4.979 | 4.86–5.06 | 5% | **loss** |
| cli_decompress_rice | expand RICE_1 1024x1024 int16 (funpack) | 230 ms | funpack | 48.8 ms | 4.709 | 4.61–4.86 | 5% | **loss** |
| cli_cutout_large | 256x256 cutout of 2048x2048 float32 to a file (imcopy) | 220 ms | imcopy | 17.4 ms | 12.679 | 12.10–12.96 | 5% | **loss** |

## Earlier releases

Candidate against each release (win = the candidate is faster).

| release | version | cases | win | tie | regression | geomean ratio |
|---|---|---|---|---|---|---|
| r1.3.3 | 1.3.3 | 29 | 21 | 4 | 4 | 0.535 |

Regressions beyond the noise floor:

| release | case | release time | candidate | ratio | verdict |
|---|---|---|---|---|---|
| r1.3.3 | image_large_float32 | 2.67 ms | 5.97 ms | 2.238 | loss |
| r1.3.3 | table_large_rows | 85.6 µs | 105 µs | 1.232 | loss |
| r1.3.3 | table_small_projection | 48.5 µs | 68.4 µs | 1.411 | loss |
| r1.3.3 | table_small_read | 81.6 µs | 100 µs | 1.227 | loss |

## Deficits

Every case torchfits loses beyond the noise floor, against any comparator; causes and accepted reasons come from `benchmarks/baselines/deficit_causes.json`.

| case | vs | ratio | measured cause | accepted reason |
|---|---|---|---|---|
| cli_cutout_large | imcopy | 12.68 | Python CLI floor (torchfits 1.4.0rc3, python -X importtime): interpreter start (~10 ms) + imports (~80 ms: numpy ~32 ms, torchfits.cli.common ~14 ms, the torchfits I/O layer and _C ~15 ms; subcommand modules load lazily and torch is never imported) = ~0.1 s per process before any work; imcopy reads the 256x256 section in ~7 ms | yes for 1.4.0: same as cli_compress_rice (in process, torchfits.read_subset beats CFITSIO direct: cutout_large_64) |
| cli_verify_mef | fitsverify | 11.86 | no torch import here: interpreter start (~20 ms) + CLI module imports (~65 ms, python -X importtime) + the --strict structural walk in Python (~35 ms) against fitsverify's C binary (~5 ms) | Python CLI floor; per-file cost amortises with `torchfits verify -J` over many files |
| cli_compress_rice | fpack | 4.98 | Python CLI floor (torchfits 1.4.0rc3, python -X importtime): interpreter start (~10 ms) + imports (~80 ms: numpy ~32 ms, torchfits.cli.common ~14 ms, the torchfits I/O layer and _C ~15 ms; subcommand modules load lazily and torch is never imported) = ~0.1 s per process before any work; the RICE encode itself is ~10 ms. fpack is a C binary (~16 ms total) | yes for 1.4.0: a Python process cannot start in a C binary's 15 ms; per-file cost amortises with `torchfits compress -J` over many files or `torchfits.write(compress=...)` in process |
| cli_decompress_rice | funpack | 4.71 | Python CLI floor (torchfits 1.4.0rc3, python -X importtime): interpreter start (~10 ms) + imports (~80 ms: numpy ~32 ms, torchfits.cli.common ~14 ms, the torchfits I/O layer and _C ~15 ms; subcommand modules load lazily and torch is never imported) = ~0.1 s per process before any work; funpack is a C binary (~17 ms) | yes for 1.4.0: same as cli_compress_rice |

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

