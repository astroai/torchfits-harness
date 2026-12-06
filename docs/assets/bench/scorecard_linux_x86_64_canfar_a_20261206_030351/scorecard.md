# torchfits performance scorecard

Run `scorecard_linux_x86_64_lanes_rc4r11_scorecard_a_20261206_030351-cpu` (standard suite, profile full), 2026-12-06T03:17:02+0000, Linux x86_64, 308.6 s. Candidate: torchfits 1.4.0rc4 (this env), torch 2.14.1.
Comparators: astropy 8.0.3; cfitsio 4.06 (libcfitsio.so.4.6.4); fitsio 1.4.2; fitsverify CFITSIO 4.06 (libcfitsio.so.4.6.4); fpack 1.7.0 (Dec 2013) CFITSIO version 4.060; funpack 1.7.0 (Dec 2013) CFITSIO version 4.060; imcopy CFITSIO 4.06 (libcfitsio.so.4.6.4).
Release `r1.3.3`: torchfits 1.3.3.

Verdicts: ratio = torchfits time / comparator time (below 1: torchfits faster), 95 % CI paired by round; **loss** when the ratio exceeds 1 + floor and the CI lies above 1, **win** when it is below 1 / (1 + floor) and the CI lies below 1, **tie** otherwise. Noise floor: `/scratch/torchfits-harness/lanes_rc4r11_scorecard_a_20261206_030351-cpu/gate-noise-floor-linux-x86_64.csv` (same-session floors) × 1.5, never below 5%; cases the floor file has not measured use their domain's 90th percentile.

## Summary

30 cases scored against the fastest comparator: **24 win, 2 tie, 4 loss**; geomean ratio 0.622.

## Per comparator

| comparator | cases | win | tie | loss | not run | geomean ratio |
|---|---|---|---|---|---|---|
| astropy | 26 | 26 | 0 | 0 | 0 | 0.101 |
| cfitsio | 25 | 24 | 1 | 0 | 0 | 0.413 |
| fitsio | 25 | 24 | 1 | 0 | 0 | 0.258 |
| fitsverify | 1 | 0 | 0 | 1 | 0 | 10.925 |
| fpack | 1 | 0 | 0 | 1 | 0 | 5.022 |
| funpack | 1 | 0 | 0 | 1 | 0 | 4.762 |
| imcopy | 1 | 0 | 0 | 1 | 0 | 11.466 |

## Per case (torchfits vs the fastest comparator)

| case | what | torchfits | fastest comparator | its time | ratio | 95% CI | floor | verdict |
|---|---|---|---|---|---|---|---|---|
| cli_header_300 | print a 300-card header (astropy fitsheader) | 154 ms | astropy | 372 ms | 0.415 | 0.37–0.42 | 5% | win |
| compressed_gzip2_int32 | GZIP_2 512x512 int32 | 1.82 ms | cfitsio | 7.77 ms | 0.234 | 0.22–0.25 | 7% | win |
| compressed_hcompress_int16 | HCOMPRESS_1 512x512 int16 | 3.59 ms | fitsio | 15 ms | 0.239 | 0.23–0.25 | 32% | win |
| compressed_rice_int16 | RICE_1 1024x1024 int16 | 2.17 ms | fitsio | 16.8 ms | 0.129 | 0.13–0.13 | 19% | win |
| compressed_write_gzip2_int16 | write GZIP_2 512x512 int16 | 14.8 ms | cfitsio | 34.2 ms | 0.431 | 0.40–0.45 | 45% | win |
| compressed_write_rice_int16 | write RICE_1 1024x1024 int16 | 17.1 ms | cfitsio | 20.5 ms | 0.835 | 0.74–0.98 | 5% | win |
| cutout_large_64 | 64x64 cutout of 2048x2048 float32 | 68.9 µs | cfitsio | 167 µs | 0.413 | 0.40–0.51 | 60% | win |
| cutout_rice_100 | 100x100 cutout of RICE 1024x1024 int16 | 408 µs | fitsio | 1.65 ms | 0.247 | 0.24–0.26 | 12% | win |
| header_300_cards | primary header, 300 cards | 17.1 µs | cfitsio | 71.3 µs | 0.240 | 0.23–0.24 | 43% | win |
| image_cube_float32 | 16x256x256 float32 cube | 996 µs | cfitsio | 1.5 ms | 0.662 | 0.63–0.67 | 5% | win |
| image_large_float32 | 2048x2048 float32 (16 MB) | 6.24 ms | fitsio | 7.54 ms | 0.828 | 0.74–0.85 | 5% | win |
| image_medium_float32 | 1024x1024 float32 | 729 µs | fitsio | 1.49 ms | 0.490 | 0.42–0.70 | 30% | win |
| image_medium_uint8 | 1024x1024 uint8 | 136 µs | fitsio | 162 µs | 0.839 | 0.72–1.08 | 5% | tie |
| image_mef_ext5 | MEF, read extension 5 of 8 | 50 µs | cfitsio | 133 µs | 0.376 | 0.36–0.40 | 5% | win |
| image_scaled_int16 | 1024x1024 int16, BSCALE/BZERO | 422 µs | cfitsio | 1.64 ms | 0.257 | 0.25–0.26 | 5% | win |
| image_small_int16 | 64x64 int16 | 32.3 µs | fitsio | 46.6 µs | 0.693 | 0.69–0.71 | 5% | win |
| image_write_float32 | write 1024x1024 float32 | 4.16 ms | cfitsio | 5.71 ms | 0.729 | 0.69–0.83 | 5% | win |
| loader_epoch_64 | DataLoader epoch, 64 x 64x64 float32 files | 3.17 ms | cfitsio | 4.17 ms | 0.760 | 0.74–0.79 | 5% | win |
| loader_workers_rice | DataLoader epoch, 4 persistent workers, 16 RICE 1024x1024 int16 files | 68.4 ms | fitsio | 123 ms | 0.557 | 0.53–0.57 | 11% | win |
| table_large_projection | 200k rows, 2 of 8 cols | 826 µs | astropy | 6.99 ms | 0.118 | 0.11–0.13 | 28% | win |
| table_large_read | 200k rows x 8 cols | 2.57 ms | cfitsio | 6.28 ms | 0.409 | 0.38–0.45 | 15% | win |
| table_large_rows | 1k-row window of 200k | 82 µs | cfitsio | 116 µs | 0.707 | 0.69–0.72 | 6% | win |
| table_large_where | where MAG > 25 (~8% keep) on 200k rows | 1.89 ms | astropy | 7.25 ms | 0.261 | 0.25–0.28 | 11% | win |
| table_narrow_read | 100k rows x 4 narrow cols | 404 µs | cfitsio | 444 µs | 0.911 | 0.90–0.92 | 21% | tie |
| table_small_projection | 1k rows, 2 of 8 cols | 53.3 µs | cfitsio | 175 µs | 0.305 | 0.29–0.31 | 25% | win |
| table_small_read | 1k rows x 8 cols | 83.8 µs | cfitsio | 116 µs | 0.722 | 0.65–0.79 | 22% | win |
| cli_verify_mef | standard conformance of a 9-HDU MEF (fitsverify) | 163 ms | fitsverify | 14.9 ms | 10.925 | 10.85–11.15 | 5% | **loss** |
| cli_compress_rice | compress 1024x1024 int16 to RICE_1 (fpack) | 260 ms | fpack | 51.7 ms | 5.022 | 4.91–5.18 | 5% | **loss** |
| cli_decompress_rice | expand RICE_1 1024x1024 int16 (funpack) | 239 ms | funpack | 50.2 ms | 4.762 | 4.66–4.89 | 5% | **loss** |
| cli_cutout_large | 256x256 cutout of 2048x2048 float32 to a file (imcopy) | 231 ms | imcopy | 20.2 ms | 11.466 | 11.29–11.70 | 5% | **loss** |

## Earlier releases

Candidate against each release (win = the candidate is faster).

| release | version | cases | win | tie | regression | geomean ratio |
|---|---|---|---|---|---|---|
| r1.3.3 | 1.3.3 | 29 | 19 | 8 | 2 | 0.477 |

Regressions beyond the noise floor:

| release | case | release time | candidate | ratio | verdict |
|---|---|---|---|---|---|
| r1.3.3 | table_large_read | 1.86 ms | 2.57 ms | 1.382 | loss |
| r1.3.3 | table_large_where | 1.39 ms | 1.89 ms | 1.361 | loss |

## Deficits

Every case torchfits loses beyond the noise floor, against any comparator; causes and accepted reasons come from `benchmarks/baselines/deficit_causes.json`.

| case | vs | ratio | measured cause | accepted reason |
|---|---|---|---|---|
| cli_cutout_large | imcopy | 11.47 | Python CLI floor (torchfits 1.4.0rc3, python -X importtime): interpreter start (~10 ms) + imports (~80 ms: numpy ~32 ms, torchfits.cli.common ~14 ms, the torchfits I/O layer and _C ~15 ms; subcommand modules load lazily and torch is never imported) = ~0.1 s per process before any work; imcopy reads the 256x256 section in ~7 ms | yes for 1.4.0: same as cli_compress_rice (in process, torchfits.read_subset beats CFITSIO direct: cutout_large_64) |
| cli_verify_mef | fitsverify | 10.92 | no torch import here: interpreter start (~20 ms) + CLI module imports (~65 ms, python -X importtime) + the --strict structural walk in Python (~35 ms) against fitsverify's C binary (~5 ms) | Python CLI floor; per-file cost amortises with `torchfits verify -J` over many files |
| cli_compress_rice | fpack | 5.02 | Python CLI floor (torchfits 1.4.0rc3, python -X importtime): interpreter start (~10 ms) + imports (~80 ms: numpy ~32 ms, torchfits.cli.common ~14 ms, the torchfits I/O layer and _C ~15 ms; subcommand modules load lazily and torch is never imported) = ~0.1 s per process before any work; the RICE encode itself is ~10 ms. fpack is a C binary (~16 ms total) | yes for 1.4.0: a Python process cannot start in a C binary's 15 ms; per-file cost amortises with `torchfits compress -J` over many files or `torchfits.write(compress=...)` in process |
| cli_decompress_rice | funpack | 4.76 | Python CLI floor (torchfits 1.4.0rc3, python -X importtime): interpreter start (~10 ms) + imports (~80 ms: numpy ~32 ms, torchfits.cli.common ~14 ms, the torchfits I/O layer and _C ~15 ms; subcommand modules load lazily and torch is never imported) = ~0.1 s per process before any work; funpack is a C binary (~17 ms) | yes for 1.4.0: same as cli_compress_rice |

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

