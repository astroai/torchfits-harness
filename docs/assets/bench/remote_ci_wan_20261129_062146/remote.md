# Remote lane: remote_ci_wan_20261129_062146

Tier `ci`, network profile `wan`. Every arm runs interleaved in one session (bench-ab); cold arms empty their caches before every timed call, warm arms fill them once.

## torchfits (installed) vs fastest peer, remote_ci_wan_20261129_062146

ratio = candidate / baseline time (< 1: candidate faster); 16 cases, geomean 2.574; win 2, tie 0, loss 14, error 0, missing 0, skipped 11.
Noise floor: none measured; flat 5%; within-session floors.

### By domain

| domain | n | geomean | win | tie | loss | error |
|---|---|---|---|---|---|---|
| remote | 16 | 2.574 | 2 | 0 | 14 | 0 |

### By operation

| operation | n | geomean | win | tie | loss | error |
|---|---|---|---|---|---|---|
| cutout | 3 | 1.652 | 1 | 0 | 2 | 0 |
| epoch | 2 | 4.637 | 0 | 0 | 2 | 0 |
| fetch | 1 | 1.122 | 0 | 0 | 1 | 0 |
| fetch_many | 1 | 4.509 | 0 | 0 | 1 | 0 |
| first_batch | 1 | 1.366 | 0 | 0 | 1 | 0 |
| first_byte | 1 | 11.496 | 0 | 0 | 1 | 0 |
| projection | 2 | 0.610 | 1 | 0 | 1 | 0 |
| read_full | 3 | 6.325 | 0 | 0 | 3 | 0 |
| row_slice | 1 | 1.320 | 0 | 0 | 1 | 0 |
| where | 1 | 3.886 | 0 | 0 | 1 | 0 |

### Losses (14)

| case | operation | vs | baseline | candidate | ratio | 95% CI | floor |
|---|---|---|---|---|---|---|---|
| http_mef_ext_cold | read_full | fitsio_staged | 103 ms | 1.65e+03 ms | 16.003 | [15.932, 16.154] | 5% |
| http_read_large_cold | read_full | fitsio_staged | 192 ms | 2.5e+03 ms | 12.970 | [12.872, 13.013] | 5% |
| http_header_cold | first_byte | fsspec | 21.5 ms | 247 ms | 11.496 | [11.411, 11.553] | 5% |
| http_cutout_rice_warm | cutout | fitsio_staged | 7.9 ms | 65.1 ms | 8.235 | [7.834, 9.229] | 5% |
| http_loader_epoch_cold | epoch | fitsio_staged | 162 ms | 1.27e+03 ms | 7.821 | [7.097, 8.745] | 5% |
| http_small_files_cold | fetch_many | fsspec | 147 ms | 663 ms | 4.509 | [3.841, 5.144] | 5% |
| http_table_where_cold | where | fitsio_staged | 196 ms | 762 ms | 3.886 | [3.812, 3.950] | 5% |
| http_loader_epoch_warm | epoch | fitsio_staged | 5.32 ms | 14.6 ms | 2.749 | [2.607, 2.862] | 5% |
| http_cutout_rice_cold | cutout | fitsio_staged | 155 ms | 229 ms | 1.479 | [1.466, 1.519] | 5% |
| http_loader_first_batch_cold | first_batch | fitsio_staged | 153 ms | 209 ms | 1.366 | [1.087, 1.556] | 5% |
| http_table_rows_cold | row_slice | fitsio_staged | 189 ms | 249 ms | 1.320 | [1.314, 1.342] | 5% |
| http_table_columns_cold | projection | fitsio_staged | 205 ms | 262 ms | 1.278 | [1.261, 1.312] | 5% |
| http_read_large_warm | read_full | astropy_staged | 4.55 ms | 5.55 ms | 1.219 | [1.183, 1.253] | 5% |
| http_fetch_large_cold | fetch | fsspec | 185 ms | 208 ms | 1.122 | [1.114, 1.131] | 5% |

### Wins (2, top 2)

| case | operation | vs | baseline | candidate | ratio | 95% CI | floor |
|---|---|---|---|---|---|---|---|
| http_table_columns_warm | projection | astropy_staged | 5.97 ms | 1.74 ms | 0.291 | [0.263, 0.334] | 5% |
| http_cutout_plain_cold | cutout | fitsio_staged | 186 ms | 69 ms | 0.370 | [0.363, 0.382] | 5% |

### Not compared (11)

| case | operation | verdict | note |
|---|---|---|---|
| fs_stage_large_files | stage | skipped | torchfits.stage is not in this subject yet (plan RC-6) |
| fs_stage_small_files | stage | skipped | torchfits.stage is not in this subject yet (plan RC-6) |
| s3_cutout_rice_cold | cutout | skipped | torchfits has no s3:// object-store source yet (plan RC-1); the arm runs once torchfits.data.remote accepts s3:// URLs |
| s3_fetch_large_cold | fetch | skipped | torchfits has no s3:// object-store source yet (plan RC-1); the arm runs once torchfits.data.remote accepts s3:// URLs |
| s3_loader_epoch_cold | epoch | skipped | torchfits has no s3:// object-store source yet (plan RC-1); the arm runs once torchfits.data.remote accepts s3:// URLs |
| s3_loader_epoch_warm | epoch | skipped | torchfits has no s3:// object-store source yet (plan RC-1); the arm runs once torchfits.data.remote accepts s3:// URLs |
| s3_read_large_cold | read_full | skipped | torchfits has no s3:// object-store source yet (plan RC-1); the arm runs once torchfits.data.remote accepts s3:// URLs |
| s3_small_files_cold | fetch_many | skipped | torchfits has no s3:// object-store source yet (plan RC-1); the arm runs once torchfits.data.remote accepts s3:// URLs |
| s3_table_columns_cold | projection | skipped | torchfits has no s3:// object-store source yet (plan RC-1); the arm runs once torchfits.data.remote accepts s3:// URLs |
| vos_fetch_large_cold | fetch | skipped | TFH_REMOTE_VOS unset: VOSpace cases run on CANFAR only (scripts/canfar_remote_lane.sh) |
| vos_small_files_cold | fetch_many | skipped | TFH_REMOTE_VOS unset: VOSpace cases run on CANFAR only (scripts/canfar_remote_lane.sh) |



## Per arm

| case | arm | median | MB/s | items/s | net MB | requests | hit rate | status |
|---|---|---|---|---|---|---|---|---|
| http_header_cold | torchfits (installed) | 247.5 ms | 0.0 |  | 16.85 | 4 | 0.00 | OK |
| http_header_cold | astropy_fsspec | 92.7 ms | 0.0 |  | 5.24 | 2 | 0.00 | OK |
| http_header_cold | fsspec | 21.5 ms | 0.1 |  | 0.00 | 1 | 0.00 | OK |
| http_header_cold | fitsio_staged | 185.7 ms | 0.0 |  | 16.78 | 1 | 0.00 | OK |
| http_fetch_large_cold | torchfits (installed) | 208.0 ms | 80.7 |  | 16.78 | 1 | 0.00 | OK |
| http_fetch_large_cold | fsspec | 185.4 ms | 90.5 |  | 16.78 | 1 | 0.00 | OK |
| http_fetch_large_cold | rclone | 236.3 ms | 71.0 |  | 16.78 | 1 | 0.00 | OK |
| http_read_large_cold | torchfits (installed) | 2495.0 ms | 6.7 |  | 168.54 | 40 | 0.00 | OK |
| http_read_large_cold | astropy_fsspec | 303.8 ms | 55.2 |  | 22.02 | 3 | 0.00 | OK |
| http_read_large_cold | fitsio_staged | 192.4 ms | 87.2 |  | 16.78 | 1 | 0.00 | OK |
| http_read_large_warm | torchfits (installed) | 5.6 ms | 3023.0 |  | 0.00 | 0 | 1.00 | OK |
| http_read_large_warm | astropy_staged | 4.6 ms | 3685.7 |  | 0.00 | 0 | 1.00 | OK |
| http_read_large_warm | fitsio_staged | 7.1 ms | 2355.4 |  | 0.00 | 0 | 1.00 | OK |
| http_mef_ext_cold | torchfits (installed) | 1649.9 ms | 5.1 |  | 85.27 | 40 | 0.00 | OK |
| http_mef_ext_cold | astropy_fsspec | 190.1 ms | 44.4 |  | 8.44 | 3 | 0.00 | OK |
| http_mef_ext_cold | fitsio_staged | 103.1 ms | 81.8 |  | 8.44 | 1 | 0.00 | OK |
| http_cutout_plain_cold | torchfits (installed) | 69.0 ms | 3.8 |  | 2.10 | 2 | 0.00 | OK |
| http_cutout_plain_cold | astropy_fsspec | 285.0 ms | 0.9 |  | 15.72 | 4 | 0.00 | OK |
| http_cutout_plain_cold | fitsio_staged | 186.5 ms | 1.4 |  | 16.78 | 1 | 0.00 | OK |
| http_cutout_rice_cold | torchfits (installed) | 228.8 ms | 0.6 |  | 12.85 | 3 | 0.00 | OK |
| http_cutout_rice_cold | astropy_fsspec | 315.3 ms | 0.4 |  | 15.73 | 4 | 0.00 | OK |
| http_cutout_rice_cold | fitsio_staged | 154.7 ms | 0.8 |  | 12.84 | 1 | 0.00 | OK |
| http_cutout_rice_warm | torchfits (installed) | 65.1 ms | 2.0 |  | 0.01 | 2 | 0.00 | OK |
| http_cutout_rice_warm | astropy_staged | 17.9 ms | 7.3 |  | 0.00 | 0 | 1.00 | OK |
| http_cutout_rice_warm | fitsio_staged | 7.9 ms | 16.6 |  | 0.00 | 0 | 1.00 | OK |
| http_table_rows_cold | torchfits (installed) | 249.4 ms | 1.8 |  | 16.87 | 4 | 0.00 | OK |
| http_table_rows_cold | astropy_fsspec | 358.3 ms | 1.3 |  | 22.04 | 3 | 0.00 | OK |
| http_table_rows_cold | fitsio_staged | 188.9 ms | 2.4 |  | 16.81 | 1 | 0.00 | OK |
| http_table_columns_cold | torchfits (installed) | 261.7 ms | 18.3 |  | 16.87 | 4 | 0.00 | OK |
| http_table_columns_cold | astropy_fsspec | 348.7 ms | 13.8 |  | 22.04 | 3 | 0.00 | OK |
| http_table_columns_cold | fitsio_staged | 204.8 ms | 23.4 |  | 16.81 | 1 | 0.00 | OK |
| http_table_where_cold | torchfits (installed) | 762.1 ms | 2.1 |  | 50.62 | 12 | 0.00 | OK |
| http_table_where_cold | astropy_fsspec | 345.7 ms | 4.6 |  | 22.04 | 3 | 0.00 | OK |
| http_table_where_cold | fitsio_staged | 196.1 ms | 8.2 |  | 16.81 | 1 | 0.00 | OK |
| http_table_columns_warm | torchfits (installed) | 1.7 ms | 2759.6 |  | 0.00 | 0 | 1.00 | OK |
| http_table_columns_warm | astropy_staged | 6.0 ms | 803.8 |  | 0.00 | 0 | 1.00 | OK |
| http_table_columns_warm | fitsio_staged | 12.8 ms | 376.0 |  | 0.00 | 0 | 1.00 | OK |
| http_small_files_cold | torchfits (installed) | 662.9 ms | 3.9 | 193 | 2.58 | 128 | 0.00 | OK |
| http_small_files_cold | fsspec | 147.0 ms | 17.6 | 871 | 2.58 | 128 | 0.00 | OK |
| http_small_files_cold | rclone | 2542.8 ms | 1.0 | 50 | 2.58 | 258 | 0.00 | OK |
| http_loader_first_batch_cold | torchfits (installed) | 208.9 ms | 1.5 | 77 | 0.32 | 16 | 0.00 | OK |
| http_loader_first_batch_cold | astropy_fsspec | 1413.2 ms | 0.2 | 11 | 0.32 | 32 | 0.00 | OK |
| http_loader_first_batch_cold | fitsio_staged | 152.9 ms | 2.1 | 105 | 2.58 | 128 | 0.00 | OK |
| http_loader_epoch_cold | torchfits (installed) | 1270.5 ms | 2.0 | 101 | 2.58 | 128 | 0.00 | OK |
| http_loader_epoch_cold | astropy_fsspec | 11.23 s | 0.2 | 11 | 2.58 | 256 | 0.00 | OK |
| http_loader_epoch_cold | fitsio_staged | 162.4 ms | 15.9 | 788 | 2.58 | 128 | 0.00 | OK |
| http_loader_epoch_warm | torchfits (installed) | 14.6 ms | 176.6 | 8758 | 0.00 | 0 | 1.00 | OK |
| http_loader_epoch_warm | astropy_staged | 43.8 ms | 58.9 | 2920 | 0.00 | 0 | 1.00 | OK |
| http_loader_epoch_warm | fitsio_staged | 5.3 ms | 485.5 | 24080 | 0.00 | 0 | 1.00 | OK |
| s3_fetch_large_cold | torchfits (installed) |  |  |  |  |  |  | SKIPPED: torchfits has no s3:// object-store source yet (plan RC-1); the arm runs once torchfits.da |
| s3_fetch_large_cold | s3fs | 236.4 ms | 71.0 |  | 16.78 | 1 | 0.00 | OK |
| s3_fetch_large_cold | rclone | 307.0 ms | 54.7 |  | 16.78 | 1 | 0.00 | OK |
| s3_fetch_large_cold | obstore | 193.6 ms | 86.7 |  | 16.78 | 1 | 0.00 | OK |
| s3_fetch_large_cold | s5cmd | 223.2 ms | 75.2 |  | 16.78 | 1 | 0.00 | OK |
| s3_fetch_large_cold | awscli | 773.8 ms | 21.7 |  | 16.78 | 4 | 0.00 | OK |
| s3_read_large_cold | torchfits (installed) |  |  |  |  |  |  | SKIPPED: torchfits has no s3:// object-store source yet (plan RC-1); the arm runs once torchfits.da |
| s3_read_large_cold | astropy_fsspec_s3 | 231.4 ms | 72.5 |  | 16.78 | 0 | 0.00 | OK |
| s3_read_large_cold | fitsio_staged | 241.2 ms | 69.6 |  | 16.78 | 1 | 0.00 | OK |
| s3_cutout_rice_cold | torchfits (installed) |  |  |  |  |  |  | SKIPPED: torchfits has no s3:// object-store source yet (plan RC-1); the arm runs once torchfits.da |
| s3_cutout_rice_cold | astropy_fsspec_s3 | 199.4 ms | 0.7 |  | 12.84 | 0 | 0.00 | OK |
| s3_cutout_rice_cold | fitsio_staged | 204.8 ms | 0.6 |  | 12.84 | 1 | 0.00 | OK |
| s3_table_columns_cold | torchfits (installed) |  |  |  |  |  |  | SKIPPED: torchfits has no s3:// object-store source yet (plan RC-1); the arm runs once torchfits.da |
| s3_table_columns_cold | astropy_fsspec_s3 | 246.7 ms | 19.5 |  | 16.81 | 0 | 0.00 | OK |
| s3_table_columns_cold | fitsio_staged | 260.0 ms | 18.5 |  | 16.81 | 1 | 0.00 | OK |
| s3_small_files_cold | torchfits (installed) |  |  |  |  |  |  | SKIPPED: torchfits has no s3:// object-store source yet (plan RC-1); the arm runs once torchfits.da |
| s3_small_files_cold | s3fs | 431.5 ms | 6.0 | 297 | 2.66 | 10 | 0.00 | OK |
| s3_small_files_cold | rclone | 911.4 ms | 2.8 | 140 | 2.68 | 4 | 0.00 | OK |
| s3_small_files_cold | obstore | 231.9 ms | 11.1 | 552 | 2.65 | 17 | 0.00 | OK |
| s3_small_files_cold | s5cmd | 169.0 ms | 15.3 | 757 | 2.66 | 119 | 0.00 | OK |
| s3_small_files_cold | awscli | 925.9 ms | 2.8 | 138 | 2.68 | 11 | 0.00 | OK |
| s3_loader_epoch_cold | torchfits (installed) |  |  |  |  |  |  | SKIPPED: torchfits has no s3:// object-store source yet (plan RC-1); the arm runs once torchfits.da |
| s3_loader_epoch_cold | astropy_fsspec_s3 | 6245.0 ms | 0.4 | 20 | 2.73 | 0 | 0.00 | OK |
| s3_loader_epoch_cold | fitsio_staged | 433.2 ms | 6.0 | 295 | 2.66 | 10 | 0.00 | OK |
| s3_loader_epoch_cold | s5cmd | 171.2 ms | 15.1 | 748 | 2.66 | 116 | 0.00 | OK |
| s3_loader_epoch_warm | torchfits (installed) |  |  |  |  |  |  | SKIPPED: torchfits has no s3:// object-store source yet (plan RC-1); the arm runs once torchfits.da |
| s3_loader_epoch_warm | astropy_staged | 42.3 ms | 61.0 | 3025 | 0.00 | 0 | 1.00 | OK |
| s3_loader_epoch_warm | fitsio_staged | 5.1 ms | 505.2 | 25061 | 0.00 | 0 | 1.00 | OK |
| vos_fetch_large_cold | torchfits (installed) |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_VOS unset: VOSpace cases run on CANFAR only (scripts/canfar_remote_lane.sh) |
| vos_fetch_large_cold | vcp |  |  |  |  |  |  | SKIPPED: vcp not on PATH (pip install vos (CANFAR)) |
| vos_fetch_large_cold | vos_client |  |  |  |  |  |  | SKIPPED: python module vos unavailable (ModuleNotFoundError) |
| vos_small_files_cold | torchfits (installed) |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_VOS unset: VOSpace cases run on CANFAR only (scripts/canfar_remote_lane.sh) |
| vos_small_files_cold | vcp |  |  |  |  |  |  | SKIPPED: vcp not on PATH (pip install vos (CANFAR)) |
| vos_small_files_cold | vos_client |  |  |  |  |  |  | SKIPPED: python module vos unavailable (ModuleNotFoundError) |
| fs_stage_small_files | torchfits (installed) |  |  |  |  |  |  | SKIPPED: torchfits.stage is not in this subject yet (plan RC-6) |
| fs_stage_small_files | cp | 5.8 ms | 445.1 | 22077 |  |  |  | OK |
| fs_stage_small_files | rsync | 54.0 ms | 47.8 | 2372 |  |  |  | OK |
| fs_stage_small_files | shutil | 5.2 ms | 494.6 | 24536 |  |  |  | OK |
| fs_stage_large_files | torchfits (installed) |  |  |  |  |  |  | SKIPPED: torchfits.stage is not in this subject yet (plan RC-6) |
| fs_stage_large_files | cp | 20.3 ms | 2696.9 | 197 |  |  |  | OK |
| fs_stage_large_files | rsync | 88.8 ms | 617.8 | 45 |  |  |  | OK |
| fs_stage_large_files | shutil | 17.3 ms | 3174.6 | 231 |  |  |  | OK |

## Fault matrix (RC-7)

| scenario | op | RC-7 wants | first attempt | user retry | requests | corrupt entry | meets RC-7 |
|---|---|---|---|---|---|---|---|
| 503 once | fetch | retry | error (urllib.error.HTTPError: HTTP Error 503: Service Unavailable) | ok | 2 | none | no |
| 503 once | read | retry | ok | ok | 51 | none | yes |
| 429 once, Retry-After 0.2 | fetch | retry | error (urllib.error.HTTPError: HTTP Error 429: Too Many Requests) | ok | 2 | none | no |
| 429 once, Retry-After 0.2 | read | retry | ok | ok | 51 | none | yes |
| 500 always | fetch | error | error (urllib.error.HTTPError: HTTP Error 500: Internal Server Error) | error | 2 | none | yes |
| 500 always | read | error | error (builtins.RuntimeError: Failed to read FITS file 'http://127.0.0.1:46021/big_f32.fits': Could not open FITS file: ) | error | 24 | none | yes |
| truncated body once | fetch | retry | error (builtins.OSError: http://127.0.0.1:46021/big_f32.fits: short download (1048576 bytes, expected 16781760)) | ok | 2 | none | no |
| truncated body once | read | retry | ok | ok | 80 | none | yes |
| connection reset once | fetch | retry | error (builtins.OSError: http://127.0.0.1:46021/big_f32.fits: short download (1048576 bytes, expected 16781760)) | ok | 2 | none | no |
| connection reset once | read | retry | ok | ok | 80 | none | yes |
| truncated, then Range ignored | fetch | retry | error (builtins.OSError: http://127.0.0.1:46021/big_f32.fits: short download (1048576 bytes, expected 16781760)) | ok | 2 | none | no |
| truncated, then Range ignored | read | retry | ok | ok | 80 | none | yes |
| stall past the timeout once | fetch | retry | error (builtins.TimeoutError: timed out) | ok | 2 | none | no |
| stall past the timeout once | read | retry | ok | ok | 80 | none | yes |

## Comparators

| arm | version |
|---|---|
| astropy_fsspec | astropy 8.0.3, fsspec 2026.9.0, aiohttp 3.14.5 |
| astropy_fsspec_s3 | astropy 8.0.3, fsspec 2026.9.0, s3fs 2026.9.0 |
| astropy_staged | astropy 8.0.3 |
| awscli | aws-cli/2.38.3 Python/3.13.18 Linux/6.18.44-fc-v880 source/x86_64.ubuntu.24 |
| cp | cp (GNU coreutils) 9.4 |
| fitsio_staged | fitsio 1.4.2, fsspec 2026.9.0 |
| fsspec | fsspec 2026.9.0, aiohttp 3.14.5 |
| obstore | obstore 0.12.1 |
| rclone | rclone v1.76.0 |
| rsync | rsync  version 3.5.2  protocol version 33 |
| s3fs | s3fs 2026.9.0 |
| s5cmd | v0.0.0-dev |
| shutil | python stdlib |
| vcp | unavailable: vcp not on PATH (pip install vos (CANFAR)) |
| vos_client | unavailable: python module vos unavailable (ModuleNotFoundError) |
| VOSpace service | unavailable: vcp/vos talk to CANFAR's VOSpace service only (no local server); the vos_* cases run on CANFAR (scripts/canfar_remote_lane.sh) |
| GPU idle fraction | unavailable: needs a GPU training step; measured by the ML lane (H9) on CANFAR GPU sessions, not here |

