# Remote lane: remote_canfar_ci_lanes_rc4r12_remote_20261206_065641-cpu

Tier `ci`, real endpoints (`--external`): network bytes and requests are not counted.

## torchfits (installed) vs fastest peer, remote_canfar_ci_lanes_rc4r12_remote_20261206_065641-cpu

ratio = candidate / baseline time (< 1: candidate faster); 9 cases, geomean 0.717; win 5, tie 2, loss 2, error 0, missing 0, skipped 23.
Noise floor: none measured; flat 5%; within-session floors.

### By domain

| domain | n | geomean | win | tie | loss | error |
|---|---|---|---|---|---|---|
| remote | 9 | 0.717 | 5 | 2 | 2 | 0 |

### By operation

| operation | n | geomean | win | tie | loss | error |
|---|---|---|---|---|---|---|
| cutout | 2 | 0.217 | 2 | 0 | 0 | 0 |
| fetch | 2 | 0.847 | 1 | 1 | 0 | 0 |
| fetch_many | 1 | 1.281 | 0 | 0 | 1 | 0 |
| first_byte | 1 | 0.979 | 0 | 1 | 0 | 0 |
| read | 1 | 0.538 | 1 | 0 | 0 | 0 |
| stage | 2 | 1.482 | 1 | 0 | 1 | 0 |

### Losses (2)

| case | operation | vs | baseline | candidate | ratio | 95% CI | floor |
|---|---|---|---|---|---|---|---|
| fs_stage_small_files | stage | shutil | 16.7 ms | 53.7 ms | 3.206 | [3.056, 3.327] | 5% |
| vos_small_files_cold | fetch_many | vos_client | 3.3e+03 ms | 4.22e+03 ms | 1.281 | [1.169, 2.002] | 5% |

### Wins (5, top 5)

| case | operation | vs | baseline | candidate | ratio | 95% CI | floor |
|---|---|---|---|---|---|---|---|
| pub_cutout_rice_cold | cutout | astropy_fsspec_s3 | 2.4e+03 ms | 280 ms | 0.117 | [0.094, 0.354] | 5% |
| pub_cutout_cold | cutout | astropy_fsspec_s3 | 1.9e+03 ms | 767 ms | 0.403 | [0.166, 0.592] | 5% |
| pub_read_cold | read | fitsio_staged | 3.41e+03 ms | 1.83e+03 ms | 0.538 | [0.360, 0.594] | 5% |
| fs_stage_large_files | stage | shutil | 40 ms | 27.4 ms | 0.685 | [0.667, 0.704] | 5% |
| pub_fetch_cold | fetch | s3fs | 3.01e+03 ms | 2.11e+03 ms | 0.702 | [0.624, 0.790] | 5% |

### Ties (2, slowest 2)

| case | operation | vs | baseline | candidate | ratio | 95% CI | floor |
|---|---|---|---|---|---|---|---|
| vos_fetch_large_cold | fetch | vos_client | 441 ms | 450 ms | 1.022 | [0.948, 1.200] | 5% |
| pub_header_cold | first_byte | s3fs | 377 ms | 369 ms | 0.979 | [0.698, 1.383] | 5% |

### Not compared (23)

| case | operation | verdict | note |
|---|---|---|---|
| http_cutout_plain_cold | cutout | skipped | TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_cutout_rice_cold | cutout | skipped | TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_cutout_rice_warm | cutout | skipped | TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_fetch_large_cold | fetch | skipped | TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_header_cold | first_byte | skipped | TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_loader_epoch_cold | epoch | skipped | TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_loader_epoch_warm | epoch | skipped | TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_loader_first_batch_cold | first_batch | skipped | TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_mef_ext_cold | read_full | skipped | TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_read_large_cold | read_full | skipped | TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_read_large_warm | read_full | skipped | TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_small_files_cold | fetch_many | skipped | TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_table_columns_cold | projection | skipped | TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_table_columns_warm | projection | skipped | TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_table_rows_cold | row_slice | skipped | TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_table_where_cold | where | skipped | TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| s3_cutout_rice_cold | cutout | skipped | no S3 server: TFH_REMOTE_S3_BUCKET unset |
| s3_fetch_large_cold | fetch | skipped | no S3 server: TFH_REMOTE_S3_BUCKET unset |
| s3_loader_epoch_cold | epoch | skipped | no S3 server: TFH_REMOTE_S3_BUCKET unset |
| s3_loader_epoch_warm | epoch | skipped | no S3 server: TFH_REMOTE_S3_BUCKET unset |
| s3_read_large_cold | read_full | skipped | no S3 server: TFH_REMOTE_S3_BUCKET unset |
| s3_small_files_cold | fetch_many | skipped | no S3 server: TFH_REMOTE_S3_BUCKET unset |
| s3_table_columns_cold | projection | skipped | no S3 server: TFH_REMOTE_S3_BUCKET unset |



## Per arm

| case | arm | median | MB/s | items/s | net MB | requests | hit rate | status |
|---|---|---|---|---|---|---|---|---|
| http_header_cold | torchfits (installed) |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_header_cold | astropy_fsspec |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_header_cold | fsspec |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_header_cold | fitsio_staged |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_fetch_large_cold | torchfits (installed) |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_fetch_large_cold | fsspec |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_fetch_large_cold | rclone |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_read_large_cold | torchfits (installed) |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_read_large_cold | astropy_fsspec |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_read_large_cold | fitsio_staged |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_read_large_warm | torchfits (installed) |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_read_large_warm | astropy_staged |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_read_large_warm | fitsio_staged |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_mef_ext_cold | torchfits (installed) |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_mef_ext_cold | astropy_fsspec |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_mef_ext_cold | fitsio_staged |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_cutout_plain_cold | torchfits (installed) |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_cutout_plain_cold | astropy_fsspec |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_cutout_plain_cold | fitsio_staged |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_cutout_rice_cold | torchfits (installed) |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_cutout_rice_cold | astropy_fsspec |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_cutout_rice_cold | fitsio_staged |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_cutout_rice_warm | torchfits (installed) |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_cutout_rice_warm | astropy_staged |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_cutout_rice_warm | fitsio_staged |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_table_rows_cold | torchfits (installed) |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_table_rows_cold | astropy_fsspec |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_table_rows_cold | fitsio_staged |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_table_columns_cold | torchfits (installed) |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_table_columns_cold | astropy_fsspec |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_table_columns_cold | fitsio_staged |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_table_where_cold | torchfits (installed) |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_table_where_cold | astropy_fsspec |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_table_where_cold | fitsio_staged |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_table_columns_warm | torchfits (installed) |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_table_columns_warm | astropy_staged |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_table_columns_warm | fitsio_staged |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_small_files_cold | torchfits (installed) |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_small_files_cold | fsspec |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_small_files_cold | rclone |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_loader_first_batch_cold | torchfits (installed) |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_loader_first_batch_cold | astropy_fsspec |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_loader_first_batch_cold | fitsio_staged |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_loader_epoch_cold | torchfits (installed) |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_loader_epoch_cold | astropy_fsspec |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_loader_epoch_cold | fitsio_staged |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_loader_epoch_warm | torchfits (installed) |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_loader_epoch_warm | astropy_staged |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| http_loader_epoch_warm | fitsio_staged |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_HTTP unset: run through `pixi run bench-remote` |
| s3_fetch_large_cold | torchfits (installed) |  |  |  |  |  |  | SKIPPED: no S3 server: TFH_REMOTE_S3_BUCKET unset |
| s3_fetch_large_cold | s3fs |  |  |  |  |  |  | SKIPPED: no S3 server: TFH_REMOTE_S3_BUCKET unset |
| s3_fetch_large_cold | rclone |  |  |  |  |  |  | SKIPPED: no S3 server: TFH_REMOTE_S3_BUCKET unset |
| s3_fetch_large_cold | obstore |  |  |  |  |  |  | SKIPPED: no S3 server: TFH_REMOTE_S3_BUCKET unset |
| s3_fetch_large_cold | s5cmd |  |  |  |  |  |  | SKIPPED: no S3 server: TFH_REMOTE_S3_BUCKET unset |
| s3_fetch_large_cold | awscli |  |  |  |  |  |  | SKIPPED: no S3 server: TFH_REMOTE_S3_BUCKET unset |
| s3_read_large_cold | torchfits (installed) |  |  |  |  |  |  | SKIPPED: no S3 server: TFH_REMOTE_S3_BUCKET unset |
| s3_read_large_cold | astropy_fsspec_s3 |  |  |  |  |  |  | SKIPPED: no S3 server: TFH_REMOTE_S3_BUCKET unset |
| s3_read_large_cold | fitsio_staged |  |  |  |  |  |  | SKIPPED: no S3 server: TFH_REMOTE_S3_BUCKET unset |
| s3_cutout_rice_cold | torchfits (installed) |  |  |  |  |  |  | SKIPPED: no S3 server: TFH_REMOTE_S3_BUCKET unset |
| s3_cutout_rice_cold | astropy_fsspec_s3 |  |  |  |  |  |  | SKIPPED: no S3 server: TFH_REMOTE_S3_BUCKET unset |
| s3_cutout_rice_cold | fitsio_staged |  |  |  |  |  |  | SKIPPED: no S3 server: TFH_REMOTE_S3_BUCKET unset |
| s3_table_columns_cold | torchfits (installed) |  |  |  |  |  |  | SKIPPED: no S3 server: TFH_REMOTE_S3_BUCKET unset |
| s3_table_columns_cold | astropy_fsspec_s3 |  |  |  |  |  |  | SKIPPED: no S3 server: TFH_REMOTE_S3_BUCKET unset |
| s3_table_columns_cold | fitsio_staged |  |  |  |  |  |  | SKIPPED: no S3 server: TFH_REMOTE_S3_BUCKET unset |
| s3_small_files_cold | torchfits (installed) |  |  |  |  |  |  | SKIPPED: no S3 server: TFH_REMOTE_S3_BUCKET unset |
| s3_small_files_cold | s3fs |  |  |  |  |  |  | SKIPPED: no S3 server: TFH_REMOTE_S3_BUCKET unset |
| s3_small_files_cold | rclone |  |  |  |  |  |  | SKIPPED: no S3 server: TFH_REMOTE_S3_BUCKET unset |
| s3_small_files_cold | obstore |  |  |  |  |  |  | SKIPPED: no S3 server: TFH_REMOTE_S3_BUCKET unset |
| s3_small_files_cold | s5cmd |  |  |  |  |  |  | SKIPPED: no S3 server: TFH_REMOTE_S3_BUCKET unset |
| s3_small_files_cold | awscli |  |  |  |  |  |  | SKIPPED: no S3 server: TFH_REMOTE_S3_BUCKET unset |
| s3_loader_epoch_cold | torchfits (installed) |  |  |  |  |  |  | SKIPPED: no S3 server: TFH_REMOTE_S3_BUCKET unset |
| s3_loader_epoch_cold | astropy_fsspec_s3 |  |  |  |  |  |  | SKIPPED: no S3 server: TFH_REMOTE_S3_BUCKET unset |
| s3_loader_epoch_cold | fitsio_staged |  |  |  |  |  |  | SKIPPED: no S3 server: TFH_REMOTE_S3_BUCKET unset |
| s3_loader_epoch_cold | s5cmd |  |  |  |  |  |  | SKIPPED: no S3 server: TFH_REMOTE_S3_BUCKET unset |
| s3_loader_epoch_warm | torchfits (installed) |  |  |  |  |  |  | SKIPPED: no S3 server: TFH_REMOTE_S3_BUCKET unset |
| s3_loader_epoch_warm | astropy_staged |  |  |  |  |  |  | SKIPPED: no S3 server: TFH_REMOTE_S3_BUCKET unset |
| s3_loader_epoch_warm | fitsio_staged |  |  |  |  |  |  | SKIPPED: no S3 server: TFH_REMOTE_S3_BUCKET unset |
| pub_header_cold | torchfits (installed) | 369.0 ms | 0.0 |  |  |  |  | OK |
| pub_header_cold | astropy_fsspec_s3 | 1980.7 ms | 0.0 |  |  |  |  | OK |
| pub_header_cold | s3fs | 376.8 ms | 0.0 |  |  |  |  | OK |
| pub_header_cold | fitsio_staged | 3436.3 ms | 0.0 |  |  |  |  | OK |
| pub_cutout_cold | torchfits (installed) | 767.3 ms | 0.3 |  |  |  |  | OK |
| pub_cutout_cold | astropy_fsspec_s3 | 1904.7 ms | 0.1 |  |  |  |  | OK |
| pub_cutout_cold | fitsio_staged | 3406.1 ms | 0.1 |  |  |  |  | OK |
| pub_cutout_rice_cold | torchfits (installed) | 280.4 ms | 0.9 |  |  |  |  | OK |
| pub_cutout_rice_cold | astropy_fsspec_s3 | 2397.1 ms | 0.1 |  |  |  |  | OK |
| pub_cutout_rice_cold | fitsio_staged | 2808.7 ms | 0.1 |  |  |  |  | OK |
| pub_read_cold | torchfits (installed) | 1833.4 ms | 122.3 |  |  |  |  | OK |
| pub_read_cold | astropy_fsspec_s3 | 5320.2 ms | 42.1 |  |  |  |  | OK |
| pub_read_cold | fitsio_staged | 3409.3 ms | 65.8 |  |  |  |  | OK |
| pub_fetch_cold | torchfits (installed) | 2109.0 ms | 32.0 |  |  |  |  | OK |
| pub_fetch_cold | s3fs | 3006.1 ms | 22.5 |  |  |  |  | OK |
| pub_fetch_cold | obstore | 3319.3 ms | 20.4 |  |  |  |  | OK |
| pub_fetch_cold | s5cmd | 3488.3 ms | 19.4 |  |  |  |  | OK |
| pub_fetch_cold | awscli | 3443.9 ms | 19.6 |  |  |  |  | OK |
| vos_fetch_large_cold | torchfits (installed) | 450.2 ms | 37.3 |  |  |  |  | OK |
| vos_fetch_large_cold | vcp | 844.5 ms | 19.9 |  |  |  |  | OK |
| vos_fetch_large_cold | vos_client | 440.7 ms | 38.1 |  |  |  |  | OK |
| vos_small_files_cold | torchfits (installed) | 4224.7 ms | 0.6 | 30 |  |  |  | OK |
| vos_small_files_cold | vcp |  |  |  |  |  |  | ERROR: RuntimeError: vcp exited 255: ERROR:: Failure at server while copying vos:<user>/tfh-benc |
| vos_small_files_cold | vos_client | 3299.0 ms | 0.8 | 39 |  |  |  | OK |
| fs_stage_small_files | torchfits (installed) | 53.7 ms | 48.1 | 2385 |  |  |  | OK |
| fs_stage_small_files | cp | 21.4 ms | 120.4 | 5971 |  |  |  | OK |
| fs_stage_small_files | rsync | 89.7 ms | 28.8 | 1427 |  |  |  | OK |
| fs_stage_small_files | shutil | 16.7 ms | 154.1 | 7645 |  |  |  | OK |
| fs_stage_large_files | torchfits (installed) | 27.4 ms | 2000.7 | 146 |  |  |  | OK |
| fs_stage_large_files | cp | 78.8 ms | 696.5 | 51 |  |  |  | OK |
| fs_stage_large_files | rsync | 204.3 ms | 268.5 | 20 |  |  |  | OK |
| fs_stage_large_files | shutil | 40.0 ms | 1371.1 | 100 |  |  |  | OK |

## Comparators

| arm | version |
|---|---|
| astropy_fsspec | astropy 8.0.3, fsspec 2026.9.0, aiohttp 3.14.5 |
| astropy_fsspec_s3 | astropy 8.0.3, fsspec 2026.9.0, s3fs 2026.9.0 |
| astropy_staged | astropy 8.0.3 |
| awscli | aws-cli/2.43.1 Python/3.13.18 Linux/5.14.0-741.22.1.el9_9.x86_64 source/x86_64.debian.13 |
| cp | cp (GNU coreutils) 9.7 |
| fitsio_staged | fitsio 1.4.2, fsspec 2026.9.0 |
| fsspec | fsspec 2026.9.0, aiohttp 3.14.5 |
| obstore | obstore 0.12.1 |
| rclone | rclone v1.76.0 |
| rsync | rsync  version 3.5.2  protocol version 33 |
| s3fs | s3fs 2026.9.0 |
| s5cmd | v0.0.0-dev |
| shutil | python stdlib |
| vcp | vos 3.7 |
| vos_client | vos ? |
| VOSpace service | unavailable: vcp/vos talk to CANFAR's VOSpace service only (no local server); the vos_* cases run on CANFAR (scripts/canfar_remote_lane.sh) |
| GPU idle fraction | unavailable: needs a GPU training step; measured by the ML lane (H9) on CANFAR GPU sessions, not here |

