# Remote lane: remote_ci_wan_linux_x86_64_20261206_065748

Tier `ci`, network profile `wan`. Every arm runs interleaved in one session (bench-ab); cold arms empty their caches before every timed call, warm arms fill them once.

## torchfits (candidate) vs fastest peer, remote_ci_wan_linux_x86_64_20261206_065748

ratio = candidate / baseline time (< 1: candidate faster); 25 cases, geomean 0.703; win 18, tie 6, loss 1, error 0, missing 0, skipped 7.
Noise floor: none measured; flat 5%; within-session floors.

### By domain

| domain | n | geomean | win | tie | loss | error |
|---|---|---|---|---|---|---|
| remote | 25 | 0.703 | 18 | 6 | 1 | 0 |

### By operation

| operation | n | geomean | win | tie | loss | error |
|---|---|---|---|---|---|---|
| cutout | 4 | 0.321 | 4 | 0 | 0 | 0 |
| epoch | 4 | 0.880 | 3 | 1 | 0 | 0 |
| fetch | 2 | 0.985 | 0 | 2 | 0 | 0 |
| fetch_many | 2 | 0.816 | 2 | 0 | 0 | 0 |
| first_batch | 1 | 0.430 | 1 | 0 | 0 | 0 |
| first_byte | 1 | 1.003 | 0 | 1 | 0 | 0 |
| projection | 3 | 0.611 | 3 | 0 | 0 | 0 |
| read_full | 4 | 0.796 | 3 | 1 | 0 | 0 |
| row_slice | 1 | 0.237 | 1 | 0 | 0 | 0 |
| stage | 2 | 2.003 | 1 | 0 | 1 | 0 |
| where | 1 | 0.957 | 0 | 1 | 0 | 0 |

### Losses (1)

| case | operation | vs | baseline | candidate | ratio | 95% CI | floor |
|---|---|---|---|---|---|---|---|
| fs_stage_small_files | stage | cp | 7.9 ms | 54.3 ms | 6.880 | [6.713, 6.972] | 5% |

### Wins (18, top 18)

| case | operation | vs | baseline | candidate | ratio | 95% CI | floor |
|---|---|---|---|---|---|---|---|
| http_table_rows_cold | row_slice | fitsio_staged | 187 ms | 44.4 ms | 0.237 | [0.236, 0.238] | 5% |
| s3_cutout_rice_cold | cutout | astropy_fsspec_s3 | 195 ms | 53.6 ms | 0.275 | [0.271, 0.276] | 5% |
| http_table_columns_warm | projection | astropy_staged | 5.51 ms | 1.63 ms | 0.296 | [0.288, 0.303] | 5% |
| http_cutout_rice_cold | cutout | fitsio_staged | 153 ms | 49.3 ms | 0.322 | [0.320, 0.323] | 5% |
| http_cutout_plain_cold | cutout | fitsio_staged | 186 ms | 60.5 ms | 0.326 | [0.325, 0.327] | 5% |
| http_cutout_rice_warm | cutout | fitsio_staged | 7.99 ms | 2.95 ms | 0.369 | [0.362, 0.375] | 5% |
| http_loader_first_batch_cold | first_batch | fitsio_staged | 152 ms | 65.5 ms | 0.430 | [0.420, 0.485] | 5% |
| fs_stage_large_files | stage | shutil | 17.9 ms | 10.4 ms | 0.583 | [0.576, 0.603] | 5% |
| http_read_large_warm | read_full | astropy_staged | 2.56 ms | 1.71 ms | 0.667 | [0.658, 0.677] | 5% |
| http_mef_ext_cold | read_full | fitsio_staged | 102 ms | 72.6 ms | 0.713 | [0.706, 0.722] | 5% |
| http_small_files_cold | fetch_many | fsspec | 149 ms | 121 ms | 0.813 | [0.809, 0.824] | 5% |
| s3_small_files_cold | fetch_many | s5cmd | 135 ms | 111 ms | 0.819 | [0.808, 0.864] | 5% |
| s3_table_columns_cold | projection | astropy_fsspec_s3 | 231 ms | 190 ms | 0.823 | [0.822, 0.826] | 5% |
| s3_read_large_cold | read_full | astropy_fsspec_s3 | 222 ms | 190 ms | 0.853 | [0.841, 0.869] | 5% |
| http_loader_epoch_cold | epoch | fitsio_staged | 161 ms | 141 ms | 0.878 | [0.858, 0.920] | 5% |
| http_loader_epoch_warm | epoch | fitsio_staged | 9.46 ms | 8.33 ms | 0.880 | [0.864, 0.905] | 5% |
| s3_loader_epoch_warm | epoch | fitsio_staged | 9.48 ms | 8.41 ms | 0.888 | [0.866, 0.908] | 5% |
| http_table_columns_cold | projection | fitsio_staged | 201 ms | 187 ms | 0.934 | [0.933, 0.934] | 5% |

### Ties (6, slowest 6)

| case | operation | vs | baseline | candidate | ratio | 95% CI | floor |
|---|---|---|---|---|---|---|---|
| http_header_cold | first_byte | fsspec | 21.8 ms | 21.9 ms | 1.003 | [1.001, 1.007] | 5% |
| http_fetch_large_cold | fetch | fsspec | 185 ms | 185 ms | 1.001 | [1.000, 1.002] | 5% |
| http_read_large_cold | read_full | fitsio_staged | 189 ms | 187 ms | 0.988 | [0.986, 0.990] | 5% |
| s3_fetch_large_cold | fetch | obstore | 199 ms | 193 ms | 0.970 | [0.958, 0.974] | 5% |
| http_table_where_cold | where | fitsio_staged | 196 ms | 188 ms | 0.957 | [0.957, 0.959] | 5% |
| s3_loader_epoch_cold | epoch | s5cmd | 145 ms | 126 ms | 0.872 | [0.846, 5.809] | 5% |

### Not compared (7)

| case | operation | verdict | note |
|---|---|---|---|
| pub_cutout_cold | cutout | skipped | TFH_REMOTE_PUBLIC unset: the public-bucket cases read AWS open data over the internet |
| pub_cutout_rice_cold | cutout | skipped | TFH_REMOTE_PUBLIC unset: the public-bucket cases read AWS open data over the internet |
| pub_fetch_cold | fetch | skipped | TFH_REMOTE_PUBLIC unset: the public-bucket cases read AWS open data over the internet |
| pub_header_cold | first_byte | skipped | TFH_REMOTE_PUBLIC unset: the public-bucket cases read AWS open data over the internet |
| pub_read_cold | read | skipped | TFH_REMOTE_PUBLIC unset: the public-bucket cases read AWS open data over the internet |
| vos_fetch_large_cold | fetch | skipped | TFH_REMOTE_VOS unset: VOSpace cases run on CANFAR only (scripts/canfar_remote_lane.sh) |
| vos_small_files_cold | fetch_many | skipped | TFH_REMOTE_VOS unset: VOSpace cases run on CANFAR only (scripts/canfar_remote_lane.sh) |



## Per arm

| case | arm | median | MB/s | items/s | net MB | requests | hit rate | status |
|---|---|---|---|---|---|---|---|---|
| http_header_cold | torchfits (release) | 246.6 ms | 0.0 |  | 16.85 | 4 | 0.00 | OK |
| http_header_cold | torchfits (candidate) | 21.9 ms | 0.1 |  | 0.02 | 1 | 0.00 | OK |
| http_header_cold | astropy_fsspec | 91.2 ms | 0.0 |  | 5.24 | 2 | 0.00 | OK |
| http_header_cold | fsspec | 21.8 ms | 0.1 |  | 0.00 | 1 | 0.00 | OK |
| http_header_cold | fitsio_staged | 185.0 ms | 0.0 |  | 16.78 | 1 | 0.00 | OK |
| http_fetch_large_cold | torchfits (release) | 194.1 ms | 86.5 |  | 16.78 | 1 | 0.00 | OK |
| http_fetch_large_cold | torchfits (candidate) | 184.8 ms | 90.8 |  | 16.78 | 1 | 0.00 | OK |
| http_fetch_large_cold | fsspec | 184.6 ms | 90.9 |  | 16.78 | 1 | 0.00 | OK |
| http_fetch_large_cold | rclone | 236.8 ms | 70.9 |  | 16.78 | 1 | 0.00 | OK |
| http_read_large_cold | torchfits (release) | 2473.3 ms | 6.8 |  | 168.47 | 40 | 0.00 | OK |
| http_read_large_cold | torchfits (candidate) | 186.9 ms | 89.8 |  | 16.78 | 1 | 0.00 | OK |
| http_read_large_cold | astropy_fsspec | 285.6 ms | 58.8 |  | 22.02 | 3 | 0.00 | OK |
| http_read_large_cold | fitsio_staged | 189.2 ms | 88.7 |  | 16.78 | 1 | 0.00 | OK |
| http_read_large_warm | torchfits (release) | 9.1 ms | 1843.1 |  | 0.00 | 0 | 1.00 | OK |
| http_read_large_warm | torchfits (candidate) | 1.7 ms | 9818.8 |  | 0.00 | 0 | 1.00 | OK |
| http_read_large_warm | astropy_staged | 2.6 ms | 6553.7 |  | 0.00 | 0 | 1.00 | OK |
| http_read_large_warm | fitsio_staged | 4.1 ms | 4045.2 |  | 0.00 | 0 | 1.00 | OK |
| http_mef_ext_cold | torchfits (release) | 1628.1 ms | 5.2 |  | 85.01 | 40 | 0.00 | OK |
| http_mef_ext_cold | torchfits (candidate) | 72.6 ms | 116.1 |  | 1.13 | 6 | 0.00 | OK |
| http_mef_ext_cold | astropy_fsspec | 181.4 ms | 46.5 |  | 8.44 | 3 | 0.00 | OK |
| http_mef_ext_cold | fitsio_staged | 101.9 ms | 82.8 |  | 8.44 | 1 | 0.00 | OK |
| http_cutout_plain_cold | torchfits (release) | 69.0 ms | 3.8 |  | 2.10 | 2 | 0.00 | OK |
| http_cutout_plain_cold | torchfits (candidate) | 60.5 ms | 4.3 |  | 2.16 | 2 | 0.00 | OK |
| http_cutout_plain_cold | astropy_fsspec | 235.1 ms | 1.1 |  | 15.72 | 4 | 0.00 | OK |
| http_cutout_plain_cold | fitsio_staged | 185.7 ms | 1.4 |  | 16.78 | 1 | 0.00 | OK |
| http_cutout_rice_cold | torchfits (release) | 214.5 ms | 0.6 |  | 12.85 | 3 | 0.00 | OK |
| http_cutout_rice_cold | torchfits (candidate) | 49.3 ms | 2.7 |  | 0.86 | 2 | 0.00 | OK |
| http_cutout_rice_cold | astropy_fsspec | 292.2 ms | 0.4 |  | 15.73 | 4 | 0.00 | OK |
| http_cutout_rice_cold | fitsio_staged | 153.4 ms | 0.9 |  | 12.84 | 1 | 0.00 | OK |
| http_cutout_rice_warm | torchfits (release) | 60.5 ms | 2.2 |  | 0.01 | 2 | 0.00 | OK |
| http_cutout_rice_warm | torchfits (candidate) | 2.9 ms | 44.5 |  | 0.00 | 0 | 1.00 | OK |
| http_cutout_rice_warm | astropy_staged | 20.4 ms | 6.4 |  | 0.00 | 0 | 1.00 | OK |
| http_cutout_rice_warm | fitsio_staged | 8.0 ms | 16.4 |  | 0.00 | 0 | 1.00 | OK |
| http_table_rows_cold | torchfits (release) | 247.3 ms | 1.8 |  | 16.87 | 4 | 0.00 | OK |
| http_table_rows_cold | torchfits (candidate) | 44.4 ms | 10.1 |  | 0.49 | 2 | 0.00 | OK |
| http_table_rows_cold | astropy_fsspec | 303.7 ms | 1.5 |  | 22.04 | 3 | 0.00 | OK |
| http_table_rows_cold | fitsio_staged | 187.2 ms | 2.4 |  | 16.81 | 1 | 0.00 | OK |
| http_table_columns_cold | torchfits (release) | 250.7 ms | 19.1 |  | 16.87 | 4 | 0.00 | OK |
| http_table_columns_cold | torchfits (candidate) | 187.4 ms | 25.6 |  | 16.81 | 1 | 0.00 | OK |
| http_table_columns_cold | astropy_fsspec | 300.1 ms | 16.0 |  | 22.04 | 3 | 0.00 | OK |
| http_table_columns_cold | fitsio_staged | 200.8 ms | 23.9 |  | 16.81 | 1 | 0.00 | OK |
| http_table_where_cold | torchfits (release) | 744.5 ms | 2.1 |  | 50.62 | 12 | 0.00 | OK |
| http_table_where_cold | torchfits (candidate) | 187.6 ms | 8.5 |  | 16.81 | 1 | 0.00 | OK |
| http_table_where_cold | astropy_fsspec | 322.7 ms | 5.0 |  | 22.04 | 3 | 0.00 | OK |
| http_table_where_cold | fitsio_staged | 195.9 ms | 8.2 |  | 16.81 | 1 | 0.00 | OK |
| http_table_columns_warm | torchfits (release) | 1.5 ms | 3182.1 |  | 0.00 | 0 | 1.00 | OK |
| http_table_columns_warm | torchfits (candidate) | 1.6 ms | 2936.4 |  | 0.00 | 0 | 1.00 | OK |
| http_table_columns_warm | astropy_staged | 5.5 ms | 870.6 |  | 0.00 | 0 | 1.00 | OK |
| http_table_columns_warm | fitsio_staged | 15.5 ms | 309.0 |  | 0.00 | 0 | 1.00 | OK |
| http_small_files_cold | torchfits (release) | 400.3 ms | 6.4 | 320 | 2.58 | 128 | 0.00 | OK |
| http_small_files_cold | torchfits (candidate) | 121.3 ms | 21.3 | 1056 | 2.58 | 128 | 0.00 | OK |
| http_small_files_cold | fsspec | 149.1 ms | 17.3 | 859 | 2.58 | 128 | 0.00 | OK |
| http_small_files_cold | rclone | 2423.3 ms | 1.1 | 53 | 2.58 | 258 | 0.00 | OK |
| http_loader_first_batch_cold | torchfits (release) | 185.8 ms | 1.7 | 86 | 0.36 | 18 | 0.00 | OK |
| http_loader_first_batch_cold | torchfits (candidate) | 65.5 ms | 4.9 | 244 | 1.31 | 65 | 0.00 | OK |
| http_loader_first_batch_cold | astropy_fsspec | 1344.6 ms | 0.2 | 12 | 0.32 | 32 | 0.00 | OK |
| http_loader_first_batch_cold | fitsio_staged | 152.3 ms | 2.1 | 105 | 2.58 | 128 | 0.00 | OK |
| http_loader_epoch_cold | torchfits (release) | 1305.5 ms | 2.0 | 98 | 2.58 | 128 | 0.00 | OK |
| http_loader_epoch_cold | torchfits (candidate) | 141.0 ms | 18.3 | 908 | 2.58 | 128 | 0.00 | OK |
| http_loader_epoch_cold | astropy_fsspec | 10.76 s | 0.2 | 12 | 2.58 | 256 | 0.00 | OK |
| http_loader_epoch_cold | fitsio_staged | 160.7 ms | 16.1 | 797 | 2.58 | 128 | 0.00 | OK |
| http_loader_epoch_warm | torchfits (release) | 24.1 ms | 107.1 | 5310 | 0.00 | 0 | 1.00 | OK |
| http_loader_epoch_warm | torchfits (candidate) | 8.3 ms | 309.7 | 15363 | 0.00 | 0 | 1.00 | OK |
| http_loader_epoch_warm | astropy_staged | 61.6 ms | 41.9 | 2076 | 0.00 | 0 | 1.00 | OK |
| http_loader_epoch_warm | fitsio_staged | 9.5 ms | 272.6 | 13524 | 0.00 | 0 | 1.00 | OK |
| s3_fetch_large_cold | torchfits (release) |  |  |  |  |  |  | SKIPPED: torchfits has no s3:// object-store source yet; the arm runs once torchfits.data.remote ac |
| s3_fetch_large_cold | torchfits (candidate) | 193.0 ms | 86.9 |  | 16.78 | 0 | 0.00 | OK |
| s3_fetch_large_cold | s3fs | 242.7 ms | 69.1 |  | 16.78 | 1 | 0.00 | OK |
| s3_fetch_large_cold | rclone | 289.7 ms | 57.9 |  | 16.78 | 1 | 0.00 | OK |
| s3_fetch_large_cold | obstore | 199.0 ms | 84.3 |  | 16.78 | 1 | 0.00 | OK |
| s3_fetch_large_cold | s5cmd | 218.5 ms | 76.8 |  | 16.78 | 1 | 0.00 | OK |
| s3_fetch_large_cold | awscli | 760.6 ms | 22.1 |  | 16.78 | 3 | 0.00 | OK |
| s3_read_large_cold | torchfits (release) |  |  |  |  |  |  | SKIPPED: torchfits has no s3:// object-store source yet; the arm runs once torchfits.data.remote ac |
| s3_read_large_cold | torchfits (candidate) | 189.8 ms | 88.4 |  | 16.78 | 0 | 0.00 | OK |
| s3_read_large_cold | astropy_fsspec_s3 | 222.4 ms | 75.5 |  | 16.78 | 0 | 0.00 | OK |
| s3_read_large_cold | fitsio_staged | 248.1 ms | 67.6 |  | 16.78 | 1 | 0.00 | OK |
| s3_cutout_rice_cold | torchfits (release) |  |  |  |  |  |  | SKIPPED: torchfits has no s3:// object-store source yet; the arm runs once torchfits.data.remote ac |
| s3_cutout_rice_cold | torchfits (candidate) | 53.6 ms | 2.4 |  | 0.87 | 0 | 0.00 | OK |
| s3_cutout_rice_cold | astropy_fsspec_s3 | 194.9 ms | 0.7 |  | 12.84 | 0 | 0.00 | OK |
| s3_cutout_rice_cold | fitsio_staged | 211.9 ms | 0.6 |  | 12.84 | 1 | 0.00 | OK |
| s3_table_columns_cold | torchfits (release) |  |  |  |  |  |  | SKIPPED: torchfits has no s3:// object-store source yet; the arm runs once torchfits.data.remote ac |
| s3_table_columns_cold | torchfits (candidate) | 189.8 ms | 25.3 |  | 16.81 | 0 | 0.00 | OK |
| s3_table_columns_cold | astropy_fsspec_s3 | 230.6 ms | 20.8 |  | 16.81 | 0 | 0.00 | OK |
| s3_table_columns_cold | fitsio_staged | 259.5 ms | 18.5 |  | 16.81 | 1 | 0.00 | OK |
| s3_small_files_cold | torchfits (release) |  |  |  |  |  |  | SKIPPED: torchfits has no s3:// object-store source yet; the arm runs once torchfits.data.remote ac |
| s3_small_files_cold | torchfits (candidate) | 110.6 ms | 23.3 | 1157 | 2.66 | 0 | 0.00 | OK |
| s3_small_files_cold | s3fs | 440.6 ms | 5.9 | 291 | 2.66 | 10 | 0.00 | OK |
| s3_small_files_cold | rclone | 843.5 ms | 3.1 | 152 | 2.68 | 4 | 0.00 | OK |
| s3_small_files_cold | obstore | 198.1 ms | 13.0 | 646 | 2.65 | 16 | 0.00 | OK |
| s3_small_files_cold | s5cmd | 135.0 ms | 19.1 | 948 | 2.66 | 128 | 0.00 | OK |
| s3_small_files_cold | awscli | 1019.0 ms | 2.5 | 126 | 2.68 | 11 | 0.00 | OK |
| s3_loader_epoch_cold | torchfits (release) |  |  |  |  |  |  | SKIPPED: torchfits has no s3:// object-store source yet; the arm runs once torchfits.data.remote ac |
| s3_loader_epoch_cold | torchfits (candidate) | 126.3 ms | 20.4 | 1014 | 2.66 | 0 | 0.00 | OK |
| s3_loader_epoch_cold | astropy_fsspec_s3 | 6160.9 ms | 0.4 | 21 | 2.73 | 0 | 0.00 | OK |
| s3_loader_epoch_cold | fitsio_staged | 450.0 ms | 5.7 | 284 | 2.66 | 10 | 0.00 | OK |
| s3_loader_epoch_cold | s5cmd | 144.8 ms | 17.8 | 884 | 2.66 | 128 | 0.00 | OK |
| s3_loader_epoch_warm | torchfits (release) |  |  |  |  |  |  | SKIPPED: torchfits has no s3:// object-store source yet; the arm runs once torchfits.data.remote ac |
| s3_loader_epoch_warm | torchfits (candidate) | 8.4 ms | 306.7 | 15212 | 0.00 | 0 | 1.00 | OK |
| s3_loader_epoch_warm | astropy_staged | 61.3 ms | 42.1 | 2088 | 0.00 | 0 | 1.00 | OK |
| s3_loader_epoch_warm | fitsio_staged | 9.5 ms | 272.3 | 13507 | 0.00 | 0 | 1.00 | OK |
| pub_header_cold | torchfits (release) |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_PUBLIC unset: the public-bucket cases read AWS open data over the internet |
| pub_header_cold | torchfits (candidate) |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_PUBLIC unset: the public-bucket cases read AWS open data over the internet |
| pub_header_cold | astropy_fsspec_s3 |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_PUBLIC unset: the public-bucket cases read AWS open data over the internet |
| pub_header_cold | s3fs |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_PUBLIC unset: the public-bucket cases read AWS open data over the internet |
| pub_header_cold | fitsio_staged |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_PUBLIC unset: the public-bucket cases read AWS open data over the internet |
| pub_cutout_cold | torchfits (release) |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_PUBLIC unset: the public-bucket cases read AWS open data over the internet |
| pub_cutout_cold | torchfits (candidate) |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_PUBLIC unset: the public-bucket cases read AWS open data over the internet |
| pub_cutout_cold | astropy_fsspec_s3 |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_PUBLIC unset: the public-bucket cases read AWS open data over the internet |
| pub_cutout_cold | fitsio_staged |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_PUBLIC unset: the public-bucket cases read AWS open data over the internet |
| pub_cutout_rice_cold | torchfits (release) |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_PUBLIC unset: the public-bucket cases read AWS open data over the internet |
| pub_cutout_rice_cold | torchfits (candidate) |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_PUBLIC unset: the public-bucket cases read AWS open data over the internet |
| pub_cutout_rice_cold | astropy_fsspec_s3 |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_PUBLIC unset: the public-bucket cases read AWS open data over the internet |
| pub_cutout_rice_cold | fitsio_staged |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_PUBLIC unset: the public-bucket cases read AWS open data over the internet |
| pub_read_cold | torchfits (release) |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_PUBLIC unset: the public-bucket cases read AWS open data over the internet |
| pub_read_cold | torchfits (candidate) |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_PUBLIC unset: the public-bucket cases read AWS open data over the internet |
| pub_read_cold | astropy_fsspec_s3 |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_PUBLIC unset: the public-bucket cases read AWS open data over the internet |
| pub_read_cold | fitsio_staged |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_PUBLIC unset: the public-bucket cases read AWS open data over the internet |
| pub_fetch_cold | torchfits (release) |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_PUBLIC unset: the public-bucket cases read AWS open data over the internet |
| pub_fetch_cold | torchfits (candidate) |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_PUBLIC unset: the public-bucket cases read AWS open data over the internet |
| pub_fetch_cold | s3fs |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_PUBLIC unset: the public-bucket cases read AWS open data over the internet |
| pub_fetch_cold | obstore |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_PUBLIC unset: the public-bucket cases read AWS open data over the internet |
| pub_fetch_cold | s5cmd |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_PUBLIC unset: the public-bucket cases read AWS open data over the internet |
| pub_fetch_cold | awscli |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_PUBLIC unset: the public-bucket cases read AWS open data over the internet |
| vos_fetch_large_cold | torchfits (release) |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_VOS unset: VOSpace cases run on CANFAR only (scripts/canfar_remote_lane.sh) |
| vos_fetch_large_cold | torchfits (candidate) |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_VOS unset: VOSpace cases run on CANFAR only (scripts/canfar_remote_lane.sh) |
| vos_fetch_large_cold | vcp |  |  |  |  |  |  | SKIPPED: vcp not on PATH (pip install vos (CANFAR)) |
| vos_fetch_large_cold | vos_client |  |  |  |  |  |  | SKIPPED: python module vos unavailable (ModuleNotFoundError) |
| vos_small_files_cold | torchfits (release) |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_VOS unset: VOSpace cases run on CANFAR only (scripts/canfar_remote_lane.sh) |
| vos_small_files_cold | torchfits (candidate) |  |  |  |  |  |  | SKIPPED: TFH_REMOTE_VOS unset: VOSpace cases run on CANFAR only (scripts/canfar_remote_lane.sh) |
| vos_small_files_cold | vcp |  |  |  |  |  |  | SKIPPED: vcp not on PATH (pip install vos (CANFAR)) |
| vos_small_files_cold | vos_client |  |  |  |  |  |  | SKIPPED: python module vos unavailable (ModuleNotFoundError) |
| fs_stage_small_files | torchfits (release) |  |  |  |  |  |  | SKIPPED: torchfits.stage is not in this subject yet |
| fs_stage_small_files | torchfits (candidate) | 54.3 ms | 47.5 | 2355 |  |  |  | OK |
| fs_stage_small_files | cp | 7.9 ms | 326.7 | 16205 |  |  |  | OK |
| fs_stage_small_files | rsync | 58.0 ms | 44.5 | 2206 |  |  |  | OK |
| fs_stage_small_files | shutil | 12.7 ms | 202.9 | 10065 |  |  |  | OK |
| fs_stage_large_files | torchfits (release) |  |  |  |  |  |  | SKIPPED: torchfits.stage is not in this subject yet |
| fs_stage_large_files | torchfits (candidate) | 10.4 ms | 5254.7 | 383 |  |  |  | OK |
| fs_stage_large_files | cp | 19.6 ms | 2799.6 | 204 |  |  |  | OK |
| fs_stage_large_files | rsync | 95.2 ms | 576.0 | 42 |  |  |  | OK |
| fs_stage_large_files | shutil | 17.9 ms | 3063.9 | 223 |  |  |  | OK |

## Fault matrix (RC-7)

| scenario | op | RC-7 wants | first attempt | user retry | requests | corrupt entry | meets RC-7 |
|---|---|---|---|---|---|---|---|
| 503 once | fetch | retry | ok | ok | 2 | none | yes |
| 503 once | read | retry | ok | ok | 2 | none | yes |
| 429 once, Retry-After 0.2 | fetch | retry | ok | ok | 2 | none | yes |
| 429 once, Retry-After 0.2 | read | retry | ok | ok | 2 | none | yes |
| 500 always | fetch | error | error (torchfits._sources.base.TransientFetchError: http://127.0.0.1:34125/big_f32.fits: HTTP 500 Internal Server Error) | error | 8 | none | yes |
| 500 always | read | error | error (torchfits._sources.base.TransientFetchError: http://127.0.0.1:34125/big_f32.fits: HTTP 500) | error | 8 | none | yes |
| truncated body once | fetch | retry | ok | ok | 2 | none | yes |
| truncated body once | read | retry | ok | ok | 3 | none | yes |
| connection reset once | fetch | retry | ok | ok | 2 | none | yes |
| connection reset once | read | retry | ok | ok | 3 | none | yes |
| truncated, then Range ignored | fetch | retry | ok | ok | 2 | none | yes |
| truncated, then Range ignored | read | retry | ok | ok | 12 | none | yes |
| stall past the timeout once | fetch | retry | ok | ok | 2 | none | yes |
| stall past the timeout once | read | retry | ok | ok | 2 | none | yes |

## Comparators

| arm | version |
|---|---|
| astropy_fsspec | astropy 8.0.3, fsspec 2026.9.0, aiohttp 3.14.5 |
| astropy_fsspec_s3 | astropy 8.0.3, fsspec 2026.9.0, s3fs 2026.9.0 |
| astropy_staged | astropy 8.0.3 |
| awscli | aws-cli/2.43.1 Python/3.13.18 Linux/7.0.0-1020-azure source/x86_64.ubuntu.26 |
| cp | cp (GNU coreutils) 9.7 |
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

