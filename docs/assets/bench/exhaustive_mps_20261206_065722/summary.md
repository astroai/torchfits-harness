# Benchmark Summary

- Run ID: `exhaustive_mps_20261206_065722`
- Scopes: `fits, fitstable`
- Total normalized rows: `4227`
- TorchFits deficit rows (all lags): `94`
- TorchFits significant deficits: `0`
- torchfits: `1.4.0rc4` (torch `2.14.1`)
- Hostname: `NRC-054711`
- CPUs: `8`
- torch.get_num_threads(): `4`
- Peak RSS (median across timed rows): `892.1 MB` (max `1344.4 MB`)

## Domain Coverage

| Domain | Rows | Skipped |
|---|---:|---:|
| fits | 2855 | 85 |
| fitstable | 1372 | 104 |

## Astronomer Scorecard

| Domain | Family | TorchFits First | Win Rate | Legacy In Ranking |
|---|---|---:|---:|---:|
| fits | smart | 312/312 | 100.0% | 0 |
| fits | specialized | 397/397 | 100.0% | 0 |
| fitstable | smart | 184/184 | 100.0% | 0 |
| fitstable | specialized | 216/216 | 100.0% | 0 |

- TorchFits devices observed in this run: `cpu, mps`
- Smart-family tables are the primary adoption view for astronomers (performance + portability).

## Adoption Checks

- `large-N` threshold: `n_points >= 100000`
- `small-N perceived` threshold: `torchfits_time_s < 0.000500s`
- `small-N max lag` threshold: `lag_ratio < 10.0x`

### Large-N Leadership

| Domain | Family | TorchFits First (large-N) | Win Rate |
|---|---|---:|---:|
| fitstable | smart | 70/70 | 100.0% |
| fitstable | specialized | 84/84 | 100.0% |

No large-N deficits detected.

### Small-N Visible Deficits

No small-N visible deficits detected.

## TorchFits Deficits (Not First)

### FITS - smart

| Case | Operation | TorchFits (s) | Winner | Winner (s) | Process peak RSS (MB) | Lag (x) | Behind (%) | mmap | host |
|---|---|---:|---|---:|---:|---:|---:|---|---|
| tiny_int64_3d [read_full] | read_full | 0.000186 | fitsio:fitsio_torch | 0.000119 | 892.6 | 1.561 | 56.15 | off | NRC-054711 |
| tiny_float32_1d [read_full] | read_full | 0.000076 | fitsio:fitsio_torch | 0.000054 | 892.6 | 1.398 | 39.76 | off | NRC-054711 |
| tiny_int32_2d [read_full] | read_full | 0.000075 | fitsio:fitsio_torch | 0.000055 | 892.6 | 1.373 | 37.30 | off | NRC-054711 |
| tiny_float32_3d [read_full] | read_full | 0.000077 | fitsio:fitsio_torch | 0.000057 | 892.6 | 1.358 | 35.83 | off | NRC-054711 |
| small_int16_1d [read_full] | read_full | 0.000076 | fitsio:fitsio_torch | 0.000057 | 892.6 | 1.341 | 34.09 | off | NRC-054711 |
| small_int64_3d [read_full @ mps] | read_full | 0.000749 | fitsio:fitsio_torch_device | 0.000561 | 911.0 | 1.336 | 33.58 | off | NRC-054711 |
| tiny_int64_1d [read_full] | read_full | 0.000075 | fitsio:fitsio_torch | 0.000056 | 892.6 | 1.330 | 32.99 | off | NRC-054711 |
| tiny_float64_1d [read_full] | read_full | 0.000075 | fitsio:fitsio_torch | 0.000057 | 892.6 | 1.323 | 32.31 | off | NRC-054711 |
| tiny_int8_3d [read_full] | read_full | 0.000076 | fitsio:fitsio_torch | 0.000059 | 892.6 | 1.293 | 29.35 | off | NRC-054711 |
| timeseries_frame_000 [read_full] | read_full | 0.000127 | fitsio:fitsio_torch | 0.000099 | 892.6 | 1.282 | 28.19 | off | NRC-054711 |
| small_float64_1d [read_full] | read_full | 0.000079 | fitsio:fitsio_torch | 0.000062 | 892.6 | 1.278 | 27.82 | off | NRC-054711 |
| tiny_float64_3d [read_full] | read_full | 0.000074 | fitsio:fitsio_torch | 0.000058 | 892.6 | 1.261 | 26.14 | off | NRC-054711 |
| large_int16_1d [read_full @ mps] | read_full | 0.000784 | fitsio:fitsio_torch_device | 0.000623 | 910.0 | 1.260 | 25.98 | off | NRC-054711 |
| tiny_int16_2d [read_full] | read_full | 0.000071 | fitsio:fitsio_torch | 0.000056 | 892.6 | 1.257 | 25.74 | off | NRC-054711 |
| tiny_int16_1d [read_full] | read_full | 0.000066 | fitsio:fitsio_torch | 0.000052 | 892.6 | 1.257 | 25.68 | off | NRC-054711 |
| timeseries_frame_000 [read_full @ mps] | read_full | 0.000344 | fitsio:fitsio_torch_device | 0.000277 | 911.0 | 1.241 | 24.10 | off | NRC-054711 |
| tiny_int8_2d [read_full] | read_full | 0.000068 | fitsio:fitsio_torch | 0.000055 | 892.6 | 1.239 | 23.86 | off | NRC-054711 |
| tiny_int32_1d [read_full] | read_full | 0.000065 | fitsio:fitsio_torch | 0.000053 | 892.6 | 1.228 | 22.77 | off | NRC-054711 |
| tiny_int32_3d [read_full] | read_full | 0.000069 | fitsio:fitsio_torch | 0.000057 | 892.6 | 1.223 | 22.33 | off | NRC-054711 |
| tiny_int16_3d [read_full] | read_full | 0.000069 | fitsio:fitsio_torch | 0.000057 | 892.6 | 1.211 | 21.12 | off | NRC-054711 |
| small_float32_1d [read_full] | read_full | 0.000076 | fitsio:fitsio_torch | 0.000063 | 892.6 | 1.196 | 19.57 | off | NRC-054711 |
| small_float32_2d [read_full] | read_full | 0.000130 | fitsio:fitsio_torch | 0.000111 | 892.6 | 1.179 | 17.85 | off | NRC-054711 |
| small_int8_1d [read_full] | read_full | 0.000069 | fitsio:fitsio_torch | 0.000059 | 892.6 | 1.159 | 15.91 | off | NRC-054711 |
| tiny_int64_2d [read_full] | read_full | 0.000068 | fitsio:fitsio_torch | 0.000059 | 892.6 | 1.152 | 15.16 | off | NRC-054711 |
| small_int32_1d [read_full] | read_full | 0.000069 | fitsio:fitsio_torch | 0.000061 | 892.6 | 1.142 | 14.23 | off | NRC-054711 |
| tiny_float32_2d [read_full] | read_full | 0.000068 | fitsio:fitsio_torch | 0.000060 | 892.6 | 1.141 | 14.08 | off | NRC-054711 |
| small_int32_2d [read_full @ mps] | read_full | 0.000313 | fitsio:fitsio_torch_device | 0.000275 | 911.0 | 1.140 | 13.99 | off | NRC-054711 |
| timeseries_frame_004 [read_full] | read_full | 0.000118 | fitsio:fitsio_torch | 0.000104 | 892.6 | 1.135 | 13.51 | off | NRC-054711 |
| small_float64_2d [read_full] | read_full | 0.000155 | fitsio:fitsio_torch | 0.000138 | 892.6 | 1.128 | 12.76 | off | NRC-054711 |
| tiny_float64_2d [read_full] | read_full | 0.000075 | fitsio:fitsio_torch | 0.000068 | 892.6 | 1.100 | 10.05 | off | NRC-054711 |
| small_uint16_2d [read_full @ mps] | read_full | 0.000338 | fitsio:fitsio_torch_device | 0.000309 | 911.0 | 1.092 | 9.21 | off | NRC-054711 |
| timeseries_frame_003 [read_full] | read_full | 0.000122 | fitsio:fitsio_torch | 0.000113 | 892.6 | 1.081 | 8.13 | off | NRC-054711 |
| small_int16_2d [read_full @ mps] | read_full | 0.000293 | fitsio:fitsio_torch_device | 0.000272 | 911.0 | 1.080 | 7.97 | off | NRC-054711 |
| timeseries_frame_003 [read_full @ mps] | read_full | 0.000303 | fitsio:fitsio_torch_device | 0.000286 | 911.0 | 1.060 | 5.97 | off | NRC-054711 |
| tiny_int8_1d [read_full] | read_full | 0.000084 | fitsio:fitsio_torch | 0.000079 | 892.6 | 1.058 | 5.85 | off | NRC-054711 |
| small_float32_2d [read_full @ mps] | read_full | 0.000306 | fitsio:fitsio_torch_device | 0.000291 | 911.0 | 1.052 | 5.22 | off | NRC-054711 |
| medium_int16_3d [read_full @ mps] | read_full | 0.000951 | fitsio:fitsio_torch_device | 0.000906 | 906.4 | 1.049 | 4.95 | off | NRC-054711 |
| timeseries_frame_002 [read_full] | read_full | 0.000107 | fitsio:fitsio_torch | 0.000104 | 892.6 | 1.034 | 3.38 | off | NRC-054711 |
| small_int64_1d [read_full] | read_full | 0.000072 | fitsio:fitsio_torch | 0.000070 | 892.6 | 1.022 | 2.20 | off | NRC-054711 |
| small_int64_1d [read_full @ mps] | read_full | 0.000250 | fitsio:fitsio_torch_device | 0.000245 | 911.0 | 1.021 | 2.09 | off | NRC-054711 |
| small_int32_2d [read_full] | read_full | 0.000130 | fitsio:fitsio_torch | 0.000128 | 892.6 | 1.017 | 1.73 | off | NRC-054711 |
| scaled_medium [read_full @ mps] | read_full | 0.001107 | fitsio:fitsio_torch_device | 0.001090 | 911.0 | 1.015 | 1.53 | off | NRC-054711 |
| medium_int16_1d [read_full @ mps] | read_full | 0.000294 | fitsio:fitsio_torch_device | 0.000290 | 901.3 | 1.014 | 1.44 | off | NRC-054711 |
| tiny_int16_3d [read_full @ mps] | read_full | 0.000246 | fitsio:fitsio_torch_device | 0.000243 | 911.0 | 1.011 | 1.10 | off | NRC-054711 |
| multi_mef_10ext [read_full] | read_full | 0.000196 | fitsio:fitsio_torch | 0.000194 | 892.6 | 1.011 | 1.05 | off | NRC-054711 |
| timeseries_frame_002 [read_full @ mps] | read_full | 0.000297 | fitsio:fitsio_torch_device | 0.000294 | 911.0 | 1.010 | 1.01 | off | NRC-054711 |
| medium_int32_1d [read_full @ mps] | read_full | 0.000290 | fitsio:fitsio_torch_device | 0.000289 | 906.4 | 1.004 | 0.37 | off | NRC-054711 |

### FITS - specialized

| Case | Operation | TorchFits (s) | Winner | Winner (s) | Process peak RSS (MB) | Lag (x) | Behind (%) | mmap | host |
|---|---|---:|---|---:|---:|---:|---:|---|---|
| medium_float32_1d [read_full @ mps] | read_full | 0.000477 | fitsio:fitsio_torch_device_specialized | 0.000305 | 918.0 | 1.563 | 56.32 | off | NRC-054711 |
| medium_int32_1d [read_full @ mps] | read_full | 0.000443 | fitsio:fitsio_torch_device_specialized | 0.000310 | 906.4 | 1.427 | 42.66 | off | NRC-054711 |
| tiny_int32_2d [read_full] | read_full | 0.000078 | fitsio:fitsio_torch | 0.000055 | 892.6 | 1.423 | 42.33 | off | NRC-054711 |
| small_int16_3d [read_full @ mps] | read_full | 0.000393 | fitsio:fitsio_torch_device_specialized | 0.000283 | 911.0 | 1.388 | 38.80 | off | NRC-054711 |
| tiny_float64_1d [read_full] | read_full | 0.000078 | fitsio:fitsio_torch | 0.000057 | 892.6 | 1.368 | 36.85 | off | NRC-054711 |
| tiny_int8_2d [read_full] | read_full | 0.000074 | fitsio:fitsio_torch | 0.000055 | 892.6 | 1.353 | 35.34 | off | NRC-054711 |
| small_int64_3d [read_full] | read_full | 0.000402 | fitsio:fitsio_torch | 0.000297 | 892.6 | 1.353 | 35.25 | off | NRC-054711 |
| tiny_int64_1d [read_full] | read_full | 0.000075 | fitsio:fitsio_torch | 0.000056 | 892.6 | 1.337 | 33.65 | off | NRC-054711 |
| timeseries_frame_000 [read_full @ mps] | read_full | 0.000375 | fitsio:fitsio_torch_device_specialized | 0.000290 | 911.0 | 1.296 | 29.64 | off | NRC-054711 |
| tiny_int32_3d [read_full] | read_full | 0.000073 | fitsio:fitsio_torch | 0.000057 | 892.6 | 1.295 | 29.55 | off | NRC-054711 |
| tiny_int16_1d [read_full] | read_full | 0.000067 | fitsio:fitsio_torch | 0.000052 | 892.6 | 1.291 | 29.11 | off | NRC-054711 |
| tiny_int16_2d [read_full] | read_full | 0.000072 | fitsio:fitsio_torch | 0.000056 | 892.6 | 1.283 | 28.32 | off | NRC-054711 |
| small_uint32_2d [read_full] | read_full | 0.000182 | fitsio:fitsio_torch | 0.000143 | 892.6 | 1.277 | 27.68 | off | NRC-054711 |
| tiny_int32_1d [read_full] | read_full | 0.000067 | fitsio:fitsio_torch | 0.000053 | 892.6 | 1.276 | 27.59 | off | NRC-054711 |
| small_int8_3d [read_full] | read_full | 0.000211 | fitsio:fitsio_torch | 0.000166 | 892.6 | 1.275 | 27.46 | off | NRC-054711 |
| tiny_float32_1d [read_full] | read_full | 0.000069 | fitsio:fitsio_torch | 0.000054 | 892.6 | 1.268 | 26.81 | off | NRC-054711 |
| small_int32_1d [read_full] | read_full | 0.000077 | fitsio:fitsio_torch | 0.000061 | 892.6 | 1.267 | 26.73 | off | NRC-054711 |
| small_float64_1d [read_full] | read_full | 0.000078 | fitsio:fitsio_torch | 0.000062 | 892.6 | 1.260 | 26.01 | off | NRC-054711 |
| tiny_float64_3d [read_full] | read_full | 0.000073 | fitsio:fitsio_torch | 0.000058 | 892.6 | 1.247 | 24.71 | off | NRC-054711 |
| small_int64_1d [read_full] | read_full | 0.000086 | fitsio:fitsio_torch | 0.000070 | 892.6 | 1.230 | 22.99 | off | NRC-054711 |
| tiny_int8_3d [read_full] | read_full | 0.000072 | fitsio:fitsio_torch | 0.000059 | 892.6 | 1.228 | 22.77 | off | NRC-054711 |
| scaled_small [read_full @ mps] | read_full | 0.000364 | fitsio:fitsio_torch_device_specialized | 0.000300 | 911.0 | 1.215 | 21.47 | off | NRC-054711 |
| small_int16_1d [read_full] | read_full | 0.000069 | fitsio:fitsio_torch | 0.000057 | 892.6 | 1.214 | 21.41 | off | NRC-054711 |
| tiny_int16_3d [read_full] | read_full | 0.000068 | fitsio:fitsio_torch | 0.000057 | 892.6 | 1.202 | 20.16 | off | NRC-054711 |
| timeseries_frame_002 [read_full @ mps] | read_full | 0.000324 | fitsio:fitsio_torch_device_specialized | 0.000274 | 911.0 | 1.181 | 18.10 | off | NRC-054711 |
| small_int8_1d [read_full] | read_full | 0.000070 | fitsio:fitsio_torch | 0.000059 | 892.6 | 1.180 | 18.02 | off | NRC-054711 |
| timeseries_frame_002 [read_full] | read_full | 0.000122 | fitsio:fitsio_torch | 0.000104 | 892.6 | 1.178 | 17.85 | off | NRC-054711 |
| tiny_int64_2d [read_full] | read_full | 0.000070 | fitsio:fitsio_torch | 0.000059 | 892.6 | 1.177 | 17.68 | off | NRC-054711 |
| small_int64_3d [read_full @ mps] | read_full | 0.000572 | fitsio:fitsio_torch_device_specialized | 0.000486 | 911.0 | 1.176 | 17.58 | off | NRC-054711 |
| tiny_float32_3d [read_full] | read_full | 0.000066 | fitsio:fitsio_torch | 0.000057 | 892.6 | 1.171 | 17.11 | off | NRC-054711 |
| timeseries_frame_000 [read_full] | read_full | 0.000116 | fitsio:fitsio_torch | 0.000099 | 892.6 | 1.169 | 16.91 | off | NRC-054711 |
| large_int16_1d [read_full @ mps] | read_full | 0.000861 | fitsio:fitsio_torch_device_specialized | 0.000748 | 910.0 | 1.152 | 15.18 | off | NRC-054711 |
| small_int16_2d [read_full @ mps] | read_full | 0.000347 | fitsio:fitsio_torch_device_specialized | 0.000303 | 911.0 | 1.142 | 14.25 | off | NRC-054711 |
| small_float32_1d [read_full] | read_full | 0.000072 | fitsio:fitsio_torch | 0.000063 | 892.6 | 1.142 | 14.23 | off | NRC-054711 |
| tiny_float32_2d [read_full] | read_full | 0.000068 | fitsio:fitsio_torch | 0.000060 | 892.6 | 1.141 | 14.08 | off | NRC-054711 |
| tiny_float64_2d [read_full] | read_full | 0.000078 | fitsio:fitsio_torch | 0.000068 | 892.6 | 1.138 | 13.82 | off | NRC-054711 |
| small_int64_1d [read_full @ mps] | read_full | 0.000330 | fitsio:fitsio_torch_device_specialized | 0.000291 | 911.0 | 1.132 | 13.21 | off | NRC-054711 |
| small_int32_2d [read_full @ mps] | read_full | 0.000323 | fitsio:fitsio_torch_device_specialized | 0.000297 | 911.0 | 1.090 | 8.96 | off | NRC-054711 |
| tiny_int16_2d [read_full @ mps] | read_full | 0.000269 | fitsio:fitsio_torch_device_specialized | 0.000247 | 911.0 | 1.088 | 8.78 | off | NRC-054711 |
| medium_float32_1d [read_full] | read_full | 0.000159 | fitsio:fitsio_torch | 0.000147 | 892.1 | 1.081 | 8.14 | off | NRC-054711 |
| small_uint32_2d [read_full @ mps] | read_full | 0.000352 | fitsio:fitsio_torch_device_specialized | 0.000330 | 911.0 | 1.066 | 6.56 | off | NRC-054711 |
| small_float64_3d [read_full] | read_full | 0.000315 | fitsio:fitsio_torch | 0.000302 | 892.6 | 1.041 | 4.11 | off | NRC-054711 |
| small_int64_2d [read_full @ mps] | read_full | 0.000301 | fitsio:fitsio_torch_device_specialized | 0.000293 | 911.0 | 1.028 | 2.82 | off | NRC-054711 |
| small_float32_1d [read_full @ mps] | read_full | 0.000229 | fitsio:fitsio_torch_device_specialized | 0.000224 | 911.0 | 1.021 | 2.12 | off | NRC-054711 |
| compressed_rice_1 [cutout_100x100 @ mps] | cutout_100x100 | 0.000961 | fitsio:fitsio_torch_device_specialized | 0.000946 | 911.0 | 1.016 | 1.58 | n/a | NRC-054711 |
| tiny_int8_1d [read_full] | read_full | 0.000080 | fitsio:fitsio_torch | 0.000079 | 892.6 | 1.009 | 0.95 | off | NRC-054711 |
| small_int32_1d [read_full @ mps] | read_full | 0.000224 | fitsio:fitsio_torch_device_specialized | 0.000224 | 911.0 | 1.002 | 0.24 | off | NRC-054711 |

## Notes

- Strict mmap fairness is enforced in comparable sets. Rows with unmatched mmap controls are marked `SKIPPED`.
- `Process peak RSS` is the interpreter process's peak resident set, sampled by `bench_timing._RssPeakSampler`. It is the same for every method in a comparison group and is **not** a per-library memory figure; ranking is time-based.
- Rankings are family-specific and never mix smart vs specialized method families.
