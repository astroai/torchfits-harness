# Benchmark Summary

- Run ID: `exhaustive_cuda_20261206_065511`
- Scopes: `fits, fitstable`
- Total normalized rows: `4315`
- TorchFits deficit rows (all lags): `8`
- TorchFits significant deficits: `2`
- torchfits: `1.4.0rc4` (torch `2.14.1+cu130`)
- Hostname: `torchfits-gpu-gpu-pack-rc4r12-20261206-065511`
- CPUs: `96 on the host, 8 by cgroup quota`
- torch.get_num_threads(): `8`
- Peak RSS (median across timed rows): `907.1 MB` (max `1183.0 MB`)

## Domain Coverage

| Domain | Rows | Skipped |
|---|---:|---:|
| fits | 2943 | 85 |
| fitstable | 1372 | 104 |

## Astronomer Scorecard

| Domain | Family | TorchFits First | Win Rate | Legacy In Ranking |
|---|---|---:|---:|---:|
| fits | smart | 334/334 | 100.0% | 0 |
| fits | specialized | 419/419 | 100.0% | 0 |
| fitstable | smart | 183/184 | 99.5% | 0 |
| fitstable | specialized | 215/216 | 99.5% | 0 |

- TorchFits devices observed in this run: `cpu, cuda`
- Smart-family tables are the primary adoption view for astronomers (performance + portability).

## Adoption Checks

- `large-N` threshold: `n_points >= 100000`
- `small-N perceived` threshold: `torchfits_time_s < 0.000500s`
- `small-N max lag` threshold: `lag_ratio < 10.0x`

### Large-N Leadership

| Domain | Family | TorchFits First (large-N) | Win Rate |
|---|---|---:|---:|
| fitstable | smart | 69/70 | 98.6% |
| fitstable | specialized | 84/84 | 100.0% |

Large-N deficits detected:

| Case | n_points | Lag (x) | Behind (%) |
|---|---:|---:|---:|
| narrow_100000 [read_full] | 100000 | 1.857 | 85.69 |

### Small-N Visible Deficits

No small-N visible deficits detected.

## TorchFits Deficits (Not First)

### FITS - smart

| Case | Operation | TorchFits (s) | Winner | Winner (s) | Process peak RSS (MB) | Lag (x) | Behind (%) | mmap | host |
|---|---|---:|---|---:|---:|---:|---:|---|---|
| medium_int16_2d [read_full @ cuda] | read_full | 0.000715 | fitsio:fitsio_torch_device | 0.000707 | 910.8 | 1.011 | 1.13 | off | torchfits-gpu-gpu-pack-rc4r12-20261206-065511 |

### FITS - specialized

| Case | Operation | TorchFits (s) | Winner | Winner (s) | Process peak RSS (MB) | Lag (x) | Behind (%) | mmap | host |
|---|---|---:|---|---:|---:|---:|---:|---|---|
| small_int16_2d [read_full @ cuda] | read_full | 0.000133 | fitsio:fitsio_torch_device_specialized | 0.000132 | 916.5 | 1.004 | 0.45 | off | torchfits-gpu-gpu-pack-rc4r12-20261206-065511 |

### FITSTABLE - smart

| Case | Operation | TorchFits (s) | Winner | Winner (s) | Process peak RSS (MB) | Lag (x) | Behind (%) | mmap | host |
|---|---|---:|---|---:|---:|---:|---:|---|---|
| narrow_100000 [read_full] | read_full | 0.001535 | fitsio:fitsio_torch | 0.000826 | 870.0 | 1.857 | 85.69 | off | torchfits-gpu-gpu-pack-rc4r12-20261206-065511 |
| ascii_10000 [predicate_filter] | predicate_filter | 0.000516 | fitsio:fitsio_torch | 0.000516 | 979.0 | 1.001 | 0.06 | off | torchfits-gpu-gpu-pack-rc4r12-20261206-065511 |

### FITSTABLE - specialized

| Case | Operation | TorchFits (s) | Winner | Winner (s) | Process peak RSS (MB) | Lag (x) | Behind (%) | mmap | host |
|---|---|---:|---|---:|---:|---:|---:|---|---|
| varlen_1000 [predicate_filter] | predicate_filter | 0.000314 | fitsio:fitsio | 0.000274 | 934.4 | 1.146 | 14.57 | off | torchfits-gpu-gpu-pack-rc4r12-20261206-065511 |
| narrow_100000 [read_full] | read_full | 0.000965 | fitsio:fitsio | 0.000921 | 870.0 | 1.048 | 4.78 | off | torchfits-gpu-gpu-pack-rc4r12-20261206-065511 |
| ascii_10000 [predicate_filter] | predicate_filter | 0.000522 | fitsio:fitsio | 0.000505 | 979.0 | 1.032 | 3.22 | off | torchfits-gpu-gpu-pack-rc4r12-20261206-065511 |
| ascii_10000 [predicate_filter_selective] | predicate_filter_selective | 0.000517 | fitsio:fitsio | 0.000508 | 979.0 | 1.018 | 1.79 | off | torchfits-gpu-gpu-pack-rc4r12-20261206-065511 |

## Notes

- Strict mmap fairness is enforced in comparable sets. Rows with unmatched mmap controls are marked `SKIPPED`.
- `Process peak RSS` is the interpreter process's peak resident set, sampled by `bench_timing._RssPeakSampler`. It is the same for every method in a comparison group and is **not** a per-library memory figure; ranking is time-based.
- Rankings are family-specific and never mix smart vs specialized method families.
