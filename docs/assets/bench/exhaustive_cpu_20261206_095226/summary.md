# Benchmark Summary

- Run ID: `exhaustive_cpu_20261206_095226`
- Scopes: `fits, fitstable`
- Total normalized rows: `3057`
- TorchFits deficit rows (all lags): `7`
- TorchFits significant deficits: `3`
- torchfits: `1.4.0rc4` (torch `2.14.1`)
- Hostname: `torchfits-gpu-exhaustive-cpu-rc4r12-20261206-095226`
- CPUs: `192 on the host, 8 by cgroup quota`
- torch.get_num_threads(): `8`
- Peak RSS (median across timed rows): `356.6 MB` (max `707.9 MB`)

## Domain Coverage

| Domain | Rows | Skipped |
|---|---:|---:|
| fits | 1689 | 85 |
| fitstable | 1368 | 104 |

## Astronomer Scorecard

| Domain | Family | TorchFits First | Win Rate | Legacy In Ranking |
|---|---|---:|---:|---:|
| fits | smart | 157/157 | 100.0% | 0 |
| fits | specialized | 242/242 | 100.0% | 0 |
| fitstable | smart | 183/184 | 99.5% | 0 |
| fitstable | specialized | 214/216 | 99.1% | 0 |

- TorchFits devices observed in this run: `-`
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
| narrow_100000 [read_full] | 100000 | 1.545 | 54.55 |

### Small-N Visible Deficits

No small-N visible deficits detected.

## TorchFits Deficits (Not First)

### FITSTABLE - smart

| Case | Operation | TorchFits (s) | Winner | Winner (s) | Process peak RSS (MB) | Lag (x) | Behind (%) | mmap | host |
|---|---|---:|---|---:|---:|---:|---:|---|---|
| narrow_100000 [read_full] | read_full | 0.001478 | fitsio:fitsio_torch | 0.000956 | 394.9 | 1.545 | 54.55 | off | torchfits-gpu-exhaustive-cpu-rc4r12-20261206-095226 |
| ascii_10000 [predicate_filter] | predicate_filter | 0.000381 | fitsio:fitsio_torch | 0.000374 | 501.4 | 1.017 | 1.73 | off | torchfits-gpu-exhaustive-cpu-rc4r12-20261206-095226 |
| ascii_10000 [predicate_filter_selective] | predicate_filter_selective | 0.000376 | fitsio:fitsio_torch | 0.000372 | 501.4 | 1.013 | 1.29 | off | torchfits-gpu-exhaustive-cpu-rc4r12-20261206-095226 |

### FITSTABLE - specialized

| Case | Operation | TorchFits (s) | Winner | Winner (s) | Process peak RSS (MB) | Lag (x) | Behind (%) | mmap | host |
|---|---|---:|---|---:|---:|---:|---:|---|---|
| ascii_10000 [predicate_filter_selective] | predicate_filter_selective | 0.000389 | fitsio:fitsio | 0.000368 | 501.4 | 1.059 | 5.87 | off | torchfits-gpu-exhaustive-cpu-rc4r12-20261206-095226 |
| ascii_10000 [predicate_filter] | predicate_filter | 0.000386 | fitsio:fitsio | 0.000366 | 501.4 | 1.054 | 5.41 | off | torchfits-gpu-exhaustive-cpu-rc4r12-20261206-095226 |
| ascii_1000 [predicate_filter] | predicate_filter | 0.000172 | fitsio:fitsio | 0.000171 | 501.4 | 1.011 | 1.07 | off | torchfits-gpu-exhaustive-cpu-rc4r12-20261206-095226 |
| ascii_1000 [predicate_filter_selective] | predicate_filter_selective | 0.000172 | fitsio:fitsio | 0.000171 | 501.4 | 1.005 | 0.53 | off | torchfits-gpu-exhaustive-cpu-rc4r12-20261206-095226 |

## Notes

- Strict mmap fairness is enforced in comparable sets. Rows with unmatched mmap controls are marked `SKIPPED`.
- `Process peak RSS` is the interpreter process's peak resident set, sampled by `bench_timing._RssPeakSampler`. It is the same for every method in a comparison group and is **not** a per-library memory figure; ranking is time-based.
- Rankings are family-specific and never mix smart vs specialized method families.
