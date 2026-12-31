# Hand-over notes

What is going on here, and what is open. [AGENTS.md](AGENTS.md) has the rules, and [docs](docs) the results.

## Subjects

| | Where | In short |
|---|---|---|
| 1.4.2 | PyPI, and `main` of [torchfits](https://github.com/astroai/torchfits) | C++ around CFITSIO |
| 2.0.0a0 | The branch `torchfits-2.0` of the fork [sfabbro/torchfits](https://github.com/sfabbro/torchfits) | Rust, without CFITSIO. There is no release and no wheel on PyPI: build one there with `maturin build --release`. A build that is not optimised is several times slower |

`pixi run test-all` passes with both. Tests of the inside of 1.x take their module from `tests/torchfits_1x.py`, and skip
with 2.0. In a cloud container, `pixi run --frozen` works where `--locked` does not.

## The sweep

[docs/sweep.md](docs/sweep.md) has what it does and what it found. To judge a new wheel:

```bash
pixi run subject torchfits-*.whl
pixi run sweep-fetch
pixi run sweep -j 4 --deep --out new.jsonl --against old.jsonl
```

Things that took time to find out:

- To time torchfits against others, call `clear_file_cache()` before each repeat. It keeps files open, with what it has
  unpacked, and the others don't. `benchmarks/sweep/times.py` does so. `import torchfits` is quick, and the first read
  then takes about a second more, because it imports PyTorch.
- fitsio crashes (`malloc(): corrupted top size`) on 20 of these files: ASCII tables, index files of the
  calibration database, and Swift. The sweep reads with fitsio last, in the process of that file. A program that reads
  many files with fitsio in one process may die.
- fitsio does not make blank pixels of compressed integers NaN when it scales them. torchfits and astropy do.
- astropy's `.section` of a `.gz` file with many planes unpacks it from the start for each row, which takes minutes.
- fitsverify writes its errors to stderr.
- Zenodo wants a pause between requests. ESO writes the time of the download into its files.

## Open

- 2.0 is repaired in the project thread "Publish torchfits 2.0 branch". Each fault that the sweep finds goes there, with an
  address and a small case. [docs/sweep.md](docs/sweep.md) has what is left in d65ab447.
- With a new wheel: the sweep over everything, `--against` the last run. A run over all 7 GB takes 10 minutes with `-j 4
  --deep`, and one over 2,153 files with `--times` half an hour.
- Reading by address was tried for 86 files on 28 servers by hand. It is not part of the sweep.
- Nothing here ran on a GPU: the sweep compares what the CPU gets. `pixi run bench-all` covers devices.
- Sources that do not answer from a cloud container, or refuse: NRAO, NOIRLab, STEREO, the small bodies node of the PDS
  (it resets connections after many requests), Harvard's Dataverse, VizieR.
