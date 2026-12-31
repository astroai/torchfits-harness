# The sweep: real files that no test knows

The [corpus](parity.md#bit-exact-read-parity-on-the-corpus) has 40 sources, and tests that know them. The sweep takes any
FITS files, and lists everything that is odd. Its list of real files has 2,342 public ones of 187 instruments, surveys and
authors, from 40 servers: the examples and tests of the FITS office at NASA Goddard, 34 missions and the calibration
database of HEASARC, MAST (HST, JWST, TESS, Kepler, GALEX, IUE), the calibration files of JWST, IRSA, Planck, SDSS, DESI,
the Legacy Survey, ESO, the Canadian archive, Japanese missions (Hayabusa, Akatsuki, AKARI, Hisaki), solar observatories
from SOHO to Solar Orbiter and PUNCH, radio spectrometers of e-Callisto, LIGO, and 400 files that authors put on Zenodo.

```bash
pixi run sweep-fetch --most 1                 # 1,462 files of up to 1 MB, 0.3 GB in all
pixi run sweep-fetch                          # 2,153 files of up to 8 MB, 2.5 GB
pixi run sweep -j 4 --deep --out new.jsonl    # everything that was fetched
pixi run sweep ~/data --times                 # files of your own
pixi run sweep -j 4 --deep --out new.jsonl --against old.jsonl   # beside another torchfits
pixi run sweep-fetch --add https://example.org/a.fits mission/a.fits
```

The repository has addresses, sizes and hashes (`benchmarks/sweep/files.tsv`), and no data. The files go to
`benchmarks_data/sweep`, or to `TORCHFITS_SWEEP_DIR`. A run that was stopped goes on with `--resume`.

## What it looks at

| Look | What must be the same |
|---|---|
| Each pixel and cell | The bytes of the file, taken apart with NumPy by the FITS standard: scales, offsets, blanks, nulls, bits, texts, heaps, and numbers in ASCII tables. CFITSIO unpacks compressed images |
| Each header | astropy's keywords and values. Where the two differ, CFITSIO decides |
| Parts (`--deep`) | Boxes, cutouts, ranges and lists of rows, batches, HDUs by name and conditions, beside the whole |
| Checksums (`--deep`) | `DATASUM` and `CHECKSUM`, by the ones' complement sums of the bytes |
| Changes in place (`--deep`) | A copy of the file after `update_header`, `append_rows`, `update_rows`, `delete_rows` and `drop_columns`: all bytes that should not have changed, and no new error of fitsverify |
| Copies and new files (`--deep`) | `HDUList.write` of an opened file, `table.write`, and images written plain, with RICE, GZIP and HCOMPRESS |
| Commands (`--deep`) | `info`, `header`, `table`, `probe`, `diff` and `copy` end well. `stats` beside NumPy, `convert` to five formats, `compress` and `decompress` give what was there |
| `verify --strict` (`--deep`) | Whether fitsverify finds an error as well |
| `--times` | The time for the whole file, all headers, 64 x 64 pixels of each image, one column and 100 rows of each table, a condition, and for writing the largest image and table to a new file, beside astropy and fitsio. Every library opens the file anew each time |

Each file has a process of its own, so a crash and an endless read are findings too. `tests/test_sweep.py` plants faults
in torchfits (a wrong pixel, cell and row, an error, a crash, an endless read), and requires that the sweep finds them, and
nothing in a good file.

A finding is not always a fault. "odd file" is what the file does against the standard, "file refused, as by CFITSIO" is a
broken file, and "header, as CFITSIO" is where astropy is the one that reads something else.

## What it found

No version gave a wrong pixel or cell, crashed, or read for ever, on 31 December 2026. Numbers of files, without those that
are broken on purpose:

| | 1.4.2 | 2.0.0a0, 0b85f018 | 2.0.0a0, d65ab447 |
|---|---:|---:|---:|
| Files of the list that it was run on | 1,428 | 2,100 | 2,342 |
| A wrong pixel or cell, a crash, an endless read | 0 | 0 | 0 |
| `read` or `read_torch` refuses a column (`1PX`, width 0) | 12 | 0 | 0 |
| `open` misses the last HDU, as CFITSIO does | 6 | 0 | 0 |
| `HDUList.write` refuses an opened file | 53 | 56 | 0 |
| `HDUList.write` of an opened file changes its data: other types, unpacked images, ASCII tables made binary | 122 | 136 | 0 |
| It changes cards, or only their order | 1,332 | 1,184 | 0 |
| `verify --strict` and fitsverify do not agree | 161 | 153 | 34 |
| `append_rows` or `update_rows` refuses what was read | 11 | 8 | 6 |

What is left in d65ab447 is small: dates such as `2018-07-25T19:01:42.709Z` are errors for `verify --strict` and not for
fitsverify (24 files), checks of data that `verify` leaves out by its documentation (10), `compress` for a file with a control
character in a header, or with tables after an empty image (15 files that fpack takes), an empty column of Kepler that
loses a dimension with `shape_cells=True` (2), a null text that `append_rows` refuses (3), and `table.write` for columns of
width 0 (6).

fitsio 1.4.2 itself crashes on 20 of the files, and astropy 8.0.3 cannot open one of Hitomi.

## Times

2.0.0a0 at d65ab447, beside the faster of astropy 8.0.3 and fitsio 1.4.2 for each file, with one thread and three files at a time
in a container with 4 cores. Files are in the cache of the system. So far 1,242 of the 2,153 files of up to 8 MB were
timed; 1.4.2 comes next.

| Task | Files | Median ratio | Slower in | At most |
|---|---:|---:|---:|---:|
| The whole file | 1,201 | 0.16 | 5 | 2.0 |
| All headers | 1,231 | 0.08 | 0 | 0.8 |
| 64 x 64 pixels of each image | 534 | 0.15 | 0 | 0.6 |
| One column of each table | 802 | 0.11 | 0 | 0.9 |
| 100 rows of each table | 779 | 0.14 | 0 | 1.0 |
| A condition | 174 | 0.20 | 0 | 0.8 |
| Write the largest image | 340 | 0.44 | 31 | 3.0 |
| Write it compressed | 302 | 0.09 | 0 | 0.4 |
| Write the largest table | 183 | 0.16 | 8 | 2.8 |
