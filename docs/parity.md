# Parity with astropy and fitsio

What torchfits supports, format by format, is torchfits' page:
[FITS format coverage](https://github.com/astroai/torchfits/blob/main/docs/compatibility.md#fits-format-coverage).
This page records the measured evidence behind it: bit-exact reads on a real
corpus, fitsverify on every file torchfits writes, and the upstream behaviour
replays. Usage, per task and per library, is torchfits'
[cookbook](https://github.com/astroai/torchfits/blob/main/docs/cookbook.md)
and its migration guides
([from astropy](https://github.com/astroai/torchfits/blob/main/docs/migrate-astropy.md),
[from fitsio](https://github.com/astroai/torchfits/blob/main/docs/migrate-fitsio.md)).

## Bit-exact read parity on the corpus

`pixi run corpus-fetch` fetches the CI tier of real archive files and
generates the synthetic stand-ins; `pixi run corpus-test` then runs
`tests/test_corpus_bitexact.py`, which requires every image and every
binary-table column torchfits reads to be bit-identical to CFITSIO direct
(`ffgpv`/`ffgsv`, `ffgcv` in the TSCAL/TZERO-equivalent type), to fitsio, and
to astropy (exact for unscaled data and TZERO-offset integers; for a
`BSCALE`/`BZERO` image the oracle is astropy's raw integers scaled in double,
which is what CFITSIO does). Integer `TNULL` cells must be torchfits nulls
exactly where the raw value is the sentinel; variable-length cells are
compared row by row; fpack-compressed tables are compared with their
`funpack` output, since astropy and fitsio read the compressed bintable as is.

| Layout | Real file (archive) | Synthetic stand-in |
|---|---|---|
| HST imsets (SCI/ERR/DQ) | NICMOS mosaic, WFPC2, FOS (NASA FITS samples) | ACS/WFC `_flt` with two imsets |
| JWST level-2 `_cal` | — (MAST products are 100 MB+) | SCI/ERR/DQ (uint32)/AREA/VAR_* + ASDF table |
| SDSS spectra and catalogs | `spec-0266-51630-0001`, `plates-dr18`; MaNGA cubes, `specObj` (full) | `spec-` layout (COADD/SPALL/SPZLINE) |
| Gaia catalog | — (Gaia bulk files are CSV) | 50k-row `gaia_source` (int64 ids, NaN nulls, TNULL, L) |
| X-ray event lists | Chandra HRC `evt2` (312 MB, full tier); Chandra type II PHA (CI) | Chandra ACIS `evt2` (32X status, TLMIN/TLMAX), XMM EPIC-pn (unsigned via TZERO) |
| Fermi | GBM daily CTIME and position history (full tier) | LAT FT1 photons (3I vector, 32X bit fields) |
| Radio UVFITS (random groups) | — | random groups + AIPS AN/FQ tables |
| OGIP response matrix (VLA) | — | `PI()`/`PE()` variable-length columns |
| fpack-compressed tables | — | `fpack -table` of a catalog and an event list |
| fpack MEF | CFHT MegaCam `.fits.fz` (local, full tier) | 4 RICE uint16 CCDs |
| Mixed MEF | EUVE NGC 4151; IUE spectrum (vector cells) | — |

Synthetic entries are marked `"synthetic": true` with `layout_of` in
`benchmarks/corpus/manifest.json`; they follow the product's HDU structure,
column formats and keywords with random values, so they widen format
coverage but are not archive data. IRAF `.imh` is not FITS and DES, Euclid and
Rubin previews need archive accounts or multi-GB downloads; they are listed
as gaps, not covered.

[The sweep](sweep.md) looks at 2,342 other real files, and lists what is odd.

## Files torchfits writes pass fitsverify

`tests/test_written_files_pass_fitsverify.py` (in `pixi run test`) writes one
fixture per torchfits writer -- images of every dtype and rank 1-4, every
tile-compression codec and quantized floats, MEFs with `insert_hdu`,
`write_subset` and `write_checksums`, the streaming image and table writers,
binary, ASCII, variable-length, TDIM and tile-compressed tables, the row and
column mutations, and the CLI's `compress`, `decompress`, `cutout`, `copy`
and `setkey` -- and requires each to pass `fitsverify` with zero errors and
to read back the written values in astropy, fitsio and CFITSIO direct.
`pixi run verify-writes` goes further: it runs the harness's writing tests
with every public torchfits writer wrapped, fitsverifies each file the moment
it is written, and fails on any error (torchfits 1.4.0rc3, macOS arm64,
2026-12-02: 304 files, 0 errors).

`tests/test_verify_vs_fitsverify.py` checks `torchfits verify --strict`
against fitsverify on the byte-level fixtures of torchfits' own strict tests
(copied in `tests/verify_fixtures.py`): every file fitsverify reports an error
in fails `--strict` (exit 4, or 3 when CFITSIO cannot open it), every
warnings-only file passes, and valid files pass both. One warning is
torchfits-only: two extensions whose EXTNAME differs only in case
(fitsverify does not flag it; both pass the file).

## Upstream behaviour replays

`pixi run replay-test` replays the documented behaviour of fitsio, astropy,
CFITSIO, CCfits, EleFits, qfits and sfitsio against torchfits
(`tests/test_replay_*.py`). Every replay suite is inventoried, with its
upstream source, in `benchmarks/replays/upstream_sources.json`;
`tests/test_upstream_parity_inventory.py` checks that each one is registered
and that every path the inventory names exists.
