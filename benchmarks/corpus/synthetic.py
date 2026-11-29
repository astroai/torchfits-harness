"""Synthetic stand-ins for mission file layouts (plan §H4).

Real archive files are in the manifest where they can be fetched (SDSS, HST,
IUE, EUVE, Chandra, Fermi). These generators add, offline and in seconds, the
layouts the plan asks for that the CI tier does not carry as real files:
JWST and HST imsets, SDSS-like spectra, a Gaia-like catalog, Chandra/XMM/Fermi
event lists, a UVFITS random-groups file, an OGIP response matrix
(variable-length columns), and fpack-compressed tables and MEFs. Each one
follows the HDU structure, column formats and keyword conventions of the
product it stands in for (data values are random), and every manifest entry
is marked ``"synthetic": true`` with the product in ``layout_of`` -- they
widen the format coverage, they are not archive data.

Files are written with astropy and numpy (and ``fpack`` for the compressed
ones) from a fixed seed, so a regenerated file holds the same values; the
bytes can still change with the astropy version (header comments), which is
why the manifest records no hash for them.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable

import numpy as np

SEED = 1_400_004


def _rng(salt: int) -> np.random.Generator:
    return np.random.default_rng(SEED + salt)


def _primary(**cards: object):
    from astropy.io import fits

    hdu = fits.PrimaryHDU()
    for k, v in cards.items():
        hdu.header[k] = v
    return hdu


def jwst_cal(path: Path) -> None:
    """JWST level-2 ``_cal.fits``: SCI/ERR/DQ/AREA/VAR_* images + ASDF table."""
    from astropy.io import fits

    rng = _rng(1)
    shape = (512, 512)
    sci = rng.normal(0.5, 0.1, shape).astype(">f4")
    sci[rng.random(shape) < 0.001] = np.nan
    hdus = [
        _primary(
            TELESCOP="JWST",
            INSTRUME="NIRCAM",
            DETECTOR="NRCA1",
            FILTER="F200W",
            EXP_TYPE="NRC_IMAGE",
            DATAMODL="ImageModel",
        )
    ]

    def img(name: str, data: np.ndarray, **cards: object):
        h = fits.ImageHDU(data, name=name)
        for k, v in cards.items():
            h.header[k] = v
        return h

    hdus.append(img("SCI", sci, BUNIT="MJy/sr", CTYPE1="RA---TAN", CTYPE2="DEC--TAN"))
    hdus.append(img("ERR", np.abs(rng.normal(0.02, 0.005, shape)).astype(">f4")))
    # DQ is uint32: BITPIX=32 with BZERO=2**31, as the JWST pipeline writes.
    dq = rng.choice(
        np.array([0, 1, 4, 2**31 + 1], dtype=np.uint32),
        shape,
        p=[0.97, 0.01, 0.01, 0.01],
    )
    hdus.append(img("DQ", dq))
    hdus.append(img("AREA", np.ones(shape, dtype=">f4")))
    for name in ("VAR_POISSON", "VAR_RNOISE", "VAR_FLAT"):
        hdus.append(img(name, np.abs(rng.normal(1e-4, 1e-5, shape)).astype(">f4")))
    blob = np.frombuffer(
        b"#ASDF 1.0.0\n" + bytes(rng.integers(0, 256, 3000, dtype=np.uint8)),
        dtype=np.uint8,
    )
    asdf = fits.BinTableHDU.from_columns(
        [
            fits.Column(
                name="ASDF_METADATA", format=f"{blob.size}B", array=blob[None, :]
            )
        ],
        name="ASDF",
    )
    hdus.append(asdf)
    fits.HDUList(hdus).writeto(path, overwrite=True)


def hst_flt(path: Path) -> None:
    """HST ACS/WFC ``_flt.fits``: two imsets (SCI, ERR, DQ) with EXTVER 1 and 2."""
    from astropy.io import fits

    rng = _rng(2)
    hdus = [_primary(TELESCOP="HST", INSTRUME="ACS", DETECTOR="WFC", NEXTEND=6)]
    for ver in (1, 2):
        shape = (256, 512)
        sci = rng.normal(100.0, 15.0, shape).astype(">f4")
        err = np.sqrt(np.abs(sci)).astype(">f4")
        dq = rng.choice(
            np.array([0, 4, 16, 256], dtype=">i2"), shape, p=[0.95, 0.02, 0.02, 0.01]
        )
        for name, data in (("SCI", sci), ("ERR", err), ("DQ", dq)):
            h = fits.ImageHDU(data, name=name, ver=ver)
            h.header["CCDCHIP"] = 3 - ver
            hdus.append(h)
    fits.HDUList(hdus).writeto(path, overwrite=True)


def sdss_spec(path: Path) -> None:
    """SDSS ``spec-PLATE-MJD-FIBER.fits``: COADD, SPECOBJ, SPZLINE tables."""
    from astropy.io import fits

    rng = _rng(3)
    n = 3800
    loglam = np.linspace(3.5792, 3.9634, n).astype(">f4")
    flux = rng.normal(5.0, 1.0, n).astype(">f4")
    coadd = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="flux", format="E", array=flux),
            fits.Column(name="loglam", format="E", array=loglam),
            fits.Column(name="ivar", format="E", array=np.abs(rng.normal(1, 0.2, n))),
            fits.Column(name="and_mask", format="J", array=rng.integers(0, 2**20, n)),
            fits.Column(name="or_mask", format="J", array=rng.integers(0, 2**24, n)),
            fits.Column(name="wdisp", format="E", array=rng.normal(1.1, 0.05, n)),
            fits.Column(name="sky", format="E", array=rng.normal(3, 0.5, n)),
            fits.Column(name="model", format="E", array=flux * 0.98),
        ],
        name="COADD",
    )
    specobj = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="SURVEY", format="6A", array=np.array(["sdss"])),
            fits.Column(name="PLATE", format="J", array=np.array([266])),
            fits.Column(name="MJD", format="J", array=np.array([51630])),
            fits.Column(name="FIBERID", format="J", array=np.array([1])),
            fits.Column(name="CLASS", format="6A", array=np.array(["GALAXY"])),
            fits.Column(name="Z", format="E", array=np.array([0.0213], dtype="f4")),
            fits.Column(
                name="SPECTROFLUX", format="5E", array=rng.normal(10, 2, (1, 5))
            ),
            fits.Column(
                name="SPECOBJID", format="K", array=np.array([299489677444933632])
            ),
            fits.Column(name="ZWARNING", format="J", array=np.array([0])),
        ],
        name="SPALL",
    )
    nl = 32
    spzline = fits.BinTableHDU.from_columns(
        [
            fits.Column(
                name="LINENAME",
                format="13A",
                array=np.array([f"line_{i:02d}" for i in range(nl)]),
            ),
            fits.Column(name="LINEWAVE", format="D", array=rng.uniform(3700, 9000, nl)),
            fits.Column(name="LINEAREA", format="E", array=rng.normal(0, 5, nl)),
            fits.Column(name="LINENPIXLEFT", format="J", array=rng.integers(0, 30, nl)),
        ],
        name="SPZLINE",
    )
    fits.HDUList(
        [_primary(TELESCOP="SDSS 2.5-M", PLATEID=266), coadd, specobj, spzline]
    ).writeto(path, overwrite=True)


def gaia_catalog(path: Path) -> None:
    """Gaia DR3 ``gaia_source``-like catalog: 64-bit ids, NaN nulls, flags."""
    from astropy.io import fits

    rng = _rng(4)
    n = 50_000
    source_id = np.sort(
        rng.integers(4_295_806_720, 6_917_528_997_577_384_320, n, dtype=np.int64)
    )
    parallax = rng.normal(1.0, 0.5, n)
    parallax[rng.random(n) < 0.2] = np.nan
    rv = rng.normal(0, 30, n).astype("f4")
    rv[rng.random(n) < 0.9] = np.nan
    nobs = rng.integers(10, 1000, n).astype("i4")
    nobs[rng.random(n) < 0.01] = -999  # TNULL below
    cols = [
        fits.Column(
            name="solution_id",
            format="K",
            array=np.full(n, 375316653866487564, dtype=np.int64),
        ),
        fits.Column(
            name="designation",
            format="28A",
            array=np.char.add("Gaia DR3 ", source_id.astype(str)),
        ),
        fits.Column(name="source_id", format="K", array=source_id),
        fits.Column(name="ref_epoch", format="D", unit="yr", array=np.full(n, 2016.0)),
        fits.Column(name="ra", format="D", unit="deg", array=rng.uniform(0, 360, n)),
        fits.Column(
            name="ra_error", format="E", unit="mas", array=rng.uniform(0.01, 1, n)
        ),
        fits.Column(name="dec", format="D", unit="deg", array=rng.uniform(-90, 90, n)),
        fits.Column(name="parallax", format="D", unit="mas", array=parallax),
        fits.Column(
            name="pmra", format="D", unit="mas.yr**-1", array=rng.normal(0, 5, n)
        ),
        fits.Column(
            name="pmdec", format="D", unit="mas.yr**-1", array=rng.normal(0, 5, n)
        ),
        fits.Column(
            name="ruwe", format="E", array=rng.lognormal(0, 0.2, n).astype("f4")
        ),
        fits.Column(name="phot_g_n_obs", format="J", null=-999, array=nobs),
        fits.Column(
            name="phot_g_mean_mag",
            format="E",
            unit="mag",
            array=rng.uniform(3, 21, n).astype("f4"),
        ),
        fits.Column(
            name="phot_variable_flag",
            format="13A",
            array=np.array(["NOT_AVAILABLE", "VARIABLE", "CONSTANT"])[
                rng.integers(0, 3, n)
            ],
        ),
        fits.Column(name="has_xp_continuous", format="L", array=rng.random(n) < 0.3),
        fits.Column(name="radial_velocity", format="E", unit="km.s**-1", array=rv),
        fits.Column(name="l", format="D", array=rng.uniform(0, 360, n)),
        fits.Column(name="b", format="D", array=rng.uniform(-90, 90, n)),
    ]
    fits.HDUList(
        [_primary(), fits.BinTableHDU.from_columns(cols, name="GAIA_SOURCE")]
    ).writeto(path, overwrite=True)


def _gti(rng: np.random.Generator, name: str = "GTI", n: int = 8):
    from astropy.io import fits

    start = np.sort(rng.uniform(6.0e7, 6.1e7, n))
    return fits.BinTableHDU.from_columns(
        [
            fits.Column(name="START", format="D", unit="s", array=start),
            fits.Column(
                name="STOP",
                format="D",
                unit="s",
                array=start + rng.uniform(100, 900, n),
            ),
        ],
        name=name,
    )


def chandra_evt2(path: Path) -> None:
    """Chandra ACIS ``evt2``: EVENTS with sky/det/chip coords, status bits, GTIs."""
    from astropy.io import fits

    rng = _rng(5)
    n = 100_000
    time = np.sort(rng.uniform(6.0e7, 6.1e7, n))
    status = np.zeros((n, 4), dtype=np.uint8)
    status[rng.random(n) < 0.05, 3] = 0x10
    cols = [
        fits.Column(name="time", format="D", unit="s", array=time),
        fits.Column(name="ccd_id", format="I", array=rng.integers(0, 10, n)),
        fits.Column(name="node_id", format="I", array=rng.integers(0, 4, n)),
        fits.Column(name="expno", format="J", array=(time - time[0]).astype("i4") // 3),
        fits.Column(name="chipx", format="I", array=rng.integers(1, 1025, n)),
        fits.Column(name="chipy", format="I", array=rng.integers(1, 1025, n)),
        fits.Column(name="tdetx", format="I", array=rng.integers(1, 8193, n)),
        fits.Column(name="tdety", format="I", array=rng.integers(1, 8193, n)),
        fits.Column(name="detx", format="E", array=rng.uniform(0.5, 8192.5, n)),
        fits.Column(name="dety", format="E", array=rng.uniform(0.5, 8192.5, n)),
        fits.Column(
            name="x", format="E", unit="pixel", array=rng.normal(4096.5, 300, n)
        ),
        fits.Column(
            name="y", format="E", unit="pixel", array=rng.normal(4096.5, 300, n)
        ),
        fits.Column(name="pha", format="J", array=rng.integers(0, 4096, n)),
        fits.Column(
            name="energy", format="E", unit="eV", array=rng.uniform(200, 10000, n)
        ),
        fits.Column(name="pi", format="J", array=rng.integers(1, 1025, n)),
        fits.Column(name="fltgrade", format="I", array=rng.integers(0, 256, n)),
        fits.Column(name="grade", format="I", array=rng.integers(0, 8, n)),
        fits.Column(name="status", format="32X", array=status),
    ]
    events = fits.BinTableHDU.from_columns(cols, name="EVENTS")
    h = events.header
    for i, (lo, hi) in {11: (0.5, 8192.5), 12: (0.5, 8192.5)}.items():
        h[f"TLMIN{i}"], h[f"TLMAX{i}"] = lo, hi
        h[f"TCTYP{i}"] = "RA---TAN" if i == 11 else "DEC--TAN"
        h[f"TCRPX{i}"], h[f"TCRVL{i}"] = 4096.5, 83.6 if i == 11 else 22.0
        h[f"TCDLT{i}"] = -1.366e-4 if i == 11 else 1.366e-4
    h["HDUCLASS"], h["HDUCLAS1"] = "OGIP", "EVENTS"
    gtis = [_gti(rng, "GTI", 6) for _ in range(4)]
    for k, g in enumerate(gtis):
        g.header["CCD_ID"] = k
    fits.HDUList(
        [_primary(TELESCOP="CHANDRA", INSTRUME="ACIS"), events, *gtis]
    ).writeto(path, overwrite=True)


def xmm_evt(path: Path) -> None:
    """XMM-Newton EPIC-pn event list: B/I/J columns, unsigned via TZERO, GTIs."""
    from astropy.io import fits

    rng = _rng(6)
    n = 80_000
    flag = rng.choice(
        np.array([0, 1, 2**31 + 4], dtype=np.uint32), n, p=[0.9, 0.05, 0.05]
    )
    cols = [
        fits.Column(
            name="TIME", format="D", array=np.sort(rng.uniform(4.0e8, 4.1e8, n))
        ),
        fits.Column(name="RAWX", format="I", array=rng.integers(1, 65, n)),
        fits.Column(name="RAWY", format="I", array=rng.integers(1, 201, n)),
        fits.Column(name="DETX", format="I", array=rng.integers(-20000, 20000, n)),
        fits.Column(name="DETY", format="I", array=rng.integers(-20000, 20000, n)),
        fits.Column(name="X", format="J", array=rng.integers(1, 50000, n)),
        fits.Column(name="Y", format="J", array=rng.integers(1, 50000, n)),
        fits.Column(name="PHA", format="I", array=rng.integers(0, 4096, n)),
        fits.Column(name="PI", format="I", array=rng.integers(0, 20000, n)),
        # uint32 FLAG: J with TZERO = 2**31 (astropy writes the offset).
        fits.Column(name="FLAG", format="J", bzero=2**31, array=flag),
        fits.Column(
            name="PATTERN", format="B", array=rng.integers(0, 13, n).astype("u1")
        ),
        fits.Column(
            name="CCDNR", format="B", array=rng.integers(1, 13, n).astype("u1")
        ),
        # uint16 via TZERO = 32768.
        fits.Column(
            name="TIME_RAW",
            format="I",
            bzero=32768,
            array=rng.integers(0, 65536, n).astype("u2"),
        ),
    ]
    hdus = [
        _primary(TELESCOP="XMM", INSTRUME="EPN"),
        fits.BinTableHDU.from_columns(cols, name="EVENTS"),
    ]
    hdus += [_gti(rng, f"STDGTI{k:02d}", 5) for k in range(1, 13)]
    fits.HDUList(hdus).writeto(path, overwrite=True)


def fermi_ft1(path: Path) -> None:
    """Fermi-LAT FT1 photon file: EVENTS with vector and bit-field columns."""
    from astropy.io import fits

    rng = _rng(7)
    n = 50_000
    ev_class = np.zeros((n, 4), dtype=np.uint8)
    ev_class[:, 3] = rng.integers(0, 256, n)
    cols = [
        fits.Column(
            name="ENERGY",
            format="E",
            unit="MeV",
            array=rng.pareto(1.5, n).astype("f4") * 100 + 100,
        ),
        fits.Column(name="RA", format="E", unit="deg", array=rng.uniform(0, 360, n)),
        fits.Column(name="DEC", format="E", unit="deg", array=rng.uniform(-90, 90, n)),
        fits.Column(name="L", format="E", unit="deg", array=rng.uniform(0, 360, n)),
        fits.Column(name="B", format="E", unit="deg", array=rng.uniform(-90, 90, n)),
        fits.Column(name="THETA", format="E", array=rng.uniform(0, 80, n)),
        fits.Column(name="PHI", format="E", array=rng.uniform(0, 360, n)),
        fits.Column(name="ZENITH_ANGLE", format="E", array=rng.uniform(0, 110, n)),
        fits.Column(
            name="EARTH_AZIMUTH_ANGLE", format="E", array=rng.uniform(0, 360, n)
        ),
        fits.Column(
            name="TIME",
            format="D",
            unit="s",
            array=np.sort(rng.uniform(2.39e8, 2.40e8, n)),
        ),
        fits.Column(name="EVENT_ID", format="J", array=np.arange(n, dtype="i4")),
        fits.Column(name="RUN_ID", format="J", array=np.full(n, 239557417, dtype="i4")),
        fits.Column(name="RECON_VERSION", format="I", array=np.full(n, 20)),
        fits.Column(
            name="CALIB_VERSION", format="3I", array=rng.integers(0, 4, (n, 3))
        ),
        fits.Column(name="EVENT_CLASS", format="32X", array=ev_class),
        fits.Column(name="EVENT_TYPE", format="32X", array=ev_class[:, ::-1].copy()),
        fits.Column(name="CONVERSION_TYPE", format="I", array=rng.integers(0, 2, n)),
        fits.Column(name="LIVETIME", format="D", array=rng.uniform(0, 1e4, n)),
        *[
            fits.Column(name=f"DIFRSP{i}", format="E", array=np.zeros(n, dtype="f4"))
            for i in range(5)
        ],
    ]
    fits.HDUList(
        [
            _primary(TELESCOP="GLAST", INSTRUME="LAT"),
            fits.BinTableHDU.from_columns(cols, name="EVENTS"),
            _gti(rng, "GTI", 20),
        ]
    ).writeto(path, overwrite=True)


def uvfits(path: Path) -> None:
    """Radio interferometry UVFITS: random groups + AIPS AN/FQ tables."""
    from astropy.io import fits

    rng = _rng(8)
    ngroups, nstokes = 2000, 4
    # (group, COMPLEX=1, STOKES, FREQ=1, RA=1, DEC=1) after the parameters;
    # data axis order (numpy) is reversed FITS order: DEC, RA, IF, FREQ, STOKES, COMPLEX.
    data = rng.normal(0, 1, (ngroups, 1, 1, 1, 1, nstokes, 3)).astype(">f4")
    data[..., 2] = np.abs(data[..., 2])  # weights
    uu = rng.normal(0, 1e-6, ngroups)
    vv = rng.normal(0, 1e-6, ngroups)
    ww = rng.normal(0, 1e-7, ngroups)
    ant1 = rng.integers(1, 28, ngroups)
    ant2 = np.minimum(ant1 + rng.integers(1, 5, ngroups), 28)
    baseline = (256 * ant1 + ant2).astype(float)
    date1 = np.full(ngroups, 2451545.0)
    date2 = np.sort(rng.uniform(0, 0.5, ngroups))
    gdata = fits.GroupData(
        data,
        parnames=["UU", "VV", "WW", "BASELINE", "DATE", "DATE"],
        pardata=[uu, vv, ww, baseline, date1, date2],
        bitpix=-32,
    )
    primary = fits.GroupsHDU(gdata)
    h = primary.header
    for i, (ctype, crval) in enumerate(
        [
            ("COMPLEX", 1.0),
            ("STOKES", -1.0),
            ("FREQ", 1.4e9),
            ("IF", 1.0),
            ("RA", 83.6),
            ("DEC", 22.0),
        ],
        start=2,
    ):
        h[f"CTYPE{i}"], h[f"CRVAL{i}"], h[f"CDELT{i}"], h[f"CRPIX{i}"] = (
            ctype,
            crval,
            1.0,
            1.0,
        )
    h["OBJECT"], h["TELESCOP"] = "SYNTH", "VLA"
    nant = 28
    an = fits.BinTableHDU.from_columns(
        [
            fits.Column(
                name="ANNAME",
                format="8A",
                array=np.array([f"VA{i:02d}" for i in range(1, nant + 1)]),
            ),
            fits.Column(
                name="STABXYZ",
                format="3D",
                unit="METERS",
                array=rng.normal(0, 1000, (nant, 3)),
            ),
            fits.Column(name="NOSTA", format="1J", array=np.arange(1, nant + 1)),
            fits.Column(name="MNTSTA", format="1J", array=np.zeros(nant, dtype="i4")),
            fits.Column(name="STAXOF", format="1E", array=np.zeros(nant, dtype="f4")),
            fits.Column(name="POLTYA", format="1A", array=np.array(["R"] * nant)),
            fits.Column(name="POLAA", format="1E", array=np.zeros(nant, dtype="f4")),
            fits.Column(
                name="POLCALA", format="2E", array=np.zeros((nant, 2), dtype="f4")
            ),
        ],
        name="AIPS AN",
    )
    fq = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="FRQSEL", format="1J", array=np.array([1])),
            fits.Column(name="IF FREQ", format="1D", unit="HZ", array=np.array([0.0])),
            fits.Column(
                name="CH WIDTH",
                format="1E",
                unit="HZ",
                array=np.array([1e6], dtype="f4"),
            ),
            fits.Column(name="SIDEBAND", format="1J", array=np.array([1])),
        ],
        name="AIPS FQ",
    )
    fits.HDUList([primary, an, fq]).writeto(path, overwrite=True)


def ogip_rmf(path: Path) -> None:
    """OGIP response matrix (Chandra/XMM/Swift RMF): variable-length columns."""
    from astropy.io import fits

    rng = _rng(10)
    n, nchan = 1024, 1024
    lo = np.linspace(0.1, 12.0, n + 1).astype("f4")
    ngrp = rng.integers(1, 3, n).astype("i2")
    fchan, nch, matrix = [], [], []
    for g in ngrp:
        starts = np.sort(rng.integers(1, nchan - 64, g)).astype("i2")
        widths = rng.integers(1, 64, g).astype("i2")
        fchan.append(starts)
        nch.append(widths)
        matrix.append(rng.random(int(widths.sum())).astype("f4"))
    mat = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="ENERG_LO", format="E", unit="keV", array=lo[:-1]),
            fits.Column(name="ENERG_HI", format="E", unit="keV", array=lo[1:]),
            fits.Column(name="N_GRP", format="I", array=ngrp),
            fits.Column(
                name="F_CHAN", format="PI()", array=np.array(fchan, dtype=object)
            ),
            fits.Column(
                name="N_CHAN", format="PI()", array=np.array(nch, dtype=object)
            ),
            fits.Column(
                name="MATRIX", format="PE()", array=np.array(matrix, dtype=object)
            ),
        ],
        name="MATRIX",
    )
    mat.header["HDUCLASS"], mat.header["HDUCLAS1"] = "OGIP", "RESPONSE"
    mat.header["DETCHANS"], mat.header["TLMIN4"] = nchan, 1
    ebounds = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="CHANNEL", format="J", array=np.arange(1, nchan + 1)),
            fits.Column(
                name="E_MIN", format="E", unit="keV", array=np.linspace(0.1, 12, nchan)
            ),
            fits.Column(
                name="E_MAX",
                format="E",
                unit="keV",
                array=np.linspace(0.11, 12.01, nchan),
            ),
        ],
        name="EBOUNDS",
    )
    fits.HDUList([_primary(TELESCOP="CHANDRA", INSTRUME="ACIS"), mat, ebounds]).writeto(
        path, overwrite=True
    )


def _fpack(src: Path, dest: Path, *flags: str) -> None:
    exe = shutil.which("fpack")
    if exe is None:
        raise RuntimeError("fpack is not on PATH (it ships with the harness env)")
    if dest.exists():
        dest.unlink()
    subprocess.run(
        [exe, *flags, "-O", str(dest), str(src)], check=True, capture_output=True
    )


def fpack_table(path: Path) -> None:
    """A catalog and an event list tile-compressed with ``fpack -table``."""
    from astropy.io import fits

    with tempfile.TemporaryDirectory() as tmp:
        g, e = Path(tmp) / "g.fits", Path(tmp) / "e.fits"
        gaia_catalog(g)
        fermi_ft1(e)
        with fits.open(g) as a, fits.open(e) as b:
            fits.HDUList([fits.PrimaryHDU(), a[1].copy(), b[1].copy()]).writeto(
                Path(tmp) / "src.fits"
            )
        _fpack(Path(tmp) / "src.fits", path, "-table")


def fpack_mef(path: Path) -> None:
    """A MegaCam-like MEF of int16 CCDs (BZERO=32768) fpacked with RICE."""
    from astropy.io import fits

    rng = _rng(9)
    hdus = [_primary(TELESCOP="CFHT 3.6m", INSTRUME="MegaPrime", NEXTEND=4)]
    for k in range(4):
        raw = rng.normal(1000, 30, (512, 256)).astype(np.uint16)
        h = fits.ImageHDU(raw, name=f"ccd{k:02d}")
        hdus.append(h)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "src.fits"
        fits.HDUList(hdus).writeto(src)
        _fpack(src, path, "-r")


GENERATORS: dict[str, Callable[[Path], None]] = {
    "jwst_cal": jwst_cal,
    "hst_flt": hst_flt,
    "sdss_spec": sdss_spec,
    "gaia_catalog": gaia_catalog,
    "chandra_evt2": chandra_evt2,
    "xmm_evt": xmm_evt,
    "fermi_ft1": fermi_ft1,
    "uvfits": uvfits,
    "ogip_rmf": ogip_rmf,
    "fpack_table": fpack_table,
    "fpack_mef": fpack_mef,
}


def generate(name: str, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    if tmp.exists():
        tmp.unlink()
    GENERATORS[name](tmp)
    tmp.replace(path)
    return path
