"""Remote-lane datasets, written with numpy and astropy only.

One directory per tier holds the files every server serves (the HTTP root
and the uploaded bucket) and a ``manifest.json`` the cases read:

======================  =====================================  ====================
name                    ci tier                                full tier
======================  =====================================  ====================
``big_f32.fits``        2048x2048 float32 (16 MB)              8192x8192 (256 MB)
``big_rice.fits``       RICE_1 4096x4096 int16, row tiles      16384x16384
``mef.fits``            8 x 512x512 float32 extensions         16 x 2048x2048
``table.fits``          400k rows x 8 columns (~18 MB)         10M rows (~450 MB)
``small/*.fits``        128 x 64x64 float32 stamps             2048 stamps
======================  =====================================  ====================

``python -m benchmarks.remote.datasets --tier ci --out DIR`` writes them
(idempotent: existing files are kept when the manifest matches).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

TIERS: dict[str, dict[str, Any]] = {
    "ci": {
        "big_f32": (2048, 2048),
        "big_rice": (4096, 4096),
        "mef": (8, 512, 512),
        "table_rows": 400_000,
        "small": (128, 64),
        "cutout": 256,
    },
    "full": {
        "big_f32": (8192, 8192),
        "big_rice": (16384, 16384),
        "mef": (16, 2048, 2048),
        "table_rows": 10_000_000,
        "small": (2048, 64),
        "cutout": 512,
    },
}
SEED = 20261129
MANIFEST = "manifest.json"


def _rng(salt: int) -> np.random.Generator:
    return np.random.default_rng(SEED + salt)


def _big_f32(path: Path, shape: tuple[int, int]) -> None:
    from astropy.io import fits

    data = _rng(1).normal(size=shape).astype(np.float32)
    fits.PrimaryHDU(data).writeto(path, overwrite=True)


def _big_rice(path: Path, shape: tuple[int, int]) -> None:
    from astropy.io import fits

    rng = _rng(2)
    hdus: list[Any] = [fits.PrimaryHDU()]
    # Broadcast the smooth part and add noise band by band to bound memory on
    # the full tier (16k x 16k).
    sx = np.sin(np.arange(shape[1], dtype=np.float32) / 37.0)
    cy = np.cos(np.arange(shape[0], dtype=np.float32) / 53.0)
    data = np.empty(shape, dtype=np.int16)
    step = 1024
    for y0 in range(0, shape[0], step):
        band = 1000.0 + 200.0 * cy[y0 : y0 + step, None] * sx[None, :]
        band += rng.normal(scale=10.0, size=band.shape).astype(np.float32)
        data[y0 : y0 + step] = band.astype(np.int16)
    hdus.append(
        fits.CompImageHDU(
            data, compression_type="RICE_1", tile_shape=(1, shape[1]), name="SCI"
        )
    )
    fits.HDUList(hdus).writeto(path, overwrite=True)


def _mef(path: Path, shape: tuple[int, int, int]) -> None:
    from astropy.io import fits

    rng = _rng(3)
    hdus: list[Any] = [fits.PrimaryHDU()]
    for i in range(shape[0]):
        hdus.append(
            fits.ImageHDU(
                rng.normal(size=shape[1:]).astype(np.float32), name=f"CCD{i + 1}"
            )
        )
    fits.HDUList(hdus).writeto(path, overwrite=True)


def _table(path: Path, nrows: int) -> None:
    from astropy.io import fits

    rng = _rng(4)
    cols = [
        fits.Column(name="ID", format="K", array=np.arange(nrows, dtype=np.int64)),
        fits.Column(name="RA", format="D", array=rng.uniform(0, 360, nrows)),
        fits.Column(name="DEC", format="D", array=rng.uniform(-90, 90, nrows)),
        fits.Column(name="FLUX", format="E", array=rng.normal(size=nrows).astype("f4")),
        fits.Column(
            name="MAG", format="E", array=rng.uniform(14, 26, nrows).astype("f4")
        ),
        fits.Column(
            name="FLAG", format="J", array=rng.integers(0, 16, nrows).astype("i4")
        ),
        fits.Column(
            name="CCD", format="I", array=rng.integers(0, 40, nrows).astype("i2")
        ),
        fits.Column(
            name="BAND",
            format="4A",
            array=np.array(["u", "g", "r", "i"])[rng.integers(0, 4, nrows)],
        ),
    ]
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols)]).writeto(
        path, overwrite=True
    )


def _small(directory: Path, n: int, side: int) -> list[str]:
    from astropy.io import fits

    directory.mkdir(parents=True, exist_ok=True)
    rng = _rng(5)
    names = []
    for i in range(n):
        name = f"stamp_{i:05d}.fits"
        fits.PrimaryHDU(rng.normal(size=(side, side)).astype(np.float32)).writeto(
            directory / name, overwrite=True
        )
        names.append(name)
    return names


def build(out: Path, tier: str = "ci") -> dict[str, Any]:
    """Write the tier's files under *out* and return the manifest."""
    if tier not in TIERS:
        raise SystemExit(f"unknown tier {tier!r}: {sorted(TIERS)}")
    spec = TIERS[tier]
    out.mkdir(parents=True, exist_ok=True)
    mpath = out / MANIFEST
    if mpath.is_file():
        old = json.loads(mpath.read_text())
        if old.get("tier") == tier and all(
            (out / f["path"]).exists() for f in old["files"].values()
        ):
            return old
    h, w = spec["big_rice"]
    c = spec["cutout"]
    cy, cx = h // 2, w // 3
    n_small, side = spec["small"]
    _big_f32(out / "big_f32.fits", spec["big_f32"])
    _big_rice(out / "big_rice.fits", spec["big_rice"])
    _mef(out / "mef.fits", spec["mef"])
    _table(out / "table.fits", spec["table_rows"])
    small = _small(out / "small", n_small, side)
    bh, bw = spec["big_f32"]
    manifest: dict[str, Any] = {
        "tier": tier,
        "files": {
            "big_f32": {
                "path": "big_f32.fits",
                "hdu": 0,
                "shape": [bh, bw],
                "cutout": [bw // 3, bh // 2, bw // 3 + c, bh // 2 + c],
            },
            "big_rice": {
                "path": "big_rice.fits",
                "hdu": 1,
                "shape": [h, w],
                # x1, y1, x2, y2 (0-based, end-exclusive) as read_subset takes
                "cutout": [cx, cy, cx + c, cy + c],
            },
            "mef": {"path": "mef.fits", "hdu": spec["mef"][0] // 2 + 1},
            "table": {
                "path": "table.fits",
                "hdu": 1,
                "nrows": spec["table_rows"],
                "columns": ["RA", "MAG"],
                "rows": [spec["table_rows"] // 2 + 1, 10_000],  # 1-based start, count
                "where": ["MAG", ">", 25.5],
            },
            "small": {"path": "small", "names": small, "side": side},
        },
    }
    for f in manifest["files"].values():
        p = out / f["path"]
        f["bytes"] = (
            sum(q.stat().st_size for q in p.glob("*.fits"))
            if p.is_dir()
            else p.stat().st_size
        )
    mpath.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def load_manifest(root: Path) -> dict[str, Any]:
    return json.loads((root / MANIFEST).read_text())


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--tier", default="ci", choices=sorted(TIERS))
    p.add_argument("--out", type=Path, default=Path("benchmarks_data/remote"))
    args = p.parse_args(argv)
    out = args.out / args.tier
    m = build(out, args.tier)
    for name, f in m["files"].items():
        print(f"{name:10s} {f['bytes'] / 1e6:8.1f} MB  {out / f['path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
