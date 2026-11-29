"""Cross-library usability cookbook (plan §H6).

The common FITS tasks, each written the idiomatic way with torchfits, astropy
and fitsio, and with the torchfits command line and the CFITSIO tools where a
shell user would reach for them. For every recipe the runner records

- **lines**: non-blank, non-comment source lines, imports included (shell
  recipes: commands), as a reader would copy them;
- **time**: the median wall time of the recipe on the same fixtures (Python
  recipes run in-process after one warm-up call, so imports are paid once;
  shell recipes are whole processes, start-up included);
- a **check** that the recipe did the task (shape, row count, keyword...),
  so every library is timed doing the same work.

The task ids and titles are the contract with torchfits' cookbook page
(``docs/cookbook.md`` there uses the same names)::

    pixi run cookbook                       # markdown table on stdout
    pixi run cookbook --markdown docs/cookbook.md --recipes

Recipes see these names (prepared, not counted): ``IMAGE`` (2048x2048
float32), ``IMAGE_I16`` (1024x1024 int16), ``MEF`` (primary + 8 image
extensions), ``TABLE`` (200k rows x 8 columns), ``CHECKED`` (MEF with
checksums), ``STAMPS`` (64 small images), ``OUT`` / ``OUT_PARQUET`` (output
paths), ``EDIT`` and ``APPEND`` (fresh copies of ``MEF`` and ``TABLE`` before
every call), ``ARRAY``/``TENSOR`` and ``ARRAY_I16``/``TENSOR_I16`` (data to
write) and ``ROWS`` (1000 new rows: a dict of arrays; ``ROWS_REC``, the same
as a record array, for fitsio). A recipe leaves its answer in ``result``.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LIBRARIES = ("torchfits", "astropy", "fitsio", "torchfits CLI", "CFITSIO tools")


@dataclass(frozen=True)
class Task:
    id: str
    title: str
    what: str


TASKS: tuple[Task, ...] = (
    Task("open_inspect", "Open / inspect", "list the HDUs of a 9-HDU MEF"),
    Task("read_image", "Read image", "read a 2048x2048 float32 image"),
    Task("cutout", "Cutout", "64x64 pixels at (1000, 1000)"),
    Task(
        "read_table_subset",
        "Read table subset",
        "2 of 8 columns, rows 100000-101000 of 200k",
    ),
    Task("filter", "Filter", "rows with MAG > 25 of 200k"),
    Task("convert", "Convert", "a 200k-row table to Parquet"),
    Task("write", "Write", "a 1024x1024 float32 image"),
    Task("compress", "Compress", "a 1024x1024 int16 image with RICE_1"),
    Task("edit_header", "Edit header", "set OBJECT in the primary header, in place"),
    Task("verify", "Verify", "check a MEF's checksums / conformance"),
    Task("append_rows", "Append rows", "1000 rows to a 200k-row table, in place"),
    Task("dataloader", "Build a DataLoader", "one epoch over 64 stamp files, batch 16"),
)


@dataclass(frozen=True)
class Recipe:
    task: str
    library: str
    code: str
    shell: bool = False
    note: str = ""

    def lines(self) -> int:
        return sum(
            1
            for ln in self.code.strip().splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        )


def _r(task: str, library: str, code: str, **kw: Any) -> Recipe:
    import textwrap

    return Recipe(task, library, textwrap.dedent(code).strip("\n"), **kw)


RECIPES: tuple[Recipe, ...] = (
    # -- open / inspect --------------------------------------------------
    _r(
        "open_inspect",
        "torchfits",
        """
        import torchfits
        with torchfits.open(MEF) as hdul:
            result = repr(hdul)
        """,
    ),
    _r(
        "open_inspect",
        "astropy",
        """
        from astropy.io import fits
        with fits.open(MEF) as hdul:
            result = hdul.info(output=False)
        """,
    ),
    _r(
        "open_inspect",
        "fitsio",
        """
        import fitsio
        with fitsio.FITS(MEF) as f:
            result = str(f)
        """,
    ),
    _r("open_inspect", "torchfits CLI", "torchfits info {MEF}", shell=True),
    # -- read image ------------------------------------------------------
    _r(
        "read_image",
        "torchfits",
        """
        import torchfits
        result = torchfits.read(IMAGE)
        """,
    ),
    _r(
        "read_image",
        "astropy",
        """
        from astropy.io import fits
        result = fits.getdata(IMAGE)
        """,
        note=(
            "a lazy memmap: pixels are read on first access, so the time "
            "excludes the read; a tensor needs native byte order (+1 line)"
        ),
    ),
    _r(
        "read_image",
        "fitsio",
        """
        import fitsio
        result = fitsio.read(IMAGE)
        """,
        note="numpy array",
    ),
    # -- cutout ----------------------------------------------------------
    _r(
        "cutout",
        "torchfits",
        """
        import torchfits
        result = torchfits.read_subset(IMAGE, 0, 1000, 1000, 1064, 1064)
        """,
    ),
    _r(
        "cutout",
        "astropy",
        """
        from astropy.io import fits
        with fits.open(IMAGE) as hdul:
            result = hdul[0].section[1000:1064, 1000:1064]
        """,
    ),
    _r(
        "cutout",
        "fitsio",
        """
        import fitsio
        with fitsio.FITS(IMAGE) as f:
            result = f[0][1000:1064, 1000:1064]
        """,
    ),
    _r(
        "cutout",
        "torchfits CLI",
        "torchfits cutout {IMAGE} --box 1000,1000,1064,1064 -o {OUT}",
        shell=True,
    ),
    _r(
        "cutout",
        "CFITSIO tools",
        "imcopy '{IMAGE}[1001:1064,1001:1064]' {OUT}",
        shell=True,
        note="imcopy",
    ),
    # -- read table subset ----------------------------------------------
    _r(
        "read_table_subset",
        "torchfits",
        """
        import torchfits
        result = torchfits.table.read(TABLE, columns=["RA", "MAG"], row_slice=(100_000, 101_000))
        """,
    ),
    _r(
        "read_table_subset",
        "astropy",
        """
        from astropy.io import fits
        with fits.open(TABLE) as hdul:
            rows = hdul[1].data[100_000:101_000]
            result = {name: rows[name] for name in ("RA", "MAG")}
        """,
    ),
    _r(
        "read_table_subset",
        "fitsio",
        """
        import fitsio
        result = fitsio.read(TABLE, ext=1, columns=["RA", "MAG"], rows=range(100_000, 101_000))
        """,
    ),
    _r(
        "read_table_subset",
        "torchfits CLI",
        "torchfits convert {TABLE} -c RA,MAG --row-slice 100000:101000 -o {OUT_PARQUET}",
        shell=True,
        note="to a Parquet file",
    ),
    # -- filter ------------------------------------------------------------
    _r(
        "filter",
        "torchfits",
        """
        import torchfits
        result = torchfits.table.read(TABLE, where="MAG > 25")
        """,
    ),
    _r(
        "filter",
        "astropy",
        """
        from astropy.io import fits
        data = fits.getdata(TABLE, 1)
        result = data[data["MAG"] > 25]
        """,
    ),
    _r(
        "filter",
        "fitsio",
        """
        import fitsio
        with fitsio.FITS(TABLE) as f:
            result = f[1][f[1].where("MAG > 25")]
        """,
    ),
    _r(
        "filter",
        "torchfits CLI",
        "torchfits convert {TABLE} --where 'MAG > 25' -o {OUT_PARQUET}",
        shell=True,
        note="to a Parquet file",
    ),
    _r(
        "filter",
        "CFITSIO tools",
        "fitscopy '{TABLE}[1][MAG > 25]' '!{OUT}'",
        shell=True,
        note="fitscopy, to a FITS file",
    ),
    # -- convert -----------------------------------------------------------
    _r(
        "convert",
        "torchfits",
        """
        import torchfits
        torchfits.table.write_parquet(OUT_PARQUET, TABLE)
        """,
    ),
    _r(
        "convert",
        "astropy",
        """
        from astropy.table import Table
        Table.read(TABLE, hdu=1).write(OUT_PARQUET, format="parquet", overwrite=True)
        """,
    ),
    _r(
        "convert",
        "fitsio",
        """
        import fitsio
        import pandas as pd
        data = fitsio.read(TABLE, ext=1)
        columns = {n: data[n].astype(data[n].dtype.newbyteorder("=")) for n in data.dtype.names}
        pd.DataFrame(columns).to_parquet(OUT_PARQUET)
        """,
        note="fitsio returns big-endian arrays; Arrow needs native order",
    ),
    _r(
        "convert",
        "torchfits CLI",
        "torchfits convert {TABLE} -o {OUT_PARQUET}",
        shell=True,
    ),
    # -- write -------------------------------------------------------------
    _r(
        "write",
        "torchfits",
        """
        import torchfits
        torchfits.write(OUT, TENSOR, overwrite=True)
        """,
    ),
    _r(
        "write",
        "astropy",
        """
        from astropy.io import fits
        fits.writeto(OUT, ARRAY, overwrite=True)
        """,
    ),
    _r(
        "write",
        "fitsio",
        """
        import fitsio
        fitsio.write(OUT, ARRAY, clobber=True)
        """,
    ),
    # -- compress ----------------------------------------------------------
    _r(
        "compress",
        "torchfits",
        """
        import torchfits
        torchfits.write(OUT, TENSOR_I16, compress="RICE_1", overwrite=True)
        """,
    ),
    _r(
        "compress",
        "astropy",
        """
        from astropy.io import fits
        fits.CompImageHDU(ARRAY_I16, compression_type="RICE_1").writeto(OUT, overwrite=True)
        """,
    ),
    _r(
        "compress",
        "fitsio",
        """
        import fitsio
        fitsio.write(OUT, ARRAY_I16, compress="RICE", clobber=True)
        """,
    ),
    _r(
        "compress",
        "torchfits CLI",
        "torchfits compress --algorithm RICE_1 {IMAGE_I16} -o {OUT}",
        shell=True,
        note="file to file",
    ),
    _r(
        "compress",
        "CFITSIO tools",
        "fpack -r -O {OUT} {IMAGE_I16}",
        shell=True,
        note="fpack, file to file",
    ),
    # -- edit header -------------------------------------------------------
    _r(
        "edit_header",
        "torchfits",
        """
        import torchfits
        torchfits.update_header(EDIT, {"OBJECT": "NGC 1234"}, hdu=0)
        """,
    ),
    _r(
        "edit_header",
        "astropy",
        """
        from astropy.io import fits
        fits.setval(EDIT, "OBJECT", value="NGC 1234")
        """,
    ),
    _r(
        "edit_header",
        "fitsio",
        """
        import fitsio
        with fitsio.FITS(EDIT, "rw") as f:
            f[0].write_key("OBJECT", "NGC 1234")
        """,
    ),
    _r(
        "edit_header",
        "torchfits CLI",
        "torchfits setkey {EDIT} -k OBJECT --value 'NGC 1234'",
        shell=True,
    ),
    # -- verify ------------------------------------------------------------
    _r(
        "verify",
        "torchfits",
        """
        import torchfits
        result = [torchfits.verify_checksums(CHECKED, hdu=i) for i in range(torchfits.read_num_hdus(CHECKED))]
        """,
        note="checksums only; standard conformance is `torchfits verify --strict`",
    ),
    _r(
        "verify",
        "astropy",
        """
        from astropy.io import fits
        with fits.open(CHECKED, checksum=True) as hdul:
            hdul.verify("exception")
        """,
        note="checksums (warnings) and astropy's own structural rules",
    ),
    _r(
        "verify",
        "fitsio",
        """
        import fitsio
        with fitsio.FITS(CHECKED) as f:
            result = [hdu.verify_checksum() for hdu in f]
        """,
        note="checksums only",
    ),
    _r("verify", "torchfits CLI", "torchfits verify --strict {CHECKED}", shell=True),
    _r(
        "verify",
        "CFITSIO tools",
        "fitsverify -q {CHECKED}",
        shell=True,
        note="fitsverify",
    ),
    # -- append rows -------------------------------------------------------
    _r(
        "append_rows",
        "torchfits",
        """
        import torchfits
        torchfits.table.append_rows(APPEND, ROWS)
        """,
    ),
    _r(
        "append_rows",
        "astropy",
        """
        from astropy.io import fits
        with fits.open(APPEND, memmap=False) as hdul:
            old = hdul[1]
            n = len(old.data)
            new = fits.BinTableHDU.from_columns(old.columns, nrows=n + len(ROWS["ID"]))
            for name in old.columns.names:
                new.data[name][n:] = ROWS[name]
            fits.HDUList([hdul[0].copy(), new]).writeto(APPEND, overwrite=True)
        """,
        note="rewrites the file",
    ),
    _r(
        "append_rows",
        "fitsio",
        """
        import fitsio
        with fitsio.FITS(APPEND, "rw") as f:
            f[1].append(ROWS_REC)
        """,
    ),
    # -- DataLoader --------------------------------------------------------
    _r(
        "dataloader",
        "torchfits",
        """
        from torchfits.data import FitsImageDataset, make_loader
        loader = make_loader(FitsImageDataset(STAMPS, return_label=False), batch_size=16)
        result = sum(1 for _batch in loader)
        """,
    ),
    _r(
        "dataloader",
        "astropy",
        """
        import torch
        from astropy.io import fits
        from torch.utils.data import DataLoader, Dataset
        class Stamps(Dataset):
            def __len__(self):
                return len(STAMPS)
            def __getitem__(self, i):
                return torch.from_numpy(fits.getdata(STAMPS[i]).astype("float32"))
        result = sum(1 for _batch in DataLoader(Stamps(), batch_size=16))
        """,
    ),
    _r(
        "dataloader",
        "fitsio",
        """
        import fitsio
        import torch
        from torch.utils.data import DataLoader, Dataset
        class Stamps(Dataset):
            def __len__(self):
                return len(STAMPS)
            def __getitem__(self, i):
                return torch.from_numpy(fitsio.read(STAMPS[i]).astype("float32"))
        result = sum(1 for _batch in DataLoader(Stamps(), batch_size=16))
        """,
    ),
)


#: Tasks with no recipe for a library, and why (reported, not left blank).
NOT_APPLICABLE: dict[tuple[str, str], str] = {
    (
        "open_inspect",
        "CFITSIO tools",
    ): "no listing tool in the conda-forge cfitsio package",
    (
        "read_image",
        "torchfits CLI",
    ): "a shell user reads with `torchfits stats`/`convert`",
    ("dataloader", "torchfits CLI"): "not a shell task",
    ("dataloader", "CFITSIO tools"): "not a shell task",
    ("append_rows", "torchfits CLI"): "no CLI command appends rows",
    ("append_rows", "CFITSIO tools"): "no tool in the conda-forge cfitsio package",
    (
        "edit_header",
        "CFITSIO tools",
    ): "modhead is not in the conda-forge cfitsio package",
}


# --------------------------------------------------------------------------
# Fixtures and checks
# --------------------------------------------------------------------------


def make_fixtures(root: Path) -> dict[str, Any]:
    from astropy.io import fits

    from benchmarks.ab_cases import FIXTURES, fixture_path

    root.mkdir(parents=True, exist_ok=True)
    for name in (
        "img_large_f32",
        "img_medium_i16",
        "mef_8x256",
        "table_200k",
        "stamps_64",
    ):
        p = fixture_path(root, name)
        if not p.exists():
            FIXTURES[name](p)
    checked = root / "checked.fits"
    with fits.open(fixture_path(root, "mef_8x256")) as hdul:
        hdul.writeto(checked, overwrite=True, checksum=True)
    rng = np.random.default_rng(6)
    with fits.open(fixture_path(root, "table_200k")) as hdul:
        dtype = hdul[1].data.dtype
    rows_rec = np.zeros(1000, dtype=dtype.newbyteorder("="))
    for name in dtype.names:
        kind = dtype[name].kind
        rows_rec[name] = (
            rng.integers(0, 10, 1000)
            if kind in "iu"
            else b"g"
            if kind == "S"
            else rng.random(1000)
        )
    import torch

    array = np.random.default_rng(7).normal(size=(1024, 1024)).astype("float32")
    array_i16 = fits.getdata(fixture_path(root, "img_medium_i16"))
    array_i16 = array_i16.astype(array_i16.dtype.newbyteorder("="))
    return {
        "IMAGE": str(fixture_path(root, "img_large_f32")),
        "IMAGE_I16": str(fixture_path(root, "img_medium_i16")),
        "MEF": str(fixture_path(root, "mef_8x256")),
        "TABLE": str(fixture_path(root, "table_200k")),
        "CHECKED": str(checked),
        "STAMPS": sorted(
            str(p) for p in fixture_path(root, "stamps_64").glob("*.fits")
        ),
        "ARRAY": array,
        "TENSOR": torch.from_numpy(array),
        "ARRAY_I16": array_i16,
        "TENSOR_I16": torch.from_numpy(array_i16),
        "ROWS": {n: rows_rec[n] for n in dtype.names},
        "ROWS_REC": rows_rec,
    }


def _check(task: str, ns: dict[str, Any], env: dict[str, Any], shell: bool) -> None:
    """Raise when a recipe did not do its task."""
    from astropy.io import fits

    res = ns.get("result")
    if task == "read_image" and not shell:
        assert tuple(res.shape) == (2048, 2048)
    elif task == "cutout":
        got = np.asarray(res) if not shell else fits.getdata(env["OUT"])
        want = fits.getdata(env["IMAGE"])[1000:1064, 1000:1064]
        np.testing.assert_array_equal(np.asarray(got), want)
    elif task == "read_table_subset" and not shell:
        n = res.num_rows if hasattr(res, "num_rows") else len(res["RA"])
        assert n == 1000
    elif task == "filter":
        mag = fits.getdata(env["TABLE"], 1)["MAG"]
        want = int((mag > 25).sum())
        if shell:
            out = (
                env["OUT_PARQUET"] if Path(env["OUT_PARQUET"]).exists() else env["OUT"]
            )
            if out.endswith(".parquet"):
                import pyarrow.parquet as pq

                assert pq.read_metadata(out).num_rows == want
            else:
                assert len(fits.getdata(out, 1)) == want
        else:
            assert (res.num_rows if hasattr(res, "num_rows") else len(res)) == want
    elif task == "convert":
        import pyarrow.parquet as pq

        assert pq.read_metadata(env["OUT_PARQUET"]).num_rows == 200_000
    elif task == "write":
        np.testing.assert_array_equal(fits.getdata(env["OUT"]), env["ARRAY"])
    elif task == "compress":
        with fits.open(env["OUT"]) as hdul:
            assert isinstance(hdul[1], fits.CompImageHDU)
            np.testing.assert_array_equal(hdul[1].data, env["ARRAY_I16"])
    elif task == "edit_header":
        assert fits.getheader(env["EDIT"])["OBJECT"] == "NGC 1234"
    elif task == "append_rows":
        assert fits.getheader(env["APPEND"], 1)["NAXIS2"] == 201_000
    elif task == "dataloader":
        assert res == 4


# --------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------


def _before(task: str, env: dict[str, Any], scratch: Path) -> Callable[[], None]:
    def reset() -> None:
        for key in ("OUT", "OUT_PARQUET"):
            Path(env[key]).unlink(missing_ok=True)
        if task == "edit_header":
            shutil.copyfile(env["MEF"], env["EDIT"])
        if task == "append_rows":
            shutil.copyfile(env["TABLE"], env["APPEND"])

    return reset


def time_recipe(
    recipe: Recipe,
    fixtures: dict[str, Any],
    scratch: Path,
    *,
    budget_s: float,
    max_n: int,
) -> dict[str, Any]:
    env = dict(fixtures)
    env.update(
        OUT=str(scratch / "out.fits"),
        OUT_PARQUET=str(scratch / "out.parquet"),
        EDIT=str(scratch / "edit.fits"),
        APPEND=str(scratch / "append.fits"),
    )
    reset = _before(recipe.task, env, scratch)
    if recipe.shell:
        argv = recipe.code.format(
            **{k: v for k, v in env.items() if isinstance(v, str)}
        )
        exe = shlex.split(argv)[0]
        if shutil.which(exe) is None:
            return {"status": "missing", "note": f"{exe} not on PATH"}

        def call() -> dict[str, Any]:
            r = subprocess.run(argv, shell=True, capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(
                    f"exit {r.returncode}: {(r.stderr or r.stdout)[-200:]}"
                )
            return {}

    else:
        code = compile(recipe.code, f"<{recipe.task}:{recipe.library}>", "exec")

        def call() -> dict[str, Any]:
            ns: dict[str, Any] = dict(env)
            exec(code, ns)
            return ns

    samples: list[float] = []
    try:
        reset()
        ns = call()  # warm-up (imports, caches) and correctness check
        _check(recipe.task, ns, env, recipe.shell)
        t_end = time.perf_counter() + budget_s
        while len(samples) < max_n and (
            len(samples) < 3 or time.perf_counter() < t_end
        ):
            reset()
            t0 = time.perf_counter()
            call()
            samples.append(time.perf_counter() - t0)
    except Exception as exc:
        return {"status": "error", "note": f"{type(exc).__name__}: {str(exc)[:160]}"}
    return {"status": "ok", "time_s": statistics.median(samples), "n": len(samples)}


def run(budget_s: float = 1.0, max_n: int = 30, only: str = "") -> list[dict[str, Any]]:
    import re

    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    rx = re.compile(only) if only else None
    out: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="torchfits_cookbook_") as tmp:
        root = Path(tmp)
        fixtures = make_fixtures(root / "fx")
        for task in TASKS:
            if rx and not rx.search(task.id):
                continue
            for lib in LIBRARIES:
                recipe = next(
                    (r for r in RECIPES if r.task == task.id and r.library == lib), None
                )
                row: dict[str, Any] = {
                    "task": task.id,
                    "title": task.title,
                    "library": lib,
                }
                if recipe is None:
                    why = NOT_APPLICABLE.get((task.id, lib))
                    if why is None and lib in ("torchfits CLI", "CFITSIO tools"):
                        continue
                    row.update(status="n/a", note=why or "no recipe")
                    out.append(row)
                    continue
                scratch = root / f"{task.id}_{lib.replace(' ', '_')}"
                scratch.mkdir()
                row.update(lines=recipe.lines(), code=recipe.code, shell=recipe.shell)
                row.update(
                    time_recipe(
                        recipe, fixtures, scratch, budget_s=budget_s, max_n=max_n
                    )
                )
                if recipe.note:
                    row["note"] = (row.get("note", "") + " " + recipe.note).strip()
                out.append(row)
                print(
                    f"[cookbook] {task.id:<18} {lib:<14} {row['status']:<7} "
                    f"lines={row.get('lines', '')} time={row.get('time_s', '')}",
                    file=sys.stderr,
                    flush=True,
                )
    return out


def _fmt_time(v: float | None) -> str:
    if v is None:
        return ""
    if v >= 1:
        return f"{v:.2f} s"
    return f"{v * 1e3:.3g} ms" if v >= 1e-3 else f"{v * 1e6:.3g} µs"


def render(
    rows: list[dict[str, Any]], *, recipes: bool = False, header: str = ""
) -> str:
    by = {(r["task"], r["library"]): r for r in rows}
    libs = [lib for lib in LIBRARIES if any(r["library"] == lib for r in rows)]
    out = ["# Usability cookbook", ""]
    if header:
        out += [header, ""]
    out += [
        "Each cell: **lines** of code (imports included; shell: commands) / median "
        "wall time. Python recipes are timed in process after a warm-up call; "
        "shell recipes are whole processes, start-up included. `n/a`: no "
        "idiomatic way (reason below). **Fewest lines** compares the Python "
        "libraries (plan §0.5: torchfits no longer than the best competitor).",
        "",
    ]
    head = ["task", "what"] + libs + ["fewest lines (Python)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for task in TASKS:
        cells = [task.title, task.what]
        py: dict[str, int] = {}
        for lib in libs:
            r = by.get((task.id, lib))
            if r is None:
                cells.append("")
            elif r["status"] == "ok":
                cells.append(f"{r['lines']} / {_fmt_time(r['time_s'])}")
                if not r.get("shell"):
                    py[lib] = r["lines"]
            else:
                cells.append(r["status"])
        if py:
            best = min(py.values())
            winners = sorted(k for k, v in py.items() if v == best)
            tf = py.get("torchfits")
            if tf is None:
                mark = " ✗ (no torchfits recipe)"
            else:
                mark = " ✓" if tf <= best else " ✗"
            cells.append(f"{best} ({', '.join(winners)}){mark}")
        else:
            cells.append("")
        lines.append("| " + " | ".join(cells) + " |")
    out += lines + [""]
    notes = [(r["title"], r["library"], r["note"]) for r in rows if r.get("note")]
    if notes:
        out += ["Notes:", ""]
        out += [f"- {t}, {lib}: {n}" for t, lib, n in notes]
        out.append("")
    if recipes:
        out += ["## Recipes", ""]
        for task in TASKS:
            out += [
                f"### {task.title}",
                "",
                task.what[0].upper() + task.what[1:] + ".",
                "",
            ]
            for lib in libs:
                r = by.get((task.id, lib))
                if r is None or "code" not in r:
                    continue
                lang = "bash" if r.get("shell") else "python"
                out += [f"**{lib}**", "", f"```{lang}", r["code"], "```", ""]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--budget", type=float, default=1.0, help="Seconds per recipe")
    p.add_argument("--max-n", type=int, default=30)
    p.add_argument("--only", default="", help="Regex on task id")
    p.add_argument("--recipes", action="store_true", help="Append every recipe's code")
    p.add_argument("--markdown", type=Path, default=None)
    p.add_argument("--json", type=Path, default=None)
    args = p.parse_args(argv)
    rows = run(args.budget, args.max_n, args.only)
    import platform

    import torchfits

    header = (
        f"Generated by `pixi run cookbook` on {platform.system()} {platform.machine()}, "
        f"{time.strftime('%Y-%m-%d')}, torchfits {torchfits.__version__}. Times are "
        "from a shared 4-core host: compare within a row, not across runs."
    )
    md = render(rows, recipes=args.recipes, header=header)
    print(md)
    if args.markdown:
        args.markdown.write_text(md + "\n", encoding="utf-8")
    if args.json:
        args.json.write_text(json.dumps(rows, indent=2, default=str) + "\n")
    bad = [r for r in rows if r["status"] == "error"]
    for r in bad:
        print(
            f"[cookbook] ERROR {r['task']} {r['library']}: {r['note']}", file=sys.stderr
        )
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
