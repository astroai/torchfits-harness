"""Comparator registry (plan §H1): who torchfits is measured against.

The 1.4.0 decision: comparators are the ones installable from conda-forge or
PyPI into this environment -- astropy, fitsio, CFITSIO direct (the raw C
library), fpack/funpack and fitsverify -- plus every earlier torchfits
release (``bench-ab --subject r133=torchfits==1.3.3``). Every other library
the plan names is listed in :data:`UNAVAILABLE` with the reason, and every
report (``bench-ab`` meta, the scorecard, ``pixi run comparators``) prints
that list, so nothing is skipped silently.

Each available comparator names the case domains it has a driver for in
``benchmarks/ab_cases.py``. A comparator that is registered but missing on a
host (no ``fpack`` on PATH, no libcfitsio) is reported ``SKIPPED`` with the
reason by the case factories (:func:`require`).

``python -m benchmarks.comparators`` prints the table (``--markdown``).
"""

from __future__ import annotations

import argparse
import importlib
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Comparator:
    name: str
    kind: str  # "python", "c (ctypes)", "cli"
    what: str
    domains: tuple[str, ...]
    module: str = ""
    executable: str = ""
    version_cmd: tuple[str, ...] = ()


IN_PROCESS = ("image", "cutout", "compressed", "table", "header", "loader")

COMPARATORS: dict[str, Comparator] = {
    c.name: c
    for c in (
        Comparator(
            "astropy",
            "python",
            "astropy.io.fits",
            IN_PROCESS + ("cli",),
            module="astropy",
        ),
        Comparator(
            "fitsio", "python", "fitsio (CFITSIO wrapper)", IN_PROCESS, module="fitsio"
        ),
        Comparator(
            "cfitsio",
            "c (ctypes)",
            "CFITSIO direct: libcfitsio C calls via ctypes, no wrapper (raw ceiling)",
            IN_PROCESS,
        ),
        Comparator(
            "fpack",
            "cli",
            "fpack: tile-compress a FITS file",
            ("cli",),
            executable="fpack",
            version_cmd=("fpack", "-V"),
        ),
        Comparator(
            "funpack",
            "cli",
            "funpack: expand a tile-compressed FITS file",
            ("cli",),
            executable="funpack",
            version_cmd=("funpack", "-V"),
        ),
        Comparator(
            "fitsverify",
            "cli",
            "HEASARC fitsverify: FITS standard conformance",
            ("cli",),
            executable="fitsverify",
        ),
        Comparator(
            "imcopy",
            "cli",
            "CFITSIO imcopy: copy an image section (cutout) with the extended filename syntax",
            ("cli",),
            executable="imcopy",
        ),
    )
}

#: Comparators named in the plan (§H1) with no driver here, and why.
UNAVAILABLE: dict[str, str] = {
    "STILTS": (
        "not on conda-forge (checked `pixi search stilts`); the decision limits "
        "comparators to conda-forge/PyPI packages. The jar and openjdk are "
        "fetchable, so a later release can add it as an opt-in lane"
    ),
    "nom.tam.fits": "Java, Maven-only; not on conda-forge or PyPI (outside the decision)",
    "CCfits": (
        "conda-forge has ccfits 2.6, but a C++ driver needs a compiler toolchain "
        "in this env and CCfits is not in the 1.4.0 decision; CFITSIO direct "
        "covers the C ceiling it would measure"
    ),
    "EleFits": "not on conda-forge or PyPI",
    "fitsio (Rust crate) / fitsrs": "crates.io only (needs cargo); not on conda-forge or PyPI",
    "FITSIO.jl": "Julia package; outside the conda-forge/PyPI decision",
}


@lru_cache(maxsize=None)
def missing(name: str) -> str:
    """Empty when comparator ``name`` can run here, else what is missing."""
    comp = COMPARATORS.get(name)
    if comp is None:
        return UNAVAILABLE.get(name, f"unknown comparator {name!r}")
    if name == "cfitsio":
        from benchmarks.cfitsio_ctypes import missing as cf_missing

        return cf_missing()
    if comp.executable and shutil.which(comp.executable) is None:
        return f"{comp.executable} not on PATH (conda-forge cfitsio/fitsverify)"
    if comp.module:
        try:
            importlib.import_module(comp.module)
        except Exception as exc:
            return f"python module {comp.module} unavailable ({type(exc).__name__})"
    return ""


def require(name: str) -> None:
    """Raise ``SkipArm`` when comparator ``name`` cannot run here."""
    from benchmarks.ab_cases import SkipArm

    why = missing(name)
    if why:
        raise SkipArm(f"{name}: {why}")


@lru_cache(maxsize=None)
def version(name: str) -> str | None:
    """Version string of a registered comparator, ``None`` if not one."""
    comp = COMPARATORS.get(name)
    if comp is None:
        return None
    if missing(name):
        return f"unavailable: {missing(name)}"
    if name == "cfitsio":
        from benchmarks.cfitsio_ctypes import version as cf_version

        return cf_version()
    if comp.module:
        mod = importlib.import_module(comp.module)
        return str(getattr(mod, "__version__", "?"))
    if comp.version_cmd:
        try:
            r = subprocess.run(
                list(comp.version_cmd), capture_output=True, text=True, timeout=10
            )
            text = (r.stdout + r.stderr).strip().splitlines()
            return text[0].strip() if text else "?"
        except Exception as exc:
            return f"? ({type(exc).__name__})"
    # fitsverify/imcopy have no version flag: report the CFITSIO they link.
    try:
        from benchmarks.cfitsio_ctypes import version as cf_version

        return f"CFITSIO {cf_version()}"
    except Exception:
        return "?"


def rows() -> list[dict[str, str]]:
    """One row per comparator (available, missing here, or unavailable)."""
    out = []
    for c in COMPARATORS.values():
        why = missing(c.name)
        out.append(
            {
                "comparator": c.name,
                "kind": c.kind,
                "status": "available" if not why else "missing here",
                "version": (version(c.name) or "") if not why else "",
                "domains": ", ".join(c.domains),
                "note": why or c.what,
            }
        )
    for name, why in UNAVAILABLE.items():
        out.append(
            {
                "comparator": name,
                "kind": "",
                "status": "unavailable",
                "version": "",
                "domains": "",
                "note": why,
            }
        )
    out.append(
        {
            "comparator": "torchfits releases",
            "kind": "python",
            "status": "available",
            "version": "1.0.0 ... latest (PyPI)",
            "domains": "every case",
            "note": (
                "bench-ab --subject rNNN=torchfits==X.Y.Z: own venv per release; "
                "the torch ABI it was built for is installed into that venv"
            ),
        }
    )
    return out


def markdown() -> str:
    head = ["comparator", "kind", "status", "version", "domains", "note"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows():
        lines.append("| " + " | ".join(r[h].replace("|", "/") for h in head) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--markdown", action="store_true")
    args = p.parse_args(argv)
    if args.markdown:
        print(markdown())
        return 0
    for r in rows():
        print(
            f"{r['comparator']:<30} {r['status']:<13} {r['version'][:40]:<40} {r['note'][:90]}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
