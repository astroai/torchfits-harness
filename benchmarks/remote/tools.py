"""Comparator discovery for the remote lane.

Every comparator arm names a tool or library; ``require`` raises ``SkipArm``
with an explicit reason when it is missing, so an unavailable comparator is
listed as SKIPPED, never silently dropped. ``tool_version`` reports versions
for ``meta.json``.
"""

from __future__ import annotations

import importlib
import shutil
import subprocess
from functools import lru_cache

# arm name -> (executables, python modules) it needs
ARMS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "astropy_fsspec": ((), ("astropy", "fsspec", "aiohttp")),
    "astropy_fsspec_s3": ((), ("astropy", "fsspec", "s3fs")),
    "astropy_staged": ((), ("astropy",)),
    "fitsio_staged": ((), ("fitsio", "fsspec")),
    "fsspec": ((), ("fsspec", "aiohttp")),
    "s3fs": ((), ("s3fs",)),
    "obstore": ((), ("obstore",)),
    "s5cmd": (("s5cmd",), ()),
    "awscli": (("aws",), ()),
    "rclone": (("rclone",), ()),
    "cp": (("cp",), ()),
    "rsync": (("rsync",), ()),
    "shutil": ((), ()),
    # CANFAR VOSpace: vostools' CLI and Python client (not on conda-forge).
    "vcp": (("vcp",), ()),
    "vos_client": ((), ("vos",)),
}

# Named in the plan (§RC comparators) but with no local stand-in.
UNAVAILABLE: dict[str, str] = {
    "VOSpace service": (
        "vcp/vos talk to CANFAR's VOSpace service only (no local server); the "
        "vos_* cases run on CANFAR (scripts/canfar_remote_lane.sh)"
    ),
    "GPU idle fraction": (
        "needs a GPU training step; measured by the ML lane (H9) on CANFAR GPU "
        "sessions, not here"
    ),
}

_VERSION_CMD: dict[str, list[str]] = {
    "s5cmd": ["s5cmd", "version"],
    "awscli": ["aws", "--version"],
    "rclone": ["rclone", "version"],
    "cp": ["cp", "--version"],
    "rsync": ["rsync", "--version"],
    "vcp": ["vcp", "--version"],
}


@lru_cache(maxsize=None)
def missing(arm: str) -> str:
    """Empty when *arm* can run here, else what is missing."""
    exes, mods = ARMS.get(arm, ((), ()))
    for exe in exes:
        if shutil.which(exe) is None:
            hint = (
                "pip install vos (CANFAR)" if exe == "vcp" else "pixi run -e remote ..."
            )
            return f"{exe} not on PATH ({hint})"
    for mod in mods:
        try:
            importlib.import_module(mod)
        except Exception as exc:  # ImportError, or a broken optional dep
            return f"python module {mod} unavailable ({type(exc).__name__})"
    return ""


def require(arm: str) -> None:
    from benchmarks.ab_cases import SkipArm

    why = missing(arm)
    if why:
        raise SkipArm(why)


@lru_cache(maxsize=None)
def tool_version(arm: str) -> str | None:
    """Version string for a remote-lane arm; None for arms this module does not know."""
    if arm not in ARMS:
        return None
    why = missing(arm)
    if why:
        return f"unavailable: {why}"
    cmd = _VERSION_CMD.get(arm)
    if cmd is not None:
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            text = (out.stdout or out.stderr).strip().splitlines()
            return text[0] if text else "?"
        except Exception as exc:
            return f"? ({type(exc).__name__})"
    _, mods = ARMS[arm]
    parts = []
    for mod in mods:
        m = importlib.import_module(mod)
        parts.append(f"{mod} {getattr(m, '__version__', '?')}")
    return ", ".join(parts) or "python stdlib"


def inventory() -> dict[str, str]:
    """Every comparator arm with its version or why it is unavailable."""
    out = {arm: tool_version(arm) or "?" for arm in ARMS}
    out.update({k: f"unavailable: {v}" for k, v in UNAVAILABLE.items()})
    return out
