"""Download a CANFAR /arc directory over HTTPS with the CADC proxy certificate.

The fallback for scripts/fetch_canfar_bench_vos.sh when VOSpace (vault) is
unavailable: CANFAR sessions also archive their run directory to /arc/home,
which the arc service serves at ws-uv.canfar.net/arc.

    python scripts/fetch_canfar_arc.py home/<user>/<dir>/<run-id> benchmarks_results/<run-id>

Skips ``_raw`` and ``fixtures`` (kept inputs), ``_subjects``,
``release-venv`` and ``venv-*`` (the subjects' virtualenvs), ``_wheels``,
and links (a venv's ``bin/python``: the files endpoint answers 400). Exits 1
if nothing was fetched.
"""

from __future__ import annotations

import argparse
import os
import ssl
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ARC = os.environ.get("TORCHFITS_ARC_SERVICE", "https://ws-uv.canfar.net/arc")
CERT = os.path.expanduser(os.environ.get("CADC_CERT", "~/.ssl/cadcproxy.pem"))
NS = {
    "vos": "http://www.ivoa.net/xml/VOSpace/v2.0",
    "xsi": "http://www.w3.org/2001/XMLSchema-instance",
}
TYPE = f"{{{NS['xsi']}}}type"
SKIP = {"_raw", "_subjects", "_wheels", "release-venv", "fixtures"}


def _context() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    ctx.load_cert_chain(CERT)
    return ctx


def _children(ctx: ssl.SSLContext, path: str) -> list[tuple[str, str]]:
    url = f"{ARC}/nodes/{urllib.parse.quote(path)}?limit=100000"
    with urllib.request.urlopen(url, context=ctx, timeout=120) as resp:
        root = ET.fromstring(resp.read())
    if root.get(TYPE) != "vos:ContainerNode":
        raise SystemExit(f"{path} is not a directory on /arc")
    out = []
    for node in root.findall("vos:nodes/vos:node", NS):
        name = node.get("uri", "").rstrip("/").rsplit("/", 1)[-1]
        out.append((name, node.get(TYPE, "")))
    return out


def _download(ctx: ssl.SSLContext, path: str, dest: Path) -> None:
    url = f"{ARC}/files/{urllib.parse.quote(path)}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    with (
        urllib.request.urlopen(url, context=ctx, timeout=600) as resp,
        tmp.open("wb") as fh,
    ):
        while chunk := resp.read(1 << 20):
            fh.write(chunk)
    tmp.replace(dest)


def fetch(ctx: ssl.SSLContext, path: str, dest: Path) -> int:
    copied = 0
    for name, kind in _children(ctx, path):
        if name in SKIP or name.startswith("venv-"):
            continue
        if kind == "vos:ContainerNode":
            copied += fetch(ctx, f"{path}/{name}", dest / name)
        elif kind == "vos:DataNode":
            _download(ctx, f"{path}/{name}", dest / name)
            copied += 1
    return copied


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("arc_path", help="path under /arc, e.g. home/<user>/<dir>/<run-id>")
    ap.add_argument("dest", type=Path)
    args = ap.parse_args()
    path = args.arc_path.removeprefix("/arc/").strip("/")
    copied = fetch(_context(), path, args.dest)
    if not copied:
        print(f"no files under /arc/{path}", file=sys.stderr)
        return 1
    print(f"fetched {copied} files from /arc/{path} -> {args.dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
