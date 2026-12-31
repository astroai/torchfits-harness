"""Fetch real files for the sweep, from the archives that ``files.tsv`` names.

Examples::

    pixi run sweep-fetch --most 1          # files of up to 1 MB
    pixi run sweep-fetch --only 'swift|nustar'
    pixi run sweep-fetch --add https://example.org/a.fits mission/a.fits

They go to ``benchmarks_data/sweep``, or to ``TORCHFITS_SWEEP_DIR``. The repository has only
their addresses, sizes and hashes. A file that an archive has changed since fails, and is
not kept. ESO writes the time of the download into its files: they have ``-`` for a hash. Each server gets one request at a time.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlsplit

from benchmarks.corpus import REPO_ROOT, sha256_file
from scripts.fetch_corpus import download

LIST = Path(__file__).with_name("files.tsv")
#: Servers that refuse many requests in a row, and the seconds to wait after each.
PAUSES = {"zenodo.org": 1.5}


class Entry(NamedTuple):
    path: str
    bytes: int
    sha256: str
    url: str


def root() -> Path:
    chosen = os.environ.get("TORCHFITS_SWEEP_DIR")
    return Path(chosen).expanduser() if chosen else REPO_ROOT / "benchmarks_data/sweep"


def entries(path: Path = LIST) -> list[Entry]:
    found = []
    for line in path.read_text(encoding="utf-8").splitlines():
        name, size, digest, url = line.split("\t")
        found.append(Entry(name, int(size), digest, url))
    return found


def save(found: list[Entry], path: Path = LIST) -> None:
    lines = ["\t".join(map(str, entry)) + "\n" for entry in sorted(found)]
    path.write_text("".join(lines), encoding="utf-8")


def fetch(chosen: list[Entry], into: Path) -> list[str]:
    """What went wrong, for each file that is not there now."""
    servers: dict[str, list[Entry]] = {}
    for entry in chosen:
        file = into / entry.path
        if not file.is_file() or file.stat().st_size != entry.bytes:
            servers.setdefault(urlsplit(entry.url).netloc, []).append(entry)

    def from_one(server: str) -> list[str]:
        failed = []
        for entry in servers[server]:
            try:
                download(
                    entry.url,
                    into / entry.path,
                    expected=entry.bytes,
                    sha256=None if entry.sha256 == "-" else entry.sha256,
                )
            except Exception as error:  # noqa: BLE001 - the others may still work
                failed.append(f"{entry.path}: {type(error).__name__}: {error}")
            time.sleep(PAUSES.get(server, 0))
        return failed

    # Eight progress bars at once are of no use.
    with contextlib.redirect_stderr(io.StringIO()), ThreadPoolExecutor(8) as pool:
        return [line for lines in pool.map(from_one, servers) for line in lines]


def add(url: str, name: str, into: Path) -> Entry:
    """Fetch a file that is not in the list yet."""
    file = into / name
    if not file.is_file():
        with contextlib.redirect_stderr(io.StringIO()):
            download(url, file)
    return Entry(name, file.stat().st_size, sha256_file(file), url)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        "sweep-fetch", description="Fetch real files for the sweep."
    )
    parser.add_argument("--most", type=float, default=8, help="MB of a file (8)")
    parser.add_argument("--only", default="", help="regex for their paths")
    parser.add_argument("--list", action="store_true", help="show what would be there")
    parser.add_argument(
        "--add", nargs=2, metavar=("URL", "PATH"), help="put another file on the list"
    )
    args = parser.parse_args(argv)
    known = entries()
    if args.add:
        new = add(*args.add, root())
        save([entry for entry in known if entry.path != new.path] + [new])
        print(*new, sep="\t")
        return 0
    chosen = [
        entry
        for entry in known
        if entry.bytes <= args.most * 1e6 and re.search(args.only, entry.path)
    ]
    size = sum(entry.bytes for entry in chosen) / 1e9
    if args.list:
        for entry in chosen:
            print(*entry, sep="\t")
        return 0
    print(f"{len(chosen)} files, {size:.2f} GB, in {root()}")
    failed = fetch(chosen, root())
    print("".join(line + "\n" for line in failed), end="", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
