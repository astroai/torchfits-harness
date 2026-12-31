"""The command: see :mod:`benchmarks.sweep`."""

from __future__ import annotations

import argparse
import faulthandler
import json
import multiprocessing as mp
import sys
import tempfile
import time
import warnings
from collections import Counter
from collections.abc import Callable
from multiprocessing.pool import ThreadPool
from pathlib import Path
from typing import Any

from .times import READERS, Part, part_of, tasks_for, time_it
from .truth import Sweep, plain_copy

#: Lines of the output that tell of no fault: the times, and that a file was looked at.
NO_FAULT = ("time", "done")


def look_at(path: Path, deep: bool, send: Callable[[Any], None]) -> list[Part]:
    """Send the findings, and return what there is to time."""
    import torchfits
    from astropy.io import fits

    from .edits import look_at_edits
    from .parts import look_at_parts
    from .reads import look_at_hdu

    warnings.simplefilter("ignore")
    sweep = Sweep(path)
    parts: list[Part] = []
    with tempfile.TemporaryDirectory(prefix="sweep-") as folder:
        try:
            plain = plain_copy(path, folder)
            hdus = fits.open(
                plain,
                memmap=False,
                do_not_scale_image_data=True,
                disable_image_compression=True,
                ignore_missing_simple=True,
            )
            count = len(hdus)
            assert count > 0
        except Exception as error:  # noqa: BLE001
            try:
                with torchfits.open(str(path)) as file:
                    detail = f"torchfits finds {len(file)} HDUs"
            except Exception as own:  # noqa: BLE001
                detail = f"torchfits: {type(own).__name__}: {own}"
            sweep.say("astropy cannot open it", None, f"{error}; {detail}")
            send(sweep.found)
            return []
        with hdus:
            with sweep.trying("file refused", None):
                with torchfits.open(str(path)) as file:
                    if len(file) != count:
                        sweep.say("HDUs", None, f"{len(file)}, and astropy has {count}")
            for index, hdu in enumerate(hdus):
                with sweep.trying("check failed", index):
                    kind = look_at_hdu(sweep, path, plain, index, hdu)
                    parts.append(part_of(kind, hdu.header))
            send(sweep.found)
            if deep:
                # What was found is safe with the parent, if one of these crashes.
                sweep = Sweep(path)
                look_at_parts(sweep, path, hdus)
                send(sweep.found)
                sweep = Sweep(path)
                with sweep.trying("check failed"):
                    look_at_edits(sweep, path, plain, Path(folder))
                send(sweep.found)
    return parts if len(parts) == count else []


def work(path: str, deep: bool, with_times: bool, out: Any) -> None:
    # The parent tells of a crash. A core dump of each is of no use.
    faulthandler.disable()
    parts = look_at(Path(path), deep, out.send)
    for name in READERS if with_times and parts else ():
        for task in tasks_for(parts):
            out.send((task, name))
            try:
                out.send(time_it(Path(path), name, task, parts))
            except Exception as error:  # noqa: BLE001
                out.send(f"{type(error).__name__}: {error}")


def sweep_one(job: tuple[str, bool, bool, float]) -> list[dict[str, Any]]:
    """Look at a file in a process of its own."""
    path, deep, with_times, limit = job
    ours, theirs = mp.Pipe(duplex=False)
    process = mp.get_context("fork").Process(
        target=work, args=(path, deep, with_times, theirs)
    )
    process.start()
    theirs.close()
    line = {"file": path, "hdu": None}
    found: list[dict[str, Any]] = []
    times: dict[str, dict[str, Any]] = {}
    now, end = (), time.monotonic() + limit
    try:
        while True:
            if not ours.poll(max(0.0, end - time.monotonic())):
                process.kill()
                found.append(
                    {
                        **line,
                        "kind": " ".join(["no end", *now[1:]]),
                        "detail": f"{limit:g} s",
                    }
                )
                break
            got = ours.recv()
            if isinstance(got, list):
                found += got
            elif isinstance(got, tuple):
                now = got  # the task and the reader that come next
            else:
                times.setdefault(now[0], {})[now[1]] = got
    except EOFError:
        process.join()
        if process.exitcode:
            detail = f"exit code {process.exitcode}"
            found.append(
                {**line, "kind": " ".join(["crash", *now[1:]]), "detail": detail}
            )
    process.join()
    found.append({**line, "kind": "done", "detail": ""})
    if times:
        found.append({**line, "kind": "time", "detail": json.dumps(times)})
    return found


def files_in(paths: list[Path]) -> list[str]:
    found = []
    for path in paths:
        inside = (
            sorted(p for p in path.rglob("*") if p.is_file())
            if path.is_dir()
            else [path]
        )
        found += [str(p) for p in inside if p.suffix not in (".tsv", ".part", ".json")]
    return found


def compare(found: list[dict[str, Any]], old: list[dict[str, Any]]) -> int:
    """Show what is new and what is gone since another run, and count the new ones.

    Only files that both runs looked at count, wherever they were then.
    """

    def name(line: dict[str, Any]) -> str:
        return "/".join(Path(line["file"]).parts[-2:])

    both = set(map(name, found)) & set(map(name, old))
    now, then = (
        {
            (name(line), line["hdu"], line["kind"]): line["detail"]
            for line in reversed(lines)
            if name(line) in both and line["kind"] not in NO_FAULT
        }
        for lines in (found, old)
    )
    new = {key: now[key] for key in now if key not in then}
    gone = {key: then[key] for key in then if key not in now}
    for word, lines in (("new", new), ("gone", gone)):
        for (file, hdu, kind), detail in sorted(lines.items(), key=str):
            print(f"{word}: {file} {hdu} {kind}: {detail[:200]}")
    print(
        f"{len(both)} files in both: {len(new)} findings are new, {len(gone)} are gone"
    )
    return len(new)


def main() -> int:
    parser = argparse.ArgumentParser(
        "sweep", description="Look for faults of torchfits."
    )
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="files, or folders with them (what sweep-fetch has)",
    )
    parser.add_argument("-j", "--jobs", type=int, default=2)
    parser.add_argument("--out", type=Path, help="write each finding there, as JSON")
    parser.add_argument(
        "--against",
        type=Path,
        help="the --out of another run: exit 1 if there are new faults",
    )
    parser.add_argument("--deep", action="store_true", help="read parts, change copies")
    parser.add_argument("--times", action="store_true", help="also time each file")
    parser.add_argument("--limit", type=float, default=300, help="seconds for a file")
    args = parser.parse_args()

    import fitsio  # noqa: F401 - the processes for the files begin with these
    import pyarrow  # noqa: F401
    import torch
    import torchfits.table  # noqa: F401
    from astropy.io import fits  # noqa: F401

    from torchfits_harness import subject

    from .fetch import root

    torch.set_num_threads(1)
    files = files_in(args.paths or [root()])
    begin = time.monotonic()
    found: list[dict[str, Any]] = []
    with ThreadPool(args.jobs) as pool:
        jobs = [(path, args.deep, args.times, args.limit) for path in files]
        for lines in pool.imap(sweep_one, jobs):
            found += lines
    for line in found:
        if line["kind"] == "done":
            line["detail"] = subject()
    kinds = Counter(line["kind"] for line in found if line["kind"] not in NO_FAULT)
    print(f"{subject()}: {len(files)} files in {time.monotonic() - begin:.0f} s")
    for kind, count in kinds.most_common():
        print(f"{count:6d}  {kind}")
    if args.out:
        args.out.write_text("".join(json.dumps(line) + "\n" for line in found))
    if args.against:
        old = [json.loads(line) for line in args.against.read_text().splitlines()]
        return 1 if compare(found, old) else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
