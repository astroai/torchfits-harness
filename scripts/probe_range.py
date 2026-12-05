"""Why does a cold partial read of a large public S3 HDU lose to a full download?

The remote case pub_read_cold reads HDU 1 (4420 x 4224 float32, 75 MB) of a
224 MB public HST file on S3. In the 1.4.0rc4 (rc4r8) CANFAR remote lane,
``torchfits.read(url, hdu=1)`` took 3.87 s, which fetches the headers and
then only that HDU's bytes by ranged GETs. Downloading the whole file with
an S3 tool and reading it with fitsio took 3.48 s. The range cache
splits a span into 8 MiB GETs, eight at a time
(``TORCHFITS_HTTP_RANGE_WORKERS``), so 75 MB takes two rounds of
single-stream transfers.

Each call runs in a fresh process with fresh torchfits and range caches.
It is timed in-process around the read, so interpreter start-up is not
counted. Arms:

- ``read W:C``: ``torchfits.read(url, hdu)`` with W range workers and C MiB
  GETs (``range_cache.CHUNK_BYTES`` set before the read);
- ``stage``: ``torchfits.stage([url])`` of the whole object, then a local read.

The arms are interleaved, ``--repeats`` passes. Output: one JSON line per call.

    python scripts/probe_range.py --out probe.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

DEFAULT_URL = "s3://stpubdata/hst/public/j8pu/j8pu0y010/j8pu0y010_drc.fits"
DEFAULT_SETTINGS = "8:8,16:4,32:4,32:2,64:2,64:1"

CHILD = r"""
import json, os, sys, time
url, hdu, mode, workers, chunk_mib, scratch = sys.argv[1:7]
os.environ["AWS_SKIP_SIGNATURE"] = "true"
os.environ.setdefault("AWS_REGION", "us-east-1")
import torchfits
from torchfits._io_engine import range_cache
if mode == "read" and chunk_mib != "-":
    range_cache.CHUNK_BYTES = int(float(chunk_mib) * 1024 * 1024)
t0 = time.perf_counter()
if mode == "read":
    x = torchfits.read(url, hdu=int(hdu))
else:
    staged = torchfits.stage([url], to=os.path.join(scratch, "staged"))
    p = staged[0] if isinstance(staged, (list, tuple)) else staged
    x = torchfits.read(str(p), hdu=int(hdu))
seconds = time.perf_counter() - t0
print(json.dumps({"seconds": seconds, "shape": list(x.shape), "dtype": str(x.dtype)}))
"""


def one(python: str, url: str, hdu: int, mode: str, workers: str, chunk: str) -> dict:
    with tempfile.TemporaryDirectory(prefix="probe_range_") as scratch:
        env = {
            **os.environ,
            "TORCHFITS_CACHE_DIR": os.path.join(scratch, "cache"),
            "TORCHFITS_RANGE_CACHE": os.path.join(scratch, "ranges"),
        }
        if workers != "-":
            env["TORCHFITS_HTTP_RANGE_WORKERS"] = workers
        t0 = time.perf_counter()
        done = subprocess.run(
            [python, "-c", CHILD, url, str(hdu), mode, workers, chunk, scratch],
            env=env,
            capture_output=True,
            text=True,
        )
        wall = time.perf_counter() - t0
    if done.returncode != 0:
        return {"error": done.stderr.strip()[-800:], "wall_s": wall}
    out = json.loads(done.stdout.strip().splitlines()[-1])
    out["wall_s"] = wall
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--url", default=DEFAULT_URL)
    p.add_argument("--hdu", type=int, default=1)
    p.add_argument(
        "--settings",
        default=DEFAULT_SETTINGS,
        help="WORKERS:CHUNK_MiB pairs for the read arm, comma-separated",
    )
    p.add_argument("--no-stage", action="store_true", help="skip the stage arm")
    p.add_argument("--repeats", type=int, default=4)
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    arms = [("read", *s.split(":")) for s in args.settings.split(",") if s]
    if not args.no_stage:
        arms.append(("stage", "-", "-"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps({"url": args.url, "hdu": args.hdu, "arms": arms}) + "\n")
        for r in range(args.repeats):
            # Rotate the order each pass so no arm always runs first.
            k = r % len(arms)
            for mode, workers, chunk in arms[k:] + arms[:k]:
                res = one(args.python, args.url, args.hdu, mode, workers, chunk)
                row = {
                    "repeat": r,
                    "mode": mode,
                    "workers": workers,
                    "chunk_mib": chunk,
                    **res,
                }
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                label = f"{mode} {workers}:{chunk}"
                print(
                    f"{r} {label:12s} {res.get('seconds', float('nan')):7.3f} s  {res.get('error', '')[:120]}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
