#!/usr/bin/env python3
"""Start the remote-lane stack: throttled HTTP server, MinIO, throttling proxy.

``pixi run remote-servers`` builds the dataset tier, starts

- the HTTP server over the dataset directory with the network profile,
- MinIO (when installed) with a bucket holding the same files, and
- the throttling proxy in front of MinIO with the same profile,

prints the endpoints as ``export`` lines (paste them into another shell to
point any client at the stack) and waits for Ctrl-C. ``RemoteStack`` is the
same thing as a context manager for ``bench-remote`` and the tests.

Environment it exports (all prefixed ``TFH_REMOTE_``): ``DATA`` (local copy),
``HTTP`` (base URL), ``S3_ENDPOINT`` (throttled), ``S3_DIRECT`` (MinIO
itself), ``S3_CTL`` (proxy control), ``S3_BUCKET``, ``PROFILE``, plus the
standard AWS/rclone/obstore variables from ``minio.client_env``.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from benchmarks.remote import datasets
from benchmarks.remote.minio import MinioServer, client_env, fill_bucket, minio_binary
from benchmarks.remote.netsim import NetProfile

ROOT = Path(__file__).resolve().parents[2]
BUCKET = "tfh-bench"


def _spawn(args: list[str]) -> tuple[subprocess.Popen[str], list[str]]:
    proc = subprocess.Popen(
        [sys.executable, "-m", *args],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=None,
        text=True,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
    )
    assert proc.stdout is not None
    line = proc.stdout.readline().strip()
    if not line.startswith("READY "):
        proc.kill()
        raise RuntimeError(f"{args[0]} did not start: {line!r}")
    # Drain further output so the child never blocks on a full pipe.
    threading.Thread(target=proc.stdout.read, daemon=True).start()
    return proc, line.split()[1:]


class RemoteStack:
    def __init__(
        self,
        data_dir: Path,
        *,
        profile: str = "wan",
        s3: bool = True,
        faults: list[str] | None = None,
    ) -> None:
        self.data_dir = Path(data_dir).resolve()
        self.profile = NetProfile.parse(profile)
        self.profile_spec = profile
        self.want_s3 = s3
        self.faults = faults or []
        self.procs: list[subprocess.Popen[str]] = []
        self.minio: MinioServer | None = None
        self.env: dict[str, str] = {}
        self.s3_skip_reason = ""

    def __enter__(self) -> "RemoteStack":
        try:
            return self.start()
        except BaseException:
            self.stop()
            raise

    def __exit__(self, *exc: Any) -> None:
        self.stop()

    def start(self) -> "RemoteStack":
        prof = f"latency_ms={self.profile.latency_ms},bandwidth_mbps={self.profile.bandwidth_mbps}"
        args = [
            "benchmarks.remote.httpserver",
            "--root",
            str(self.data_dir),
            "--profile",
            prof,
        ]
        for f in self.faults:
            args += ["--fault", f]
        proc, (http_url,) = _spawn(args)
        self.procs.append(proc)
        self.env.update(
            TFH_REMOTE_DATA=str(self.data_dir),
            TFH_REMOTE_HTTP=http_url,
            TFH_REMOTE_PROFILE=self.profile_spec,
        )
        if not self.want_s3:
            self.s3_skip_reason = "S3 disabled (--no-s3)"
        elif minio_binary() is None:
            self.s3_skip_reason = "minio not installed (use the remote pixi env)"
        else:
            self.minio = MinioServer(
                self.data_dir.parent / f".minio-{self.data_dir.name}"
            )
            self.minio.start()
            fill_bucket(self.minio.endpoint, BUCKET, self.data_dir)
            proc, (s3_url, ctl_url) = _spawn(
                [
                    "benchmarks.remote.proxy",
                    "--upstream",
                    f"127.0.0.1:{self.minio.port}",
                    "--profile",
                    prof,
                ]
            )
            self.procs.append(proc)
            self.env.update(client_env(s3_url))
            self.env.update(
                TFH_REMOTE_S3_ENDPOINT=s3_url,
                TFH_REMOTE_S3_DIRECT=self.minio.endpoint,
                TFH_REMOTE_S3_CTL=ctl_url,
                TFH_REMOTE_S3_BUCKET=BUCKET,
            )
        if self.s3_skip_reason:
            self.env["TFH_REMOTE_S3_SKIP"] = self.s3_skip_reason
        return self

    def stop(self) -> None:
        for p in self.procs:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(5)
                except subprocess.TimeoutExpired:
                    p.kill()
        self.procs = []
        if self.minio is not None:
            self.minio.stop()
            self.minio = None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--tier", default="ci", choices=sorted(datasets.TIERS))
    p.add_argument("--data-dir", type=Path, default=Path("benchmarks_data/remote"))
    p.add_argument(
        "--profile",
        default="wan",
        help="lan|wan|slow or latency_ms=..,bandwidth_mbps=..",
    )
    p.add_argument("--no-s3", action="store_true")
    p.add_argument(
        "--fault", action="append", default=[], help="HTTP fault, see httpserver"
    )
    args = p.parse_args(argv)
    data = args.data_dir / args.tier
    datasets.build(data, args.tier)
    with RemoteStack(
        data, profile=args.profile, s3=not args.no_s3, faults=args.fault
    ) as st:
        for k, v in sorted(st.env.items()):
            print(f"export {k}={shlex.quote(v)}")
        print(
            f"# HTTP {st.env['TFH_REMOTE_HTTP']}/  (control: /__ctl/stats)", flush=True
        )
        if st.s3_skip_reason:
            print(f"# S3 skipped: {st.s3_skip_reason}", flush=True)
        else:
            print(
                f"# S3 s3://{BUCKET}/ via {st.env['TFH_REMOTE_S3_ENDPOINT']} "
                f"(control: {st.env['TFH_REMOTE_S3_CTL']}/stats)",
                flush=True,
            )
        print("# Ctrl-C stops the servers", flush=True)
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
