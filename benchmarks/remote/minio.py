"""A local MinIO server (conda-forge ``minio-server``) for the S3 arms.

MinIO is a test server for the harness (the ``remote`` pixi environment),
never a torchfits dependency. ``MinioServer`` starts ``minio server`` on a
free port with throwaway credentials, waits for its health endpoint, and
``fill_bucket`` uploads a directory tree straight to it (not through the
throttling proxy). ``client_env`` gives the environment every S3 client in the
lane reads (awscli, s5cmd, rclone, s3fs/fsspec, obstore, and torchfits once it
has an object-store source).
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

ACCESS_KEY = "tfhbench"
SECRET_KEY = "tfhbench-secret-0123"  # throwaway, local-only
REGION = "us-east-1"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def minio_binary() -> str | None:
    return shutil.which("minio")


class MinioServer:
    def __init__(self, data_dir: Path | None = None, port: int = 0) -> None:
        self.data_dir = Path(data_dir or tempfile.mkdtemp(prefix="tfh_minio_"))
        self.port = port or free_port()
        self.proc: subprocess.Popen[bytes] | None = None

    @property
    def endpoint(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self, timeout: float = 60.0) -> "MinioServer":
        exe = minio_binary()
        if exe is None:
            raise RuntimeError(
                "minio not found: run in the remote env (pixi run -e remote ...)"
            )
        env = {
            **os.environ,
            "MINIO_ROOT_USER": ACCESS_KEY,
            "MINIO_ROOT_PASSWORD": SECRET_KEY,
            "MINIO_BROWSER": "off",
            "MINIO_UPDATE": "off",
            "MINIO_CI_CD": "1",
        }
        self.data_dir.mkdir(parents=True, exist_ok=True)
        log = open(self.data_dir.parent / f"{self.data_dir.name}.log", "wb")
        self.proc = subprocess.Popen(
            [
                exe,
                "server",
                str(self.data_dir),
                "--address",
                f"127.0.0.1:{self.port}",
                "--console-address",
                f"127.0.0.1:{free_port()}",
                "--quiet",
            ],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"minio exited ({self.proc.returncode}); see {log.name}"
                )
            try:
                with opener.open(f"{self.endpoint}/minio/health/live", timeout=2) as r:
                    if r.status == 200:
                        return self
            except OSError:
                time.sleep(0.2)
        self.stop()
        raise RuntimeError("minio did not become healthy")

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None


def client_env(endpoint: str) -> dict[str, str]:
    """Environment for every S3 client in the lane, pointed at *endpoint*."""
    return {
        "AWS_ACCESS_KEY_ID": ACCESS_KEY,
        "AWS_SECRET_ACCESS_KEY": SECRET_KEY,
        "AWS_DEFAULT_REGION": REGION,
        "AWS_REGION": REGION,
        # awscli v2, boto/s3fs (>= botocore 1.31), s5cmd
        "AWS_ENDPOINT_URL": endpoint,
        "AWS_ENDPOINT_URL_S3": endpoint,
        "S3_ENDPOINT_URL": endpoint,
        # obstore / object_store
        "AWS_ENDPOINT": endpoint,
        "AWS_ALLOW_HTTP": "true",
        "AWS_EC2_METADATA_DISABLED": "true",
        "AWS_CONFIG_FILE": os.devnull,
        "AWS_SHARED_CREDENTIALS_FILE": os.devnull,
        # rclone remote "tfhs3:" from the environment
        "RCLONE_CONFIG_TFHS3_TYPE": "s3",
        "RCLONE_CONFIG_TFHS3_PROVIDER": "Minio",
        "RCLONE_CONFIG_TFHS3_ENDPOINT": endpoint,
        "RCLONE_CONFIG_TFHS3_ACCESS_KEY_ID": ACCESS_KEY,
        "RCLONE_CONFIG_TFHS3_SECRET_ACCESS_KEY": SECRET_KEY,
        "RCLONE_CONFIG_TFHS3_REGION": REGION,
    }


def s3fs_filesystem(endpoint: str):  # type: ignore[no-untyped-def]
    import s3fs

    return s3fs.S3FileSystem(
        key=ACCESS_KEY,
        secret=SECRET_KEY,
        client_kwargs={"endpoint_url": endpoint, "region_name": REGION},
        skip_instance_cache=True,
        use_listings_cache=False,
    )


def fill_bucket(endpoint: str, bucket: str, src: Path) -> int:
    """Create *bucket* and upload every file under *src* (keys relative to it)."""
    fs = s3fs_filesystem(endpoint)
    if not fs.exists(bucket):
        fs.mkdir(bucket)
    n = 0
    for p in sorted(src.rglob("*")):
        if p.is_file():
            fs.put_file(str(p), f"{bucket}/{p.relative_to(src).as_posix()}")
            n += 1
    return n
