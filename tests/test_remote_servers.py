"""The remote lane's local servers: Range, validators, throttling, faults.

Exercises ``benchmarks/remote/httpserver.py`` and ``proxy.py`` with the
standard library only, and MinIO when its binary is on PATH (the ``remote``
pixi environment). Nothing here imports torchfits.
"""

from __future__ import annotations

import http.client
import os
import socket
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.remote.httpserver import Fault, RemoteHTTPServer, ctl  # noqa: E402
from benchmarks.remote.netsim import NetProfile, TokenBucket  # noqa: E402
from benchmarks.remote.proxy import ThrottleProxy, proxy_ctl  # noqa: E402

pytestmark = pytest.mark.independent

BODY = bytes(range(256)) * 4096  # 1 MiB


def _open(url: str, headers: dict[str, str] | None = None):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return opener.open(urllib.request.Request(url, headers=headers or {}), timeout=10)


@pytest.fixture
def server(tmp_path: Path):
    (tmp_path / "f.bin").write_bytes(BODY)
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "a.fits").write_bytes(b"x" * 10)
    srv = RemoteHTTPServer(tmp_path).start()
    yield srv
    srv.stop()


def test_full_get_carries_validators_and_is_counted(server: RemoteHTTPServer) -> None:
    with _open(server.url + "/f.bin") as r:
        assert r.status == 200
        assert r.read() == BODY
        assert r.headers["Accept-Ranges"] == "bytes"
        assert r.headers["ETag"] and r.headers["Last-Modified"]
    s = ctl(server.url, "stats")
    assert s["get"] == 1 and s["bytes_sent"] == len(BODY)
    assert s["objects_fetched"] == 1 and s["range_requests"] == 0


@pytest.mark.parametrize(
    ("spec", "start", "end"),
    [
        ("bytes=10-19", 10, 19),
        ("bytes=1048000-", 1048000, len(BODY) - 1),
        ("bytes=-100", len(BODY) - 100, len(BODY) - 1),
    ],
)
def test_range_forms(server: RemoteHTTPServer, spec: str, start: int, end: int) -> None:
    with _open(server.url + "/f.bin", {"Range": spec}) as r:
        assert r.status == 206
        assert r.headers["Content-Range"] == f"bytes {start}-{end}/{len(BODY)}"
        assert r.read() == BODY[start : end + 1]
    assert ctl(server.url, "stats")["range_requests"] == 1


def test_unsatisfiable_range_is_416(server: RemoteHTTPServer) -> None:
    with pytest.raises(urllib.error.HTTPError) as ei:
        _open(server.url + "/f.bin", {"Range": f"bytes={len(BODY)}-"})
    assert ei.value.code == 416
    assert ei.value.headers["Content-Range"] == f"bytes */{len(BODY)}"


def test_conditional_requests(server: RemoteHTTPServer) -> None:
    with _open(server.url + "/f.bin") as r:
        etag, lm = r.headers["ETag"], r.headers["Last-Modified"]
        r.read()
    with pytest.raises(urllib.error.HTTPError) as ei:
        _open(server.url + "/f.bin", {"If-None-Match": etag})
    assert ei.value.code == 304
    with pytest.raises(urllib.error.HTTPError) as ei:
        _open(server.url + "/f.bin", {"If-Modified-Since": lm})
    assert ei.value.code == 304
    # If-Range with a matching validator honours the range; a stale one
    # gets the whole (new) body.
    with _open(server.url + "/f.bin", {"Range": "bytes=0-9", "If-Range": etag}) as r:
        assert r.status == 206
    with _open(
        server.url + "/f.bin", {"Range": "bytes=0-9", "If-Range": '"stale"'}
    ) as r:
        assert r.status == 200 and len(r.read()) == len(BODY)


def test_directory_index_and_head_and_404(server: RemoteHTTPServer) -> None:
    with _open(server.url + "/d/") as r:
        assert b'href="a.fits"' in r.read()
    with _open(server.url + "/d") as r:  # redirected to the slash form
        assert r.url.endswith("/d/")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(server.url + "/f.bin", method="HEAD")
    with opener.open(req, timeout=10) as r:
        assert r.headers["Content-Length"] == str(len(BODY)) and r.read() == b""
    with pytest.raises(urllib.error.HTTPError) as ei:
        _open(server.url + "/nope.fits")
    assert ei.value.code == 404
    with pytest.raises(urllib.error.HTTPError):
        _open(server.url + "/../../etc/passwd")


def test_status_fault_fires_n_times_with_retry_after(server: RemoteHTTPServer) -> None:
    ctl(
        server.url,
        "faults",
        [
            {
                "kind": "status",
                "path": "f.bin",
                "status": 429,
                "retry_after": 1,
                "times": 2,
            }
        ],
    )
    for _ in range(2):
        with pytest.raises(urllib.error.HTTPError) as ei:
            _open(server.url + "/f.bin")
        assert ei.value.code == 429 and ei.value.headers["Retry-After"] == "1"
    with _open(server.url + "/f.bin") as r:
        assert r.status == 200
    assert ctl(server.url, "stats")["faults_fired"] == 2


def _raw_get(server: RemoteHTTPServer) -> tuple[int, bytes, BaseException | None]:
    host, port = server.server_address[:2]
    conn = http.client.HTTPConnection(host, port, timeout=10)
    conn.request("GET", "/f.bin")
    r = conn.getresponse()
    try:
        return int(r.headers["Content-Length"]), r.read(), None
    except (http.client.IncompleteRead, ConnectionError) as exc:
        return int(r.headers["Content-Length"]), b"", exc
    finally:
        conn.close()


@pytest.mark.parametrize("kind", ["truncate", "reset"])
def test_truncate_and_reset_break_the_body(server: RemoteHTTPServer, kind: str) -> None:
    ctl(server.url, "faults", [{"kind": kind, "after_bytes": 4096}])
    length, _body, exc = _raw_get(server)
    assert length == len(BODY)
    assert exc is not None  # IncompleteRead or ConnectionResetError
    assert ctl(server.url, "stats")["bytes_sent"] == 4096


def test_ignore_range_fault_and_fault_parsing(server: RemoteHTTPServer) -> None:
    f = Fault.parse("ignore_range:f\\.bin:on=range,times=-1")
    assert (f.kind, f.on, f.times) == ("ignore_range", "range", -1)
    ctl(server.url, "faults", [{"kind": "ignore_range", "on": "range", "times": -1}])
    with _open(server.url + "/f.bin", {"Range": "bytes=0-9"}) as r:
        assert r.status == 200 and len(r.read()) == len(BODY)
    ctl(server.url, "faults", None, method="DELETE")
    with pytest.raises(ValueError):
        Fault.parse("melt:x")


def test_latency_and_bandwidth_profile(server: RemoteHTTPServer) -> None:
    ctl(server.url, "config", {"latency_ms": 50, "bandwidth_mbps": 10})
    t0 = time.perf_counter()
    with _open(server.url + "/f.bin") as r:
        r.read()
    dt = time.perf_counter() - t0
    # 1 MiB at 10 MB/s ~ 0.1 s, plus 50 ms latency (minus the burst).
    assert 0.12 < dt < 2.0, dt
    assert NetProfile.parse("wan").latency_ms == 20.0
    assert NetProfile.parse("wan,bandwidth_mbps=5").bandwidth_mbps == 5.0


def test_token_bucket_shares_the_rate() -> None:
    b = TokenBucket(1e6)  # 1 MB/s
    waits = [b.reserve(100_000) for _ in range(5)]
    assert waits[-1] > waits[0]
    assert TokenBucket(0).reserve(10**9) == 0.0


def test_proxy_throttles_and_counts(server: RemoteHTTPServer) -> None:
    host, port = server.server_address[:2]
    proxy = ThrottleProxy(
        (host, port), profile=NetProfile(latency_ms=40, bandwidth_mbps=20)
    ).start()
    t0 = time.perf_counter()
    with _open(proxy.url + "/f.bin") as r:
        assert r.read() == BODY
    dt = time.perf_counter() - t0
    assert dt > 0.04, dt
    s = proxy_ctl(proxy.ctl_url, "stats")
    assert s["bytes_down"] >= len(BODY) and s["connections"] == 1
    proxy_ctl(proxy.ctl_url, "reset", {})
    assert proxy_ctl(proxy.ctl_url, "stats")["bytes_down"] == 0
    proxy_ctl(proxy.ctl_url, "faults", {"reset_after_bytes": 2048, "reset_times": 1})
    with pytest.raises(
        (
            http.client.IncompleteRead,
            ConnectionError,
            urllib.error.URLError,
            socket.error,
        )
    ):
        with _open(proxy.url + "/f.bin") as r:
            r.read()


@pytest.mark.skipif(
    __import__("shutil").which("minio") is None or os.environ.get("TFH_SKIP_MINIO"),
    reason="minio not installed (pixi run -e remote ...)",
)
def test_minio_stack_serves_the_bucket_through_the_proxy(tmp_path: Path) -> None:
    pytest.importorskip("s3fs")
    from benchmarks.remote.minio import s3fs_filesystem
    from benchmarks.remote.servers import RemoteStack

    data = tmp_path / "data"
    data.mkdir()
    (data / "f.bin").write_bytes(BODY)
    with RemoteStack(data, profile="lan") as st:
        fs = s3fs_filesystem(st.env["TFH_REMOTE_S3_ENDPOINT"])
        assert fs.cat_file(f"{st.env['TFH_REMOTE_S3_BUCKET']}/f.bin") == BODY
        s = proxy_ctl(st.env["TFH_REMOTE_S3_CTL"], "stats")
        assert s["bytes_down"] >= len(BODY)
        with _open(st.env["TFH_REMOTE_HTTP"] + "/f.bin") as r:
            assert r.read() == BODY
