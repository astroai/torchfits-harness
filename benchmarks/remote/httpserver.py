#!/usr/bin/env python3
"""Throttled HTTP/1.1 file server for the remote lane.

Serves a directory with what archive and object-store front ends offer:
``Range`` (``bytes=a-b``, ``a-``, ``-n``; 206/416), ``ETag`` and
``Last-Modified`` validators, ``If-Range`` / ``If-None-Match`` /
``If-Modified-Since``, ``HEAD``, keep-alive, and an HTML index for
directories (fsspec and rclone list through it). On top of that:

- a network profile (``--profile wan`` or ``latency_ms=..,bandwidth_mbps=..``):
  the latency is added before every response, the bandwidth cap is one token
  bucket shared by all connections;
- fault injection (``--fault``): ``status`` (5xx/429, optional
  ``Retry-After``), ``truncate`` (close after N body bytes, Content-Length
  promises more), ``reset`` (TCP RST after N bytes), ``stall`` (sleep before
  the body), ``ignore_range`` (answer a Range request with 200 and the whole
  file); each rule matches a path regex, optionally only range or only full
  requests, and fires ``times`` times (-1: always);
- counters: requests by method, Range requests, body bytes sent, per-path
  GETs and bytes, statuses, faults fired.

Control endpoints (never counted): ``GET /__ctl/stats``, ``POST
/__ctl/reset``, ``GET|POST /__ctl/config`` (JSON profile), ``POST
/__ctl/faults`` (JSON list, replaces the rules), ``DELETE /__ctl/faults``.

Run standalone::

    python -m benchmarks.remote.httpserver --root DIR --profile wan \
        --fault status:big.fits:status=503,times=2
"""

from __future__ import annotations

import argparse
import email.utils
import html
import json
import os
import re
import socket
import struct
import sys
import threading
import time
import urllib.parse
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from benchmarks.remote.netsim import NetProfile, TokenBucket

CHUNK = 64 * 1024
CTL = "/__ctl/"
FAULT_KINDS = ("status", "truncate", "reset", "stall", "ignore_range")


@dataclass
class Fault:
    kind: str
    path: str = ".*"  # regex searched in the URL path
    on: str = "any"  # any | range | full
    times: int = 1  # -1: always
    status: int = 503
    retry_after: float | None = None
    after_bytes: int = 0
    stall_s: float = 0.0
    fired: int = 0

    def __post_init__(self) -> None:
        if self.kind not in FAULT_KINDS:
            raise ValueError(f"fault kind {self.kind!r} not in {FAULT_KINDS}")
        if self.on not in ("any", "range", "full"):
            raise ValueError(f"fault 'on' must be any|range|full, not {self.on!r}")

    @classmethod
    def parse(cls, spec: str) -> "Fault":
        """``kind[:path_regex[:k=v,k=v]]``, e.g. ``truncate:big:after_bytes=4096``."""
        parts = spec.split(":", 2)
        kw: dict[str, Any] = {"kind": parts[0]}
        if len(parts) > 1 and parts[1]:
            kw["path"] = parts[1]
        if len(parts) > 2:
            for item in parts[2].split(","):
                k, v = item.split("=", 1)
                if k in ("times", "status", "after_bytes"):
                    kw[k] = int(v)
                elif k in ("retry_after", "stall_s"):
                    kw[k] = float(v)
                elif k == "on":
                    kw[k] = v
                else:
                    raise ValueError(f"unknown fault option {k!r}")
        return cls(**kw)

    def matches(self, path: str, is_range: bool) -> bool:
        if self.times >= 0 and self.fired >= self.times:
            return False
        if self.on == "range" and not is_range:
            return False
        if self.on == "full" and is_range:
            return False
        return re.search(self.path, path) is not None


@dataclass
class Stats:
    requests: int = 0
    get: int = 0
    head: int = 0
    range_requests: int = 0
    bytes_sent: int = 0
    not_modified: int = 0
    faults_fired: int = 0
    status: dict[str, int] = field(default_factory=dict)
    paths: dict[str, dict[str, int]] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["objects_fetched"] = sum(1 for p in self.paths.values() if p["bytes"] > 0)
        return d


class RemoteState:
    """Shared mutable state of one server: profile, bucket, faults, stats."""

    def __init__(self, root: Path, profile: NetProfile, faults: list[Fault]) -> None:
        self.root = root.resolve()
        self.lock = threading.Lock()
        self.profile = profile
        self.bucket = TokenBucket(profile.bandwidth_mbps * 1e6)
        self.faults = faults
        self.stats = Stats()

    def configure(self, **cfg: float) -> None:
        with self.lock:
            for k in ("latency_ms", "bandwidth_mbps"):
                if k in cfg:
                    setattr(self.profile, k, float(cfg[k]))
        self.bucket.set_rate(self.profile.bandwidth_mbps * 1e6)

    def pick_fault(self, path: str, is_range: bool) -> Fault | None:
        with self.lock:
            for f in self.faults:
                if f.matches(path, is_range):
                    f.fired += 1
                    self.stats.faults_fired += 1
                    return f
        return None

    def count(self, method: str, path: str, status: int, is_range: bool) -> None:
        with self.lock:
            s = self.stats
            s.requests += 1
            if method == "GET":
                s.get += 1
            elif method == "HEAD":
                s.head += 1
            if is_range:
                s.range_requests += 1
            s.status[str(status)] = s.status.get(str(status), 0) + 1
            if status == 304:
                s.not_modified += 1
            p = s.paths.setdefault(path, {"gets": 0, "bytes": 0})
            if method == "GET":
                p["gets"] += 1

    def sent(self, path: str, n: int) -> None:
        with self.lock:
            self.stats.bytes_sent += n
            self.stats.paths.setdefault(path, {"gets": 0, "bytes": 0})["bytes"] += n


def _parse_range(spec: str, size: int) -> tuple[int, int] | None | str:
    """One ``bytes=`` range -> (start, end_inclusive); None: ignore; 'bad': 416."""
    if not spec.startswith("bytes="):
        return None
    ranges = spec[6:].split(",")
    if len(ranges) != 1:
        return None  # multi-range: answer with the whole body (RFC 9110 allows)
    a, _, b = ranges[0].strip().partition("-")
    try:
        if a == "":
            n = int(b)
            if n <= 0:
                return "bad"
            return max(0, size - n), size - 1
        start = int(a)
        end = int(b) if b else size - 1
    except ValueError:
        return None
    if start >= size or end < start:
        return "bad"
    return start, min(end, size - 1)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "torchfits-harness-remote/1"
    state: RemoteState  # set on the subclass made per server

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        if os.environ.get("TFH_REMOTE_HTTP_LOG"):
            sys.stderr.write("[http] " + (format % args) + "\n")

    # -- control -----------------------------------------------------------

    def _json(self, obj: Any, status: int = 200) -> None:
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _control(self, method: str) -> None:
        st = self.state
        name = self.path[len(CTL) :].split("?", 1)[0]
        n = int(self.headers.get("Content-Length") or 0)
        payload = json.loads(self.rfile.read(n) or b"null") if n else None
        if name == "stats" and method == "GET":
            with st.lock:
                self._json(st.stats.as_dict())
        elif name == "reset" and method == "POST":
            with st.lock:
                st.stats = Stats()
            self._json({"ok": True})
        elif name == "config":
            if method == "POST" and isinstance(payload, dict):
                st.configure(**payload)
            self._json(st.profile.as_dict())
        elif name == "faults":
            if method == "POST":
                faults = [Fault(**f) for f in (payload or [])]
                with st.lock:
                    st.faults = faults
            elif method == "DELETE":
                with st.lock:
                    st.faults = []
            with st.lock:
                self._json([asdict(f) for f in st.faults])
        else:
            self._json({"error": f"unknown control {name!r}"}, 404)

    # -- files ---------------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802
        if self.path.startswith(CTL):
            return self._control("GET")
        self._serve(head=False)

    def do_HEAD(self) -> None:  # noqa: N802
        self._serve(head=True)

    def do_POST(self) -> None:  # noqa: N802
        if self.path.startswith(CTL):
            return self._control("POST")
        self.send_error(405)

    def do_DELETE(self) -> None:  # noqa: N802
        if self.path.startswith(CTL):
            return self._control("DELETE")
        self.send_error(405)

    def _local(self, upath: str) -> Path | None:
        rel = urllib.parse.unquote(upath.split("?", 1)[0]).lstrip("/")
        p = (self.state.root / rel).resolve()
        if p != self.state.root and not p.is_relative_to(self.state.root):
            return None
        return p

    def _finish_empty(self, status: int, method: str, upath: str, **hdrs: str) -> None:
        self.state.count(method, upath, status, False)
        self.send_response(status)
        for k, v in hdrs.items():
            self.send_header(k.replace("_", "-"), v)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _index(self, d: Path, upath: str, head: bool) -> None:
        if not upath.endswith("/"):
            # As Apache/nginx do, so relative links resolve inside the directory.
            return self._finish_empty(301, self.command, upath, Location=upath + "/")
        items = sorted(p for p in d.iterdir() if not p.name.startswith("."))
        links = "".join(
            f'<a href="{urllib.parse.quote(p.name) + ("/" if p.is_dir() else "")}">'
            f"{html.escape(p.name)}</a>\n"
            for p in items
        )
        body = f"<html><body>\n{links}</body></html>\n".encode()
        self.state.count(self.command, upath, 200, False)
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if not head:
            self.wfile.write(body)

    def _serve(self, head: bool) -> None:
        st = self.state
        method = "HEAD" if head else "GET"
        upath = self.path.split("?", 1)[0]
        if st.profile.latency_ms > 0:
            time.sleep(st.profile.latency_ms / 1000.0)
        p = self._local(upath)
        if p is None or not p.exists():
            return self._finish_empty(404, method, upath)
        if p.is_dir():
            return self._index(p, upath, head)
        stat = p.stat()
        size = stat.st_size
        etag = f'"{size:x}-{stat.st_mtime_ns:x}"'
        last_mod = email.utils.formatdate(stat.st_mtime, usegmt=True)
        validators = {"ETag": etag, "Last_Modified": last_mod}

        inm = self.headers.get("If-None-Match")
        if inm and (inm.strip() == "*" or etag in [t.strip() for t in inm.split(",")]):
            return self._finish_empty(304, method, upath, **validators)
        ims = self.headers.get("If-Modified-Since")
        if ims and not inm:
            try:
                since = email.utils.parsedate_to_datetime(ims).timestamp()
                if int(stat.st_mtime) <= int(since):
                    return self._finish_empty(304, method, upath, **validators)
            except (TypeError, ValueError):
                pass

        rng_hdr = self.headers.get("Range")
        rng = _parse_range(rng_hdr, size) if rng_hdr else None
        if rng is not None:
            if_range = self.headers.get("If-Range")
            if if_range and if_range.strip() not in (etag, last_mod):
                rng = None  # validator changed: send the whole new body
        is_range = rng is not None
        fault = st.pick_fault(upath, is_range) if not head else None
        if fault is not None and fault.kind == "status":
            extra = {}
            if fault.retry_after is not None:
                extra["Retry_After"] = f"{fault.retry_after:g}"
            return self._finish_empty(fault.status, method, upath, **extra)
        if fault is not None and fault.kind == "ignore_range":
            rng, is_range = None, False
        if rng == "bad":
            return self._finish_empty(
                416, method, upath, Content_Range=f"bytes */{size}"
            )
        if isinstance(rng, tuple):
            start, end = rng
            status = 206
        else:
            start, end = 0, size - 1
            status = 200
        length = end - start + 1 if size else 0
        st.count(method, upath, status, is_range)
        self.send_response(status)
        self.send_header("Content-Type", "application/fits")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("ETag", etag)
        self.send_header("Last-Modified", last_mod)
        self.send_header("Content-Length", str(length))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if head or length == 0:
            return
        if fault is not None and fault.kind == "stall":
            time.sleep(fault.stall_s)
        limit = length
        if fault is not None and fault.kind in ("truncate", "reset"):
            limit = min(length, max(0, fault.after_bytes))
        sent = 0
        with p.open("rb") as fh:
            fh.seek(start)
            while sent < limit:
                buf = fh.read(min(CHUNK, limit - sent))
                if not buf:
                    break
                st.bucket.take(len(buf))
                try:
                    self.wfile.write(buf)
                except (BrokenPipeError, ConnectionResetError):
                    st.sent(upath, sent)
                    self.close_connection = True
                    return
                sent += len(buf)
        st.sent(upath, sent)
        if limit < length:
            self.close_connection = True
            if fault is not None and fault.kind == "reset":
                # SO_LINGER(on, 0): close() sends RST instead of FIN.
                self.connection.setsockopt(
                    socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
                )
            else:
                self.wfile.flush()
                try:
                    self.connection.shutdown(socket.SHUT_WR)
                except OSError:
                    pass


class RemoteHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128
    allow_reuse_address = True

    def __init__(
        self,
        root: Path,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        profile: NetProfile | None = None,
        faults: list[Fault] | None = None,
    ) -> None:
        self.state = RemoteState(Path(root), profile or NetProfile(), faults or [])
        handler = type("BoundHandler", (Handler,), {"state": self.state})
        super().__init__((host, port), handler)

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{host}:{port}"

    def start(self) -> "RemoteHTTPServer":
        t = threading.Thread(target=self.serve_forever, daemon=True)
        t.start()
        return self

    def stop(self) -> None:
        self.shutdown()
        self.server_close()


def ctl(
    base_url: str, name: str, payload: Any = None, method: str | None = None
) -> Any:
    """Call a control endpoint of a running server (stdlib only)."""
    import urllib.request

    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}{CTL}{name}",
        data=data,
        method=method or ("POST" if data is not None else "GET"),
        headers={"Content-Type": "application/json"},
    )
    # Never through a proxy: the server is local.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=10) as r:
        return json.loads(r.read() or b"null")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=0)
    p.add_argument(
        "--profile", default="lan", help="Name or latency_ms=..,bandwidth_mbps=.."
    )
    p.add_argument("--fault", action="append", default=[], help="kind[:path[:k=v,..]]")
    args = p.parse_args(argv)
    srv = RemoteHTTPServer(
        args.root,
        host=args.host,
        port=args.port,
        profile=NetProfile.parse(args.profile),
        faults=[Fault.parse(f) for f in args.fault],
    )
    print(f"READY {srv.url}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
