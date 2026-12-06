"""An in-process HTTP server for remote-read tests, driven through public API.

Tests that need a remote FITS file serve its bytes from here and read the
``http://127.0.0.1:PORT/...`` URL with the public torchfits calls, the way a
user reads an archive, instead of substituting torchfits' private download
or range functions. The server

* answers ``GET`` and ``HEAD``, single ``Range: bytes=a-b`` / ``a-`` / ``-n``
  requests (``206``) and plain ones (``200``);
* sends a strong ``ETag`` and a ``Last-Modified`` per file (torchfits 1.4
  reads a URL partially only when it has a validator), unless
  ``validators=False``;
* records every request (``requests``: method, path, Range header);
* can cut a response short (``cut``: per path, the byte counts at which
  successive ``GET``s are dropped, after a full ``Content-Length``),
  answer a path with an error status (``fail``), ignore ``Range``
  (``ranges=False``), and hold every ``GET`` until ``release`` is set
  (``hold=True``; ``arrived`` is set as each one comes in).

``allow_loopback(monkeypatch)`` lets the torchfits SSRF guard accept the
server: the documented ``TORCHFITS_ALLOW_PRIVATE_HOSTS=1`` opt-in on 1.4.0
and later, the old function substitution on 1.3.x, which has no opt-in.
"""

from __future__ import annotations

import hashlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from torchfits_harness import subject_at_least

LAST_MODIFIED = "Wed, 01 Jan 2025 00:00:00 GMT"


def allow_loopback(monkeypatch: Any) -> None:
    """Let the SSRF guard accept 127.0.0.1 for the rest of the test."""
    if subject_at_least("1.4.0"):
        monkeypatch.setenv("TORCHFITS_ALLOW_PRIVATE_HOSTS", "1")
        return
    from torchfits import http_util

    monkeypatch.setattr(http_util, "is_internal_url", lambda _url: False)
    monkeypatch.setattr(http_util, "_resolve_public_addrs", lambda _url: ("127.0.0.1",))


def isolate_caches(monkeypatch: Any, root: Any) -> None:
    """Point every torchfits disk cache at *root* (a test's tmp_path)."""
    monkeypatch.setenv("TORCHFITS_CACHE_DIR", str(root / "tf-cache"))
    monkeypatch.setenv("TORCHFITS_REMOTE_CACHE", str(root / "tf-cache" / "remote"))
    monkeypatch.setenv("TORCHFITS_RANGE_CACHE", str(root / "tf-cache" / "ranges"))
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", "off")


class FitsHTTPServer:
    """Serve ``files`` (``{"/name.fits": bytes}``) on 127.0.0.1."""

    def __init__(
        self,
        files: dict[str, bytes] | None = None,
        *,
        validators: bool = True,
        ranges: bool = True,
        hold: bool = False,
        hold_timeout: float = 10.0,
    ) -> None:
        self.files: dict[str, bytes] = dict(files or {})
        self.fail: dict[str, int] = {}
        self.cut: dict[str, list[int]] = {}
        self.validators = validators
        self.ranges = ranges
        self.hold = hold
        self.hold_timeout = hold_timeout
        self.arrived = threading.Event()
        self.release = threading.Event()
        self.requests: list[tuple[str, str, str | None]] = []
        self.bytes_sent = 0
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> "FitsHTTPServer":
        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_HEAD(self) -> None:  # noqa: N802
                owner._answer(self, head=True)

            def do_GET(self) -> None:  # noqa: N802
                owner._answer(self, head=False)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def stop(self) -> None:
        self.release.set()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    def __enter__(self) -> "FitsHTTPServer":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.stop()

    # -- helpers -----------------------------------------------------------

    def url(self, path: str) -> str:
        assert self._server is not None, "server not started"
        if not path.startswith("/"):
            path = "/" + path
        return f"http://127.0.0.1:{self._server.server_address[1]}{path}"

    def gets(self, path: str | None = None) -> list[tuple[str, str, str | None]]:
        """The ``GET`` requests received (for *path* only, when given)."""
        with self._lock:
            return [
                r
                for r in self.requests
                if r[0] == "GET" and (path is None or r[1] == path)
            ]

    def full_gets(self, path: str | None = None) -> int:
        """How many ``GET``s asked for the whole body (no ``Range``)."""
        return sum(1 for r in self.gets(path) if r[2] is None)

    # -- the handler -------------------------------------------------------

    def _answer(self, handler: BaseHTTPRequestHandler, *, head: bool) -> None:
        path = handler.path.split("?", 1)[0]
        rng = handler.headers.get("Range")
        with self._lock:
            self.requests.append(("HEAD" if head else "GET", path, rng))
        if not head and self.hold:
            self.arrived.set()
            self.release.wait(self.hold_timeout)
        status = self.fail.get(path)
        body = self.files.get(path)
        if status is not None or body is None:
            code = status or 404
            handler.send_response(code)
            handler.send_header("Content-Length", "0")
            handler.end_headers()
            return
        start, end = 0, len(body) - 1
        partial = False
        if self.ranges and rng and rng.startswith("bytes=") and "," not in rng:
            first, _, last = rng[len("bytes=") :].partition("-")
            if first:
                start = int(first)
                end = min(int(last), len(body) - 1) if last else len(body) - 1
            else:  # suffix range
                start = max(0, len(body) - int(last))
            if start >= len(body):
                handler.send_response(416)
                handler.send_header("Content-Range", f"bytes */{len(body)}")
                handler.send_header("Content-Length", "0")
                handler.end_headers()
                return
            partial = True
        chunk = body[start : end + 1]
        with self._lock:
            cuts = self.cut.get(path)
            cut_at = cuts.pop(0) if (cuts and not head) else None
        handler.send_response(206 if partial else 200)
        if partial:
            handler.send_header("Content-Range", f"bytes {start}-{end}/{len(body)}")
        if self.ranges:
            handler.send_header("Accept-Ranges", "bytes")
        if self.validators:
            digest = hashlib.sha1(body).hexdigest()[:16]
            handler.send_header("ETag", f'"{digest}"')
            handler.send_header("Last-Modified", LAST_MODIFIED)
        handler.send_header("Content-Type", "application/fits")
        handler.send_header("Content-Length", str(len(chunk)))
        handler.end_headers()
        if head:
            return
        if cut_at is not None and cut_at < len(chunk):
            # Drop the connection mid-body: the client sees a short read.
            chunk = chunk[:cut_at]
            handler.close_connection = True
        handler.wfile.write(chunk)
        handler.wfile.flush()
        with self._lock:
            self.bytes_sent += len(chunk)
