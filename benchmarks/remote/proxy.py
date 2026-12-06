#!/usr/bin/env python3
"""Throttling TCP proxy: put a network profile in front of any server (MinIO).

Bytes are forwarded unchanged (S3 signatures stay valid: clients sign the
proxy's host:port, which is what the upstream receives). Each direction is
delayed by half the profile latency (so one request/response round trip costs
the full latency) and the downstream direction is capped by one token bucket
shared by every connection. Counters: connections, bytes up and down.

Faults: ``reset_after_bytes`` with ``reset_times`` resets the next N
connections after that many downstream bytes.

Control (plain HTTP on ``--ctl-port``): ``GET /stats``, ``POST /reset``,
``GET|POST /config`` (JSON profile), ``POST /faults`` (JSON
``{"reset_after_bytes": n, "reset_times": k}``).

    python -m benchmarks.remote.proxy --upstream 127.0.0.1:9000 --profile wan
"""

from __future__ import annotations

import argparse
import asyncio
import json
import socket
import struct
import threading
import time
from typing import Any

from benchmarks.remote.netsim import NetProfile, TokenBucket

CHUNK = 64 * 1024


class ThrottleProxy:
    def __init__(
        self,
        upstream: tuple[str, int],
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        ctl_port: int = 0,
        profile: NetProfile | None = None,
    ) -> None:
        self.upstream = upstream
        self.host, self.port, self.ctl_port = host, port, ctl_port
        self.profile = profile or NetProfile()
        self.down = TokenBucket(self.profile.bandwidth_mbps * 1e6)
        self.up = TokenBucket(self.profile.bandwidth_mbps * 1e6)
        self.stats: dict[str, int] = {}
        self.reset_stats()
        self.reset_after_bytes = 0
        self.reset_times = 0
        self.loop: asyncio.AbstractEventLoop | None = None
        self._ready = threading.Event()

    def reset_stats(self) -> None:
        self.stats = {"connections": 0, "bytes_up": 0, "bytes_down": 0, "resets": 0}

    def configure(self, **cfg: float) -> None:
        for k in ("latency_ms", "bandwidth_mbps"):
            if k in cfg:
                setattr(self.profile, k, float(cfg[k]))
        self.down.set_rate(self.profile.bandwidth_mbps * 1e6)
        self.up.set_rate(self.profile.bandwidth_mbps * 1e6)

    # -- data path -----------------------------------------------------------

    async def _pipe(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        bucket: TokenBucket,
        counter: str,
        reset_after: int,
    ) -> None:
        queue: asyncio.Queue[tuple[float, bytes]] = asyncio.Queue(maxsize=64)

        async def pump() -> None:
            try:
                while True:
                    data = await reader.read(CHUNK)
                    await queue.put((time.monotonic(), data))
                    if not data:
                        return
            except (ConnectionError, OSError):
                await queue.put((time.monotonic(), b""))

        task = asyncio.ensure_future(pump())
        sent = 0
        try:
            while True:
                stamp, data = await queue.get()
                if not data:
                    break
                delay = self.profile.latency_ms / 2000.0 - (time.monotonic() - stamp)
                wait = max(delay, 0.0) + bucket.reserve(len(data))
                if wait > 0:
                    await asyncio.sleep(wait)
                if reset_after and sent + len(data) > reset_after:
                    data = data[: max(0, reset_after - sent)]
                    if data:
                        writer.write(data)
                        await writer.drain()
                    self.stats["resets"] += 1
                    sock = writer.get_extra_info("socket")
                    if sock is not None:
                        sock.setsockopt(
                            socket.SOL_SOCKET,
                            socket.SO_LINGER,
                            struct.pack("ii", 1, 0),
                        )
                    writer.transport.abort()
                    return
                writer.write(data)
                self.stats[counter] += len(data)
                sent += len(data)
                await writer.drain()
            if writer.can_write_eof():
                writer.write_eof()
        except (ConnectionError, OSError):
            pass
        finally:
            task.cancel()

    async def _handle(
        self, c_reader: asyncio.StreamReader, c_writer: asyncio.StreamWriter
    ) -> None:
        self.stats["connections"] += 1
        reset_after = 0
        if self.reset_times > 0 and self.reset_after_bytes > 0:
            self.reset_times -= 1
            reset_after = self.reset_after_bytes
        try:
            u_reader, u_writer = await asyncio.open_connection(*self.upstream)
        except OSError:
            c_writer.close()
            return
        await asyncio.gather(
            self._pipe(c_reader, u_writer, self.up, "bytes_up", 0),
            self._pipe(u_reader, c_writer, self.down, "bytes_down", reset_after),
            return_exceptions=True,
        )
        for w in (u_writer, c_writer):
            try:
                w.close()
            except Exception:
                pass

    # -- control -------------------------------------------------------------

    async def _ctl(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            lines = head.decode("latin-1").split("\r\n")
            method, path, _ = lines[0].split(" ", 2)
            length = 0
            for ln in lines[1:]:
                if ln.lower().startswith("content-length:"):
                    length = int(ln.split(":", 1)[1])
            body = json.loads(await reader.readexactly(length)) if length else None
            name = path.strip("/")
            out: Any
            status = "200 OK"
            if name == "stats":
                out = dict(self.stats)
            elif name == "reset" and method == "POST":
                self.reset_stats()
                out = {"ok": True}
            elif name == "config":
                if method == "POST" and isinstance(body, dict):
                    self.configure(**body)
                out = self.profile.as_dict()
            elif name == "faults" and method == "POST":
                body = body or {}
                self.reset_after_bytes = int(body.get("reset_after_bytes", 0))
                self.reset_times = int(body.get("reset_times", 0))
                out = {
                    "reset_after_bytes": self.reset_after_bytes,
                    "reset_times": self.reset_times,
                }
            else:
                status, out = "404 Not Found", {"error": name}
            data = json.dumps(out).encode()
            writer.write(
                f"HTTP/1.1 {status}\r\nContent-Type: application/json\r\n"
                f"Content-Length: {len(data)}\r\nConnection: close\r\n\r\n".encode()
                + data
            )
            await writer.drain()
        except Exception:
            pass
        finally:
            writer.close()

    # -- lifecycle -----------------------------------------------------------

    async def _main(self) -> None:
        self.loop = asyncio.get_running_loop()
        srv = await asyncio.start_server(self._handle, self.host, self.port)
        ctl = await asyncio.start_server(self._ctl, self.host, self.ctl_port)
        self.port = srv.sockets[0].getsockname()[1]
        self.ctl_port = ctl.sockets[0].getsockname()[1]
        self._ready.set()
        async with srv, ctl:
            await asyncio.gather(srv.serve_forever(), ctl.serve_forever())

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def ctl_url(self) -> str:
        return f"http://{self.host}:{self.ctl_port}"

    def start(self) -> "ThrottleProxy":
        t = threading.Thread(target=lambda: asyncio.run(self._main()), daemon=True)
        t.start()
        if not self._ready.wait(10):
            raise RuntimeError("proxy did not start")
        return self


def proxy_ctl(ctl_url: str, name: str, payload: Any = None) -> Any:
    import urllib.request

    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        f"{ctl_url.rstrip('/')}/{name}",
        data=data,
        method="POST" if data is not None else "GET",
        headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=10) as r:
        return json.loads(r.read() or b"null")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--upstream", required=True, help="host:port")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--ctl-port", type=int, default=0)
    p.add_argument("--profile", default="lan")
    args = p.parse_args(argv)
    uh, up = args.upstream.rsplit(":", 1)
    proxy = ThrottleProxy(
        (uh, int(up)),
        host=args.host,
        port=args.port,
        ctl_port=args.ctl_port,
        profile=NetProfile.parse(args.profile),
    ).start()
    print(f"READY {proxy.url} {proxy.ctl_url}", flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
