"""Network profiles and a shared bandwidth limiter.

A profile is a request latency (added before the first response byte, i.e.
one round trip) and a bandwidth cap shared by every connection of a server, so
eight parallel streams split one link the way they would on a real uplink.
"""

from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass

# Named profiles. ``bandwidth_mbps`` is megabytes per second (0: uncapped).
PROFILES: dict[str, dict[str, float]] = {
    # Same rack / campus object store: sub-ms RTT, fast link.
    "lan": {"latency_ms": 0.5, "bandwidth_mbps": 0.0},
    # Cloud object store or archive across a WAN: 20 ms RTT, 100 MB/s.
    "wan": {"latency_ms": 20.0, "bandwidth_mbps": 100.0},
    # Congested or remote site: 60 ms RTT, 20 MB/s.
    "slow": {"latency_ms": 60.0, "bandwidth_mbps": 20.0},
}


@dataclass
class NetProfile:
    latency_ms: float = 0.0
    bandwidth_mbps: float = 0.0  # MB/s (1e6 bytes); 0 = uncapped

    @classmethod
    def named(cls, name: str) -> "NetProfile":
        if name not in PROFILES:
            raise ValueError(f"unknown network profile {name!r}: {sorted(PROFILES)}")
        return cls(**PROFILES[name])

    @classmethod
    def parse(cls, spec: str) -> "NetProfile":
        """``wan``, or ``latency_ms=20,bandwidth_mbps=100`` (overrides a name)."""
        out = cls()
        for part in [p.strip() for p in spec.split(",") if p.strip()]:
            if "=" in part:
                k, v = part.split("=", 1)
                if k not in ("latency_ms", "bandwidth_mbps"):
                    raise ValueError(f"unknown network setting {k!r}")
                setattr(out, k, float(v))
            else:
                base = cls.named(part)
                out.latency_ms, out.bandwidth_mbps = (
                    base.latency_ms,
                    base.bandwidth_mbps,
                )
        return out

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


class TokenBucket:
    """Thread-safe byte budget refilled at ``rate`` bytes/s (0: unlimited).

    ``reserve(n)`` books ``n`` bytes and returns how long the caller must wait
    before sending them (virtual scheduling: concurrent senders queue behind
    each other, so N streams share the rate). ``take(n)`` sleeps that long.
    The burst is a few milliseconds' worth so short transfers are not
    artificially fast.
    """

    def __init__(self, rate_bps: float = 0.0, burst_s: float = 0.005) -> None:
        self._lock = threading.Lock()
        self.set_rate(rate_bps, burst_s)

    def set_rate(self, rate_bps: float, burst_s: float = 0.005) -> None:
        with self._lock:
            self.rate = float(rate_bps)
            self.burst = max(64 * 1024.0, self.rate * burst_s)
            self.tokens = self.burst
            self.stamp = time.monotonic()

    def reserve(self, n: int) -> float:
        if self.rate <= 0 or n <= 0:
            return 0.0
        with self._lock:
            now = time.monotonic()
            self.tokens = min(self.burst, self.tokens + (now - self.stamp) * self.rate)
            self.stamp = now
            self.tokens -= n
            return 0.0 if self.tokens >= 0 else -self.tokens / self.rate

    def take(self, n: int) -> None:
        wait = self.reserve(n)
        if wait > 0:
            time.sleep(wait)
