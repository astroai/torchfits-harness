"""Statistics for benchmark verdicts: CIs, ratios, noise floors and verdicts.

Pure numpy; no torchfits import, so the comparison tooling and its tests run
without a subject.

Conventions:

- A *ratio* is candidate time / baseline time: below 1 the candidate is faster.
- A *noise floor* is a relative effect (0.05 = 5 %) that two runs of the same
  build can show for a case; effects inside it are ties whatever the CI says.
- A *verdict* is ``loss`` when the ratio is above ``1 + floor`` and its CI
  lies entirely above 1, ``win`` when the ratio is below ``1 / (1 + floor)``
  and its CI lies entirely below 1, and ``tie`` otherwise.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

# Rows are matched across runs on these columns (the compare2.py key).
CASE_KEY = ("domain", "case_id", "operation", "method", "mode", "mmap_target")

NOISE_FLOOR_COLUMNS = ["scope", *CASE_KEY, "floor_rel", "n_pairs"]

_Z = {0.80: 1.2816, 0.90: 1.6449, 0.95: 1.9600, 0.99: 2.5758}


def _z(conf: float) -> float:
    try:
        return _Z[round(conf, 2)]
    except KeyError as exc:
        raise ValueError(f"confidence must be one of {sorted(_Z)}") from exc


def median_ci(
    samples: Sequence[float], *, conf: float = 0.95
) -> tuple[float, float, float]:
    """Return ``(median, lo, hi)`` with a distribution-free CI of the median.

    Order-statistic interval from the binomial(n, 1/2) normal approximation;
    with fewer than 6 samples it falls back to ``(min, max)``.
    """
    x = np.sort(np.asarray(samples, dtype=float))
    n = x.size
    if n == 0:
        raise ValueError("no samples")
    med = float(np.median(x))
    if n < 6:
        return med, float(x[0]), float(x[-1])
    half = _z(conf) * math.sqrt(n) / 2.0
    j = max(0, int(math.floor(n / 2.0 - half)) - 1)
    k = min(n - 1, int(math.ceil(n / 2.0 + half)) - 1)
    return med, float(x[j]), float(x[k])


def rel_halfwidth(samples: Sequence[float], *, conf: float = 0.95) -> float:
    """Half-width of the median CI relative to the median (inf if undefined)."""
    if len(samples) < 2:
        return math.inf
    med, lo, hi = median_ci(samples, conf=conf)
    if med <= 0:
        return math.inf
    return (hi - lo) / 2.0 / med


@dataclass(frozen=True)
class RatioEstimate:
    ratio: float
    lo: float | None
    hi: float | None
    method: str  # "paired", "unpaired", or "none" (no samples: no CI)


def _group_by_round(
    samples: Sequence[float], rounds: Sequence[int]
) -> dict[int, np.ndarray]:
    grouped: dict[int, list[float]] = defaultdict(list)
    for value, rnd in zip(samples, rounds):
        grouped[int(rnd)].append(float(value))
    return {k: np.asarray(v) for k, v in grouped.items()}


def ratio_ci(
    cand: Sequence[float],
    base: Sequence[float],
    *,
    cand_rounds: Sequence[int] | None = None,
    base_rounds: Sequence[int] | None = None,
    conf: float = 0.95,
    n_boot: int = 2000,
    seed: int = 20261129,
) -> RatioEstimate:
    """Ratio of medians (cand / base) with a percentile-bootstrap CI.

    When both arms carry round ids from one interleaved session and share at
    least 4 rounds, rounds are resampled jointly (a paired bootstrap): drift
    that hits both arms in the same round cancels. Otherwise each arm is
    resampled on its own.
    """
    c = np.asarray(cand, dtype=float)
    b = np.asarray(base, dtype=float)
    if c.size == 0 or b.size == 0:
        raise ValueError("no samples")
    ratio = float(np.median(c) / np.median(b))
    if c.size < 2 or b.size < 2:
        return RatioEstimate(ratio, None, None, "none")
    rng = np.random.default_rng(seed)
    alpha = (1.0 - conf) / 2.0
    boots = np.empty(n_boot)
    if cand_rounds is not None and base_rounds is not None:
        cg = _group_by_round(c, cand_rounds)
        bg = _group_by_round(b, base_rounds)
        common = sorted(set(cg) & set(bg))
        if len(common) >= 4:
            for i in range(n_boot):
                pick = rng.choice(len(common), size=len(common), replace=True)
                cs = np.concatenate([cg[common[p]] for p in pick])
                bs = np.concatenate([bg[common[p]] for p in pick])
                boots[i] = np.median(cs) / np.median(bs)
            lo, hi = np.quantile(boots, [alpha, 1.0 - alpha])
            return RatioEstimate(ratio, float(lo), float(hi), "paired")
    ci = rng.integers(0, c.size, size=(n_boot, c.size))
    bi = rng.integers(0, b.size, size=(n_boot, b.size))
    boots = np.median(c[ci], axis=1) / np.median(b[bi], axis=1)
    lo, hi = np.quantile(boots, [alpha, 1.0 - alpha])
    return RatioEstimate(ratio, float(lo), float(hi), "unpaired")


def verdict(
    ratio: float,
    lo: float | None,
    hi: float | None,
    *,
    floor: float,
    abs_delta_s: float | None = None,
    min_abs_s: float = 0.0,
) -> str:
    """Classify one comparison as ``win``, ``tie`` or ``loss`` (see module doc).

    Without a CI (``lo``/``hi`` None) the decision rests on the floor alone.
    Differences smaller than ``min_abs_s`` seconds are ties (timer jitter).
    """
    if abs_delta_s is not None and abs(abs_delta_s) < min_abs_s:
        return "tie"
    threshold = 1.0 + max(0.0, floor)
    if ratio > threshold and (lo is None or lo > 1.0):
        return "loss"
    if ratio < 1.0 / threshold and (hi is None or hi < 1.0):
        return "win"
    return "tie"


def geomean(values: Iterable[float]) -> float:
    arr = np.asarray([v for v in values if v and v > 0 and math.isfinite(v)])
    if arr.size == 0:
        return math.nan
    return float(np.exp(np.mean(np.log(arr))))


def symmetric_rel(ratio: float) -> float:
    """Relative size of an effect regardless of direction: 1.1 and 1/1.1 -> 0.1."""
    if ratio <= 0 or not math.isfinite(ratio):
        return math.inf
    return math.exp(abs(math.log(ratio))) - 1.0


# --------------------------------------------------------------------------
# Noise floors
# --------------------------------------------------------------------------


def _key(row: Mapping[str, object]) -> tuple[str, ...]:
    return tuple(str(row.get(k, "") or "") for k in CASE_KEY)


SCOPES = ("within", "across")

BASELINES = Path(__file__).resolve().parent / "baselines"


def platform_floor_path(
    kind: str = "gate", host: tuple[str, str] | None = None
) -> Path:
    """The noise-floor CSV for the machine class this process runs on.

    A floor describes only the machine it was measured on, so each platform
    has its own file, ``<kind>-noise-floor-<system>-<machine>.csv``
    (``linux-x86_64``, ``linux-aarch64``, ``darwin-arm64``). ``host`` is a
    ``(system, machine)`` pair; the default is this process's.
    """
    import platform

    system, machine = host or (platform.system(), platform.machine())
    system, machine = system.lower(), machine.lower()
    return BASELINES / f"{kind}-noise-floor-{system}-{machine}.csv"


def resolve_floor_arg(
    value: Path | None, host: tuple[str, str] | None = None
) -> Path | None:
    """``--noise-floor``: unset means the host's file, ``none`` no floor.

    A floor file that does not exist is an error, not an empty floor: a
    verdict judged against no floor (or another machine's) looks valid.
    """
    if value is not None and str(value) == "none":
        return None
    path = value if value is not None else platform_floor_path(host=host)
    if not path.is_file():
        raise SystemExit(
            f"no noise floor at {path}. Measure one on this machine "
            f"(pixi run bench-noise-floor --suite standard -o {path}) "
            "or pass --noise-floor none for the flat --min-effect."
        )
    return path


@dataclass
class NoiseFloor:
    """Per-case relative floors measured from runs of the same build.

    Two scopes: ``within`` is the effect two copies of one build show inside
    one interleaved session (what a paired, same-run comparison sees);
    ``across`` is the effect between two sessions (what comparing two runs
    sees, time-of-day drift included). Lookup falls back to a per-domain and
    then a global 90th percentile of the scope's floors, then to the other
    scope, so a case the floor runs never saw still gets a representative
    floor. ``scale`` and ``minimum`` are applied on lookup.
    """

    floors: dict[tuple[str, ...], tuple[float, int]]  # (scope, *CASE_KEY)
    scale: float = 1.5
    minimum: float = 0.05

    @classmethod
    def empty(cls, *, scale: float = 1.5, minimum: float = 0.05) -> "NoiseFloor":
        return cls({}, scale=scale, minimum=minimum)

    @classmethod
    def load(
        cls, path: Path, *, scale: float = 1.5, minimum: float = 0.05
    ) -> "NoiseFloor":
        floors: dict[tuple[str, ...], tuple[float, int]] = {}
        with Path(path).open(encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                scope = str(row.get("scope") or "across")
                floors[(scope, *_key(row))] = (
                    float(row["floor_rel"]),
                    int(row["n_pairs"]),
                )
        return cls(floors, scale=scale, minimum=minimum)

    def _fallback(self, scope: str, domain: str) -> tuple[float | None, str]:
        mine = {k[1:]: f for k, (f, _n) in self.floors.items() if k[0] == scope}
        dom = [f for k, f in mine.items() if k[0] == domain]
        if dom:
            return float(np.quantile(np.asarray(dom), 0.9)), "domain"
        if mine:
            return float(np.quantile(np.asarray(list(mine.values())), 0.9)), "global"
        return None, "none"

    def measured(
        self, key: tuple[str, ...], scope: str = "across"
    ) -> tuple[float | None, str]:
        """Return ``(raw floor, source)``; source names scope and match level."""
        # The requested scope first (exact, then its fallbacks): a floor from
        # the other scope measures a different kind of noise.
        for sc in [scope] + [s for s in SCOPES if s != scope]:
            if (sc, *key) in self.floors:
                return self.floors[(sc, *key)][0], f"{sc}/exact"
            raw, level = self._fallback(sc, key[0])
            if raw is not None:
                return raw, f"{sc}/{level}"
        return None, "none"

    def lookup(self, key: tuple[str, ...], scope: str = "across") -> float:
        raw, _src = self.measured(key, scope)
        return max(self.minimum, (raw or 0.0) * self.scale)

    def merge(
        self, key: tuple[str, ...], observed: float, scope: str = "across"
    ) -> None:
        if scope not in SCOPES:
            raise ValueError(f"scope must be one of {SCOPES}")
        full = (scope, *key)
        old = self.floors.get(full)
        if old is None:
            self.floors[full] = (observed, 1)
        else:
            self.floors[full] = (max(old[0], observed), old[1] + 1)

    def write(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(NOISE_FLOOR_COLUMNS)
            for key in sorted(self.floors):
                floor, n = self.floors[key]
                w.writerow([*key, f"{floor:.4f}", n])


# --------------------------------------------------------------------------
# Adaptive stopping
# --------------------------------------------------------------------------


def converged(
    arms: Mapping[str, Sequence[float]],
    *,
    ci_target: float,
    conf: float = 0.95,
    min_samples: int = 5,
) -> bool:
    """True once every arm's median CI half-width is below ``ci_target``."""
    for samples in arms.values():
        if len(samples) < min_samples:
            return False
        if rel_halfwidth(samples, conf=conf) > ci_target:
            return False
    return True
