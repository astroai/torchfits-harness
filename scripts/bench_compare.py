#!/usr/bin/env python3
"""Compare benchmark runs case by case: win / tie-within-noise / loss.

Inputs are run directories (or their ``results.csv``) written by
``bench_all.py`` or ``bench_ab.py``; a bare run id is looked up under
``benchmarks_results/``. Join several runs with ``+`` to pool them (min of
medians, as in a min-of-N run).

Three comparisons::

    # the same arm across two runs (e.g. release vs release, or A/A noise)
    bench-compare BASE_RUN CAND_RUN [--library torchfits]
    # two torchfits subjects interleaved in one bench_ab run
    bench-compare RUN --base-subject 1.3.3 --cand-subject rc
    # torchfits against the fastest other library, per case
    bench-compare RUN --peers [--cand-subject rc]

Every case gets ratio = candidate time / baseline time (below 1: the
candidate is faster) with a 95 % bootstrap CI when samples were recorded
(paired by round inside one interleaved run), and a verdict against the
case's noise floor (``--noise-floor``, scaled by ``--floor-scale``, never
below ``--min-effect``):

- loss: ratio > 1 + floor and the CI lies above 1
- win:  ratio < 1 / (1 + floor) and the CI lies below 1
- tie:  everything else (inside the noise, or not significant)
- skipped: the candidate arm was SKIPPED (an API or tool it does not have)

``--write-noise-floor FILE`` records |effect| per case from a same-build
comparison into FILE (merged by max with what is there). ``--fail-on-loss``
exits 1 on any loss, or on a case the candidate fails but the baseline runs.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.bench_stats import (  # noqa: E402
    CASE_KEY,
    NoiseFloor,
    geomean,
    ratio_ci,
    symmetric_rel,
    verdict,
)
from benchmarks.config import DEFAULT_OUTPUT_DIR  # noqa: E402

PEER_KEY = tuple(k for k in CASE_KEY if k != "method")


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------


@dataclass
class Run:
    label: str
    rows: pd.DataFrame
    samples: pd.DataFrame | None  # case_id, subject, library, round, time_s


def _resolve(token: str) -> Path:
    p = Path(token)
    if p.is_file():
        return p
    if (p / "results.csv").is_file():
        return p / "results.csv"
    q = ROOT / DEFAULT_OUTPUT_DIR / token / "results.csv"
    if q.is_file():
        return q
    raise SystemExit(f"no results.csv for run {token!r}")


def load_run(spec: str) -> Run:
    parts = [_resolve(t) for t in spec.split("+")]
    frames = []
    samples = None
    for path in parts:
        df = pd.read_csv(path, low_memory=False)
        for col in CASE_KEY:
            if col not in df.columns:
                df[col] = ""
        if "subject" not in df.columns:
            df["subject"] = ""
        df[list(CASE_KEY) + ["subject"]] = (
            df[list(CASE_KEY) + ["subject"]].fillna("").astype(str)
        )
        frames.append(df)
        sp = path.parent / "samples.csv.gz"
        if len(parts) == 1 and sp.is_file():
            samples = pd.read_csv(sp, keep_default_na=False)
            samples["subject"] = samples["subject"].astype(str)
    rows = pd.concat(frames, ignore_index=True)
    label = "+".join(p.parent.name for p in parts)
    return Run(label, rows, samples)


def _ok(df: pd.DataFrame) -> pd.DataFrame:
    status = df["status"].astype(str) if "status" in df.columns else "OK"
    return df[(status == "OK") & df["time_s"].notna()]


def _pick_subject(run: Run, wanted: str | None, role: str) -> str | None:
    tf = run.rows[run.rows["library"] == "torchfits"]
    subjects = sorted(set(tf["subject"]))
    if wanted is not None:
        if wanted not in subjects:
            raise SystemExit(
                f"{role} subject {wanted!r} not in {run.label}: {subjects}"
            )
        return wanted
    if len(subjects) > 1:
        raise SystemExit(
            f"{run.label} has subjects {subjects}; pick one with --{role}-subject"
        )
    return subjects[0] if subjects else None


def _arm_table(run: Run, *, library: str | None, subject: str | None) -> pd.DataFrame:
    df = run.rows
    if library is not None:
        df = df[df["library"] == library]
    if subject is not None and library == "torchfits":
        df = df[df["subject"] == subject]
    return df


def _samples(
    run: Run, case_id: str, row: pd.Series
) -> tuple[np.ndarray, np.ndarray] | None:
    if run.samples is None:
        return None
    s = run.samples
    m = s[
        (s["case_id"] == case_id)
        & (s["library"] == row["library"])
        & (s["subject"] == row["subject"])
    ]
    if m.empty:
        return None
    return m["time_s"].to_numpy(float), m["round"].to_numpy(int)


# --------------------------------------------------------------------------
# Comparison
# --------------------------------------------------------------------------


def _collapse(df: pd.DataFrame, key: tuple[str, ...]) -> pd.DataFrame:
    """One row per key: OK rows by min median, else the first error row."""
    ok = _ok(df).copy()
    ok["time_s"] = ok["time_s"].astype(float)
    best = ok.sort_values("time_s").groupby(list(key), as_index=False).first()
    err = df[~df.index.isin(ok.index)].groupby(list(key), as_index=False).first()
    err = err[~err.set_index(list(key)).index.isin(best.set_index(list(key)).index)]
    return pd.concat([best, err], ignore_index=True)


def compare(
    base_run: Run,
    cand_run: Run,
    base: pd.DataFrame,
    cand: pd.DataFrame,
    *,
    key: tuple[str, ...],
    floor: NoiseFloor,
    paired: bool,
    min_abs_s: float,
) -> pd.DataFrame:
    b = _collapse(base, key).set_index(list(key))
    c = _collapse(cand, key).set_index(list(key))
    out: list[dict[str, Any]] = []
    for idx in sorted(set(b.index) | set(c.index)):
        rec: dict[str, Any] = dict(zip(key, idx if isinstance(idx, tuple) else (idx,)))
        brow = b.loc[idx] if idx in b.index else None
        crow = c.loc[idx] if idx in c.index else None
        if brow is not None and "method" not in key:
            rec["base_method"] = brow["method"]
            rec["base_library"] = brow["library"]
        b_ok = brow is not None and str(brow.get("status", "OK")) == "OK"
        c_ok = crow is not None and str(crow.get("status", "OK")) == "OK"
        if not b_ok or not c_ok:
            if crow is not None and str(crow.get("status", "")) == "SKIPPED":
                # The candidate cannot run this case here (a missing API or
                # tool): not a regression, reported with its reason.
                rec["verdict"] = "skipped"
                rec["note"] = str(crow.get("skip_reason", ""))[:120]
            elif b_ok and crow is not None:
                rec["verdict"] = "error"
                rec["note"] = str(crow.get("skip_reason", ""))[:80]
            elif brow is not None and crow is not None:
                rec["verdict"] = "missing"
                rec["note"] = "both failed: " + str(crow.get("skip_reason", ""))[:60]
            else:
                rec["verdict"] = "missing"
                rec["note"] = "not in " + ("baseline" if brow is None else "candidate")
            out.append(rec)
            continue
        bt, ct = float(brow["time_s"]), float(crow["time_s"])
        bs = _samples(base_run, rec["case_id"], brow)
        cs = _samples(cand_run, rec["case_id"], crow)
        if bs is not None and cs is not None:
            est = ratio_ci(
                cs[0],
                bs[0],
                cand_rounds=cs[1] if paired else None,
                base_rounds=bs[1] if paired else None,
            )
            ratio, lo, hi, how = est.ratio, est.lo, est.hi, est.method
        else:
            ratio, lo, hi, how = ct / bt, None, None, "none"
        # Peer comparisons have no method in the key: use the torchfits arm's.
        fkey = tuple(
            str(rec.get(k, crow.get(k, "")))
            if k != "method" or k in key
            else str(crow.get("method", "torchfits"))
            for k in CASE_KEY
        )
        scope = "within" if paired else "across"
        f = floor.lookup(fkey, scope)
        _raw, fsrc = floor.measured(fkey, scope)
        rec.update(
            base_s=bt,
            cand_s=ct,
            ratio=ratio,
            ci_lo=lo,
            ci_hi=hi,
            ci=how,
            floor=f,
            floor_src=fsrc,
            verdict=verdict(
                ratio, lo, hi, floor=f, abs_delta_s=ct - bt, min_abs_s=min_abs_s
            ),
        )
        out.append(rec)
    return pd.DataFrame(out)


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------


def _ms(v: Any) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    v = float(v)
    return f"{v * 1e3:.3g} ms" if v >= 1e-3 else f"{v * 1e6:.3g} µs"


def _ci(r: pd.Series) -> str:
    if r.get("ci_lo") is None or pd.isna(r.get("ci_lo")):
        return "n/a"
    return f"[{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]"


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def _summary(df: pd.DataFrame, by: str) -> str:
    rows = []
    for name, g in df.groupby(by, sort=True):
        vc = g["verdict"].value_counts()
        rows.append(
            [
                str(name),
                str(len(g)),
                f"{geomean(g['ratio'].dropna()):.3f}" if "ratio" in g else "",
                str(vc.get("win", 0)),
                str(vc.get("tie", 0)),
                str(vc.get("loss", 0)),
                str(vc.get("error", 0)),
            ]
        )
    return _md_table([by, "n", "geomean", "win", "tie", "loss", "error"], rows)


def render(
    df: pd.DataFrame, *, title: str, floor_desc: str, show: int, peers: bool
) -> str:
    out = [f"## {title}", ""]
    scored = df[df["verdict"].isin(["win", "tie", "loss"])]
    vc = df["verdict"].value_counts()
    out.append(
        f"ratio = candidate / baseline time (< 1: candidate faster); "
        f"{len(scored)} cases, geomean {geomean(scored['ratio']):.3f}; "
        f"win {vc.get('win', 0)}, tie {vc.get('tie', 0)}, "
        f"loss {vc.get('loss', 0)}, error {vc.get('error', 0)}, "
        f"missing {vc.get('missing', 0)}"
        + (f", skipped {vc['skipped']}" if vc.get("skipped", 0) else "")
        + "."
    )
    out.append(f"Noise floor: {floor_desc}.")
    out.append("")
    if not scored.empty:
        out += ["### By domain", "", _summary(scored, "domain"), ""]
        out += ["### By operation", "", _summary(scored, "operation"), ""]

    def detail(sub: pd.DataFrame) -> str:
        headers = ["case", "operation"]
        headers += ["vs"] if peers else ["method"]
        headers += ["baseline", "candidate", "ratio", "95% CI", "floor"]
        rows = []
        for _, r in sub.iterrows():
            rows.append(
                [
                    str(r["case_id"]),
                    str(r["operation"]),
                    str(r.get("base_method" if peers else "method", "")),
                    _ms(r["base_s"]),
                    _ms(r["cand_s"]),
                    f"{r['ratio']:.3f}",
                    _ci(r),
                    f"{r['floor'] * 100:.0f}%",
                ]
            )
        return _md_table(headers, rows)

    losses = scored[scored["verdict"] == "loss"].sort_values("ratio", ascending=False)
    wins = scored[scored["verdict"] == "win"].sort_values("ratio")
    ties = scored[scored["verdict"] == "tie"].sort_values("ratio", ascending=False)
    out += [f"### Losses ({len(losses)})", ""]
    out += [detail(losses.head(show)) if len(losses) else "None.", ""]
    out += [f"### Wins ({len(wins)}, top {min(show, len(wins))})", ""]
    out += [detail(wins.head(show)) if len(wins) else "None.", ""]
    if show and len(ties):
        out += [f"### Ties ({len(ties)}, slowest {min(show, len(ties))})", ""]
        out += [detail(ties.head(show)), ""]
    bad = df[df["verdict"].isin(["error", "missing", "skipped"])]
    if len(bad):
        out += [f"### Not compared ({len(bad)})", ""]
        out.append(
            _md_table(
                ["case", "operation", "verdict", "note"],
                [
                    [
                        str(r["case_id"]),
                        str(r["operation"]),
                        r["verdict"],
                        str(r.get("note", "")),
                    ]
                    for _, r in bad.iterrows()
                ],
            )
        )
        out.append("")
    return "\n".join(out)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("base", help="Baseline run (dir, results.csv, run id; '+' pools)")
    p.add_argument("cand", nargs="?", help="Candidate run (default: same as base)")
    p.add_argument(
        "--library",
        default="torchfits",
        help="Arm library to compare ('all': every library)",
    )
    p.add_argument("--base-subject", default=None)
    p.add_argument("--cand-subject", default=None)
    p.add_argument(
        "--peers", action="store_true", help="torchfits vs the fastest other library"
    )
    p.add_argument("--noise-floor", type=Path, default=None, help="Per-case floor CSV")
    p.add_argument(
        "--floor-scale", type=float, default=1.5, help="Multiplier on measured floors"
    )
    p.add_argument(
        "--min-effect", type=float, default=0.05, help="Smallest floor (relative)"
    )
    p.add_argument(
        "--min-abs-us", type=float, default=1.0, help="Smaller |Δ| (µs) is a tie"
    )
    p.add_argument("--show", type=int, default=15, help="Rows per detail table")
    p.add_argument("--csv", type=Path, default=None, help="Write per-case verdicts")
    p.add_argument("--markdown", type=Path, default=None, help="Write the report")
    p.add_argument("--write-noise-floor", type=Path, default=None)
    p.add_argument("--fail-on-loss", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    base_run = load_run(args.base)
    same = args.cand is None or args.cand == args.base
    cand_run = base_run if same else load_run(args.cand)
    floor = (
        NoiseFloor.load(
            args.noise_floor, scale=args.floor_scale, minimum=args.min_effect
        )
        if args.noise_floor
        else NoiseFloor.empty(scale=args.floor_scale, minimum=args.min_effect)
    )
    floor_desc = (
        f"{args.noise_floor} x{args.floor_scale}, min {args.min_effect:.0%}"
        if args.noise_floor
        else f"none measured; flat {args.min_effect:.0%}"
    )

    if args.peers:
        subj = _pick_subject(cand_run, args.cand_subject, "cand")
        cand = _arm_table(cand_run, library="torchfits", subject=subj)
        others = cand_run.rows[cand_run.rows["library"] != "torchfits"]
        base = others
        key = PEER_KEY
        title = (
            f"torchfits ({subj or cand_run.label}) vs fastest peer, {cand_run.label}"
        )
        paired = True
        base_run = cand_run
    else:
        library = None if args.library == "all" else args.library
        if same:
            if args.base_subject is None or args.cand_subject is None:
                raise SystemExit(
                    "one run: pass --base-subject and --cand-subject, or --peers"
                )
        bsub = (
            _pick_subject(base_run, args.base_subject, "base")
            if library == "torchfits"
            else None
        )
        csub = (
            _pick_subject(cand_run, args.cand_subject, "cand")
            if library == "torchfits"
            else None
        )
        base = _arm_table(base_run, library=library, subject=bsub)
        cand = _arm_table(cand_run, library=library, subject=csub)
        key = CASE_KEY
        paired = same
        bl = f"{base_run.label}" + (f":{bsub}" if bsub else "")
        cl = f"{cand_run.label}" + (f":{csub}" if csub else "")
        title = f"{cl} vs {bl} ({args.library})"

    # Arms of one interleaved run are compared with the same-session floor;
    # arms of two runs with the cross-session one.
    scope = "within" if paired else "across"
    floor_desc += f"; {scope}-session floors"
    result = compare(
        base_run,
        cand_run,
        base,
        cand,
        key=key,
        floor=floor,
        paired=paired,
        min_abs_s=args.min_abs_us * 1e-6,
    )
    if result.empty:
        raise SystemExit("no cases in common")
    report = render(
        result, title=title, floor_desc=floor_desc, show=args.show, peers=args.peers
    )
    print(report)
    if args.markdown:
        args.markdown.write_text(report + "\n", encoding="utf-8")
    if args.csv:
        result.to_csv(args.csv, index=False)
    if args.write_noise_floor:
        nf = (
            NoiseFloor.load(args.write_noise_floor)
            if args.write_noise_floor.is_file()
            else NoiseFloor.empty()
        )
        scored = result[result["verdict"].isin(["win", "tie", "loss"])]
        for _, r in scored.iterrows():
            nf.merge(
                tuple(str(r.get(k, "")) for k in CASE_KEY),
                symmetric_rel(r["ratio"]),
                scope,
            )
        nf.write(args.write_noise_floor)
        print(
            f"wrote {scope}-session noise floor for {len(scored)} cases "
            f"to {args.write_noise_floor}"
        )
    if args.fail_on_loss:
        bad = result["verdict"].isin(["loss", "error"]).sum()
        if bad:
            print(f"FAIL: {bad} case(s) lost beyond the noise floor or errored")
            return 1
        print("PASS: no loss beyond the noise floor")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
