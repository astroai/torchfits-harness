"""Timing worker for ``bench_ab.py``: one process per torchfits subject.

The coordinator starts this module with a subject's interpreter (a venv that
holds that subject's wheel, or this env for the installed subject) and drives
it over stdin/stdout with one JSON object per line:

- ``{"op": "hello"}`` -> interpreter, torchfits version/path, library versions
- ``{"op": "prepare", "case": id, "lib": name, "warmup": n}`` -> build the
  call, run ``n`` untimed warmup calls, reply with a per-call estimate
- ``{"op": "time", "case": id, "lib": name, "n": k}`` -> ``k`` timed calls
  (and, when the call has a ``metrics`` hook, one metrics dict per call;
  with ``TFH_AB_RUSAGE=1``, each call's minor and major page faults too,
  read with getrusage outside the timed interval)

A factory that raises ``SkipArm`` gets ``{"ok": false, "skip": reason}``.
- ``{"op": "quit"}``

Protocol replies go to the real stdout; everything else printed during a call
is sent to stderr so it cannot corrupt the stream.
"""

from __future__ import annotations

import gc
import json
import os
import platform
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def _versions(libs: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
    }
    for lib in libs:
        try:
            from benchmarks.comparators import COMPARATORS
            from benchmarks.comparators import version as comparator_version

            if lib in COMPARATORS and lib not in ("astropy", "fitsio"):
                out[lib] = comparator_version(lib)
                continue
        except Exception:
            pass
        try:
            from benchmarks.remote.tools import tool_version

            tv = tool_version(lib)
            if tv is not None:
                out[lib] = tv
                continue
        except Exception:
            pass
        try:
            mod = __import__(lib)
            out[lib] = getattr(mod, "__version__", "?")
            if lib == "torchfits":
                out["torchfits_file"] = mod.__file__
        except Exception as exc:  # pragma: no cover - reported to coordinator
            out[lib] = f"unavailable: {type(exc).__name__}: {exc}"
    try:
        import torch

        out["torch"] = torch.__version__
        out["torch_threads"] = torch.get_num_threads()
    except Exception:
        pass
    return out


def _faults() -> tuple[int, int]:
    import resource

    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_minflt, r.ru_majflt


def main() -> int:
    fixtures = Path(sys.argv[1])
    rusage = os.environ.get("TFH_AB_RUSAGE", "").strip() == "1"
    libs = sys.argv[2].split(",") if len(sys.argv) > 2 else ["torchfits"]
    proto = sys.stdout
    sys.stdout = sys.stderr

    threads = os.environ.get("TORCHFITS_BENCH_THREADS", "").strip()
    if threads:
        import torch

        torch.set_num_threads(int(threads))

    from benchmarks.ab_cases import SkipArm, registry

    by_id = {c.case_id: c for c in registry()}
    scratch = Path(tempfile.mkdtemp(prefix="torchfits_ab_"))
    calls: dict[tuple[str, str], Callable[[], Any]] = {}

    def reply(obj: dict[str, Any]) -> None:
        proto.write(json.dumps(obj) + "\n")
        proto.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        op = req.get("op")
        try:
            if op == "hello":
                reply({"ok": True, "versions": _versions(libs)})
            elif op == "prepare":
                key = (req["case"], req["lib"])
                case = by_id[req["case"]]
                tmp = scratch / f"{req['case']}_{req['lib']}"
                tmp.mkdir(parents=True, exist_ok=True)
                try:
                    fn = case.impls[req["lib"]](fixtures, tmp)
                except SkipArm as exc:
                    reply({"ok": False, "skip": str(exc)})
                    continue
                calls[key] = fn
                before = getattr(fn, "before", None)
                n = max(1, int(req.get("warmup", 1)))
                spent = 0.0
                for _ in range(n):
                    if before is not None:
                        before()
                    t0 = time.perf_counter()
                    fn()
                    spent += time.perf_counter() - t0
                reply({"ok": True, "est_s": spent / n})
            elif op == "time":
                fn = calls[(req["case"], req["lib"])]
                before = getattr(fn, "before", None)
                probe = getattr(fn, "metrics", None)
                samples: list[float] = []
                metrics: list[dict[str, float]] = []
                gc.collect()
                gc.disable()
                try:
                    for _ in range(max(1, int(req["n"]))):
                        if before is not None:
                            before()
                        f0 = _faults() if rusage else None
                        t0 = time.perf_counter()
                        fn()
                        samples.append(time.perf_counter() - t0)
                        m = probe() if probe is not None else {}
                        if f0 is not None:
                            f1 = _faults()
                            m = {**m, "minflt": f1[0] - f0[0], "majflt": f1[1] - f0[1]}
                        if m:
                            metrics.append(m)
                finally:
                    gc.enable()
                out: dict[str, Any] = {"ok": True, "samples": samples}
                if metrics:
                    out["metrics"] = metrics
                reply(out)
            elif op == "release":
                fn = calls.pop((req["case"], req["lib"]), None)
                close = getattr(fn, "close", None)
                if close is not None:
                    close()
                gc.collect()
                reply({"ok": True})
            elif op == "quit":
                reply({"ok": True})
                break
            else:
                reply({"ok": False, "error": f"unknown op {op!r}"})
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            reply({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    calls.clear()
    shutil.rmtree(scratch, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
