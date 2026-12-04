"""Profile ``torchfits.stage`` of a directory against cp and shutil (a CI probe).

Reproduces the remote lane's ``fs_stage_large_files`` case outside bench_ab:
the ci tier's four large files (~55 MB, hard-linked into one directory as the
case does) staged into a fresh directory under the system temp dir, with
torchfits' in-process caches cleared before each call and its disk cache
left as the case leaves it. Prints the host (CPU, kernel, filesystems), the
interleaved timings, a cProfile of one cold ``stage`` call and, when
``strace`` is installed, a syscall summary of one call in a fresh process:

    pixi run -e remote python scripts/profile_stage.py [--rounds N]
"""

from __future__ import annotations

import argparse
import cProfile
import os
import pstats
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.remote import tf_adapter as tfa  # noqa: E402

DATA = ROOT / "benchmarks_data" / "remote"
NAMES = ("big_f32.fits", "big_rice.fits", "mef.fits", "table.fits")


def _sh(cmd: str) -> str:
    return subprocess.run(
        cmd, shell=True, capture_output=True, text=True
    ).stdout.strip()


def _source() -> Path:
    if not (DATA / "ci" / "manifest.json").exists():
        subprocess.run(
            [
                sys.executable,
                "-m",
                "benchmarks.remote.datasets",
                "--tier",
                "ci",
                "--out",
                str(DATA),
            ],
            check=True,
            cwd=ROOT,
        )
    src = DATA / ".ci-large"
    src.mkdir(exist_ok=True)
    for name in NAMES:
        if not (src / name).exists():
            os.link(DATA / "ci" / name, src / name)
    return src


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rounds", type=int, default=20)
    args = ap.parse_args()

    src = _source()
    work = Path(tempfile.mkdtemp(prefix="torchfits_stage_profile_"))
    import torchfits

    print("torchfits", torchfits.__version__, "python", sys.version.split()[0])
    print(_sh("uname -r"))
    print(_sh("lscpu | grep -E '^(Model name|CPU\\(s\\))'"))
    print(_sh(f"df -T {src} {work} | cat"))
    print("payload bytes:", sum((src / n).stat().st_size for n in NAMES))

    def dest() -> Path:
        d = work / "dest"
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir()
        return d / "out"

    arms = {
        "torchfits": lambda d: tfa.stage_dir(src, d),
        "cp": lambda d: subprocess.run(["cp", "-r", str(src), str(d)], check=True),
        "shutil": lambda d: shutil.copytree(src, d),
    }
    times: dict[str, list[float]] = {a: [] for a in arms}
    for _ in range(args.rounds):
        for arm, fn in arms.items():
            d = dest()
            if arm == "torchfits":
                tfa.clear(None)
            t0 = time.perf_counter()
            fn(d)
            times[arm].append(time.perf_counter() - t0)
    for arm, ts in times.items():
        print(
            f"{arm:10s} median {statistics.median(ts) * 1e3:8.2f} ms  min {min(ts) * 1e3:8.2f} ms"
        )

    d = dest()
    tfa.clear(None)
    prof = cProfile.Profile()
    prof.enable()
    tfa.stage_dir(src, d)
    prof.disable()
    stats = pstats.Stats(prof)
    print("\n--- cProfile, one cold stage, by cumulative time")
    stats.sort_stats("cumulative").print_stats(30)
    print("--- by own time")
    stats.sort_stats("tottime").print_stats(20)

    if shutil.which("strace"):
        d = dest()
        code = (
            "import sys; sys.path.insert(0, %r); "
            "from benchmarks.remote import tf_adapter as t; "
            "from pathlib import Path; t.stage_dir(Path(%r), Path(%r))"
        ) % (str(ROOT), str(src), str(d))
        out = work / "strace.txt"
        subprocess.run(
            ["strace", "-f", "-c", "-w", "-o", str(out), sys.executable, "-c", code],
            check=False,
        )
        print(
            "\n--- strace -c -w (wall time per syscall), one stage in a fresh process"
        )
        print(out.read_text())
    else:
        print("\n(strace not installed)")
    shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
