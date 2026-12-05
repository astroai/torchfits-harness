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


def _without_trunc0(fn):
    """Run *fn* with ``os.ftruncate(fd, 0)`` skipped on an already empty
    file: the staging copy's fresh-file truncation, minus its ext4 effect."""
    real = os.ftruncate

    def ftruncate(fd: int, length: int) -> None:
        if length == 0 and os.fstat(fd).st_size == 0:
            return
        real(fd, length)

    os.ftruncate = ftruncate
    try:
        return fn()
    finally:
        os.ftruncate = real


def _close_flush(src: Path, work: Path, rounds: int) -> None:
    """Copy one file into a new file with and without ``ftruncate(fd, 0)``.

    On ext4 (``auto_da_alloc``, the default) truncating a file to length 0
    makes its next ``close()`` start writeback of the data written since,
    which a fresh file created without truncation does not do.
    """
    print("\nmount options of the temp dir:", _sh(f"findmnt -no OPTIONS -T {work}"))
    size = src.stat().st_size
    out = work / "flush"
    res: dict[str, tuple[list[float], list[float]]] = {
        "create": ([], []),
        "create+ftruncate0": ([], []),
    }
    for _ in range(rounds):
        for how, (total, close) in res.items():
            out.unlink(missing_ok=True)
            t0 = time.perf_counter()
            s = os.open(src, os.O_RDONLY)
            d = os.open(out, os.O_WRONLY | os.O_CREAT, 0o644)
            if how.endswith("ftruncate0"):
                os.ftruncate(d, 0)
            done = 0
            while done < size:
                done += os.sendfile(d, s, done, size - done)
            os.close(s)
            t1 = time.perf_counter()
            os.close(d)
            t2 = time.perf_counter()
            total.append(t2 - t0)
            close.append(t2 - t1)
    print(f"--- copy {size} bytes into a new file, then close ({rounds} rounds)")
    for how, (total, close) in res.items():
        print(
            f"{how:20s} total median {statistics.median(total) * 1e3:7.2f} ms"
            f"   close median {statistics.median(close) * 1e3:7.2f} ms"
        )
    out.unlink(missing_ok=True)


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
        "torchfits_no_trunc0": lambda d: _without_trunc0(lambda: tfa.stage_dir(src, d)),
        "cp": lambda d: subprocess.run(["cp", "-r", str(src), str(d)], check=True),
        "shutil": lambda d: shutil.copytree(src, d),
    }
    times: dict[str, list[float]] = {a: [] for a in arms}
    for _ in range(args.rounds):
        for arm, fn in arms.items():
            d = dest()
            if arm.startswith("torchfits"):
                tfa.clear(None)
            t0 = time.perf_counter()
            fn(d)
            times[arm].append(time.perf_counter() - t0)
    for arm, ts in times.items():
        print(
            f"{arm:10s} median {statistics.median(ts) * 1e3:8.2f} ms  min {min(ts) * 1e3:8.2f} ms"
        )

    _close_flush(src / NAMES[0], work, args.rounds)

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
        # Which calls are slow, on which files: every file syscall of one
        # more stage, with its duration and fd paths; lines over 1 ms.
        d = dest()
        code = code.replace(str(work / "dest" / "out"), str(d))
        trace = work / "strace_T.txt"
        files = "openat,close,unlink,unlinkat,rename,renameat,renameat2,link,linkat,ftruncate,sendfile,copy_file_range,fsync,fdatasync,flock"
        subprocess.run(
            ["strace", "-f", "-T", "-y", "-e", f"trace={files}", "-o", str(trace)]
            + [sys.executable, "-c", code],
            check=False,
        )
        print("\n--- strace -T -y, file syscalls of one stage taking over 1 ms")
        for line in trace.read_text().splitlines():
            if line.rstrip().endswith(">") and "<" in line:
                try:
                    secs = float(line.rsplit("<", 1)[1].rstrip(">"))
                except ValueError:
                    continue
                if secs > 0.001:
                    print(line[:300])
        # The whole syscall sequence of the first thread that copied a file.
        full = work / "strace_all.txt"
        d = dest()
        subprocess.run(
            ["strace", "-f", "-T", "-y", "-o", str(full), sys.executable, "-c", code],
            check=False,
        )
        lines = full.read_text().splitlines()
        copier = next((ln.split()[0] for ln in lines if "sendfile(" in ln), None)
        print(f"\n--- strace -T -y, every syscall of copy thread {copier}")
        if copier is not None:
            noise = (
                "futex",
                "mmap",
                "munmap",
                "mprotect",
                "rt_sig",
                "gettid",
                "rseq",
                "set_robust",
                "madvise",
            )
            mine = [ln for ln in lines if ln.split()[0] == copier]
            for ln in [ln for ln in mine if not any(n in ln for n in noise)][:200]:
                print(ln[:300])
        cache = Path(
            os.environ.get("TORCHFITS_CACHE_DIR")
            or Path.home() / ".cache" / "torchfits"
        )
        print("\n--- torchfits cache dir", cache)
        print(_sh(f"du -sh {cache} 2>/dev/null; find {cache} -type f | head -20"))
    else:
        print("\n(strace not installed)")
    shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
