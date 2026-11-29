from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# The harness package lives in src/. Torchfits is the installed wheel, not this
# tree, and pixi does not install it: `pixi run subject <wheel>` does.
try:
    import torchfits  # noqa: E402
    from torchfits.cache import CACHE_ENV_SENTINELS  # noqa: E402
except ModuleNotFoundError as exc:
    if exc.name != "torchfits":
        raise
    torchfits = None
    CACHE_ENV_SENTINELS = ()

NO_SUBJECT = (
    "torchfits not installed: run `pixi run subject <wheel-or-spec>` "
    "(or `pixi run subject-local` to build ../torchfits)"
)


def _subject_line() -> str:
    if torchfits is None:
        return "torchfits subject: NOT INSTALLED"
    return f"torchfits subject: {torchfits.__version__} {torchfits.__file__}"


def pytest_report_header(config):
    return _subject_line()


def pytest_collectreport(report):
    # A module that imports torchfits at top level fails collection; stop there
    # with the instruction instead of a wall of ImportErrors.
    if (
        torchfits is None
        and report.failed
        and "No module named 'torchfits'" in str(report.longrepr)
    ):
        pytest.exit(NO_SUBJECT, returncode=4)


def pytest_collection_modifyitems(config, items):
    # Only tests marked `independent` (layout, docs, manifests) run without it.
    if torchfits is None and any(
        item.get_closest_marker("independent") is None for item in items
    ):
        pytest.exit(NO_SUBJECT, returncode=4)


# Several CACHE_ENV_SENTINELS (KUBERNETES_SERVICE_HOST, K_SERVICE, WEBSITE_SITE_NAME, ...)
# leak into dev sandboxes and shared CI pods, where torchfits environment detection would
# otherwise mis-classify the env as "cloud" / "hpc". The autouse fixture below clears the
# FULL allowlist (single source of truth: CACHE_ENV_SENTINELS imported above from
# torchfits.cache) before every test so each test starts from a clean env and can opt
# into its expected profile by setenv'ing the relevant sentinel. Tests that explicitly
# opt in (e.g. monkeypatch.setenv SLURM_JOB_ID for hpc tests, AWS_EXECUTION_ENV for cloud
# tests) still work because monkeypatch.setenv runs AFTER the fixture's delenv pass.
@pytest.fixture(autouse=True)
def _clear_env_profile(monkeypatch):
    for var in CACHE_ENV_SENTINELS:
        monkeypatch.delenv(var, raising=False)
    yield


# -- TORCHFITS_HARNESS_VERIFY_WRITES=1: fitsverify every torchfits write ------
#
# Plan §H7: every file a harness test writes through torchfits must pass
# fitsverify with zero errors. With the variable set, the public writers are
# wrapped for the session; after each successful call the written local file
# is checked at once (before a test can corrupt it on purpose), and the
# session fails when any had errors. `pixi run verify-writes` runs the
# writing tests this way.

_WRITERS = {
    "torchfits": (
        "write",
        "write_tensor",
        "write_subset",
        "insert_hdu",
        "replace_hdu",
        "delete_hdu",
        "write_checksums",
    ),
    "torchfits.table": (
        "write",
        "append_rows",
        "insert_rows",
        "update_rows",
        "delete_rows",
        "insert_column",
        "replace_column",
        "rename_columns",
        "drop_columns",
    ),
}
_VERIFY_FAILURES: list[str] = []
_VERIFIED: list[int] = [0]


def _fitsverify_errors(path):
    import re
    import shutil
    import subprocess

    exe = shutil.which("fitsverify")
    r = subprocess.run([exe, "-q", str(path)], capture_output=True, text=True)
    if "verification OK" in r.stdout:
        return 0, r.stdout
    m = re.search(r"(\d+) warnings? and (\d+) errors?", r.stdout)
    return (int(m.group(2)) if m else -1), r.stdout + r.stderr


def _wrap_writer(fn, label):
    import functools
    import os

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        out = fn(*args, **kwargs)
        path = kwargs.get("path", args[0] if args else None)
        if isinstance(path, (str, os.PathLike)) and os.path.isfile(path):
            _VERIFIED[0] += 1
            errors, report = _fitsverify_errors(path)
            if errors:
                _VERIFY_FAILURES.append(f"{label}({path}): {report.strip()[-300:]}")
        return out

    return wrapper


@pytest.fixture(autouse=True, scope="session")
def _verify_torchfits_writes():
    import os
    import shutil

    if (
        os.environ.get("TORCHFITS_HARNESS_VERIFY_WRITES") != "1"
        or torchfits is None
        or shutil.which("fitsverify") is None
    ):
        yield
        return
    import importlib

    mp = pytest.MonkeyPatch()
    for mod_name, names in _WRITERS.items():
        mod = importlib.import_module(mod_name)
        for name in names:
            fn = getattr(mod, name, None)
            if fn is not None:
                mp.setattr(mod, name, _wrap_writer(fn, f"{mod_name}.{name}"))
    yield
    mp.undo()


def pytest_sessionfinish(session, exitstatus):
    if _VERIFY_FAILURES and session.exitstatus == 0:
        session.exitstatus = 1


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    """Name the subject and say how many tests skipped for an unfetched corpus.

    The header is suppressed under ``-q``, which every task uses, so the subject
    is repeated here. The corpus is gitignored, so on a fresh clone those skips
    are expected; the line keeps them from passing for real coverage.
    """
    if config.get_verbosity() < 0:
        terminalreporter.write_line(_subject_line())
    if _VERIFIED[0]:
        terminalreporter.write_line(
            f"fitsverify: {_VERIFIED[0]} torchfits-written file(s) checked, "
            f"{len(_VERIFY_FAILURES)} with errors"
        )
        for line in _VERIFY_FAILURES:
            terminalreporter.write_line("  " + line)
    skipped = terminalreporter.stats.get("skipped", [])
    missing = [
        report
        for report in skipped
        if "is not present; run `pixi run corpus-fetch" in str(report.longrepr)
    ]
    if missing:
        terminalreporter.write_line(
            f"{len(missing)} test(s) skipped: corpus files not fetched "
            "(`pixi run corpus-fetch` for the CI tier, "
            "`pixi run corpus-fetch-full` for everything)"
        )


# -- An in-process HTTP server for remote-read tests (tests/fits_http.py) -----


@pytest.fixture
def fits_http(monkeypatch, tmp_path):
    """Start ``FitsHTTPServer``s for one test, through public API only.

    ``fits_http({"/a.fits": body}, **options)`` returns a started server. The
    SSRF guard accepts loopback and every torchfits disk cache lives under
    ``tmp_path`` for the test; the servers stop at teardown.
    """
    from fits_http import FitsHTTPServer, allow_loopback, isolate_caches

    allow_loopback(monkeypatch)
    isolate_caches(monkeypatch, tmp_path)
    servers = []

    def start(files=None, **options):
        server = FitsHTTPServer(files, **options).start()
        servers.append(server)
        return server

    yield start
    for server in servers:
        server.stop()
