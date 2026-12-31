"""The private modules of torchfits 1.x, for tests of its C++ binding.

torchfits 1.x binds CFITSIO in ``torchfits._C``, with ``torchfits._core`` for
the part without torch and ``torchfits._cpp`` in front of both. torchfits 2.0
is written in Rust and has none of them. A test that calls one of them has
nothing to check there and skips; a test of what a user sees calls the public
functions instead, and runs with both.

With a 1.x subject nothing here skips: a module that is gone fails the test.
"""

from __future__ import annotations

import importlib
from types import ModuleType

import pytest

from torchfits_harness import subject_at_least

IS_1X = not subject_at_least("2.0")

_REASON = "a test of the C++ binding of torchfits 1.x, which 2.0 does not have"

#: For a test (or, as ``pytestmark``, a module) about the inside of 1.x.
only_1x = pytest.mark.skipif(not IS_1X, reason=_REASON)


def module_1x(name: str) -> ModuleType:
    """Import a private module of 1.x, or skip the calling test with 2.0."""
    if not IS_1X:
        pytest.skip(_REASON)
    return importlib.import_module(name)
