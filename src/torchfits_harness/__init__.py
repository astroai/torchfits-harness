"""Evaluation package for an installed torchfits subject.

This tree does not build torchfits or vendor CFITSIO, and torchfits is not a
dependency: install the subject with ``pixi run subject <wheel-or-spec>``.
"""

from __future__ import annotations


def subject() -> str:
    """Return the imported torchfits version and file path."""
    import torchfits

    return f"{torchfits.__version__} {torchfits.__file__}"


def subject_version():
    """The installed torchfits version as a ``packaging`` ``Version``.

    Development builds of the next release keep the last release's version
    string until the release commit bumps it, so a 1.4.0 development build
    reports ``1.3.3``. Such a build is recognised by the public names 1.4.0
    adds (``torchfits.TruncatedFITSError``, ``torchfits.write_subset``) and
    reported as ``1.4.0.dev0``.
    """
    from packaging.version import Version

    import torchfits

    version = Version(torchfits.__version__)
    if version < Version("1.4.0.dev0") and all(
        hasattr(torchfits, name) for name in ("TruncatedFITSError", "write_subset")
    ):
        return Version("1.4.0.dev0")
    return version


def subject_at_least(release: str) -> bool:
    """True when the subject is *release* or newer (its development builds
    included: ``subject_at_least("1.4.0")`` holds for a 1.4.0 dev build)."""
    from packaging.version import Version

    return subject_version() >= Version(f"{Version(release).base_version}.dev0")
