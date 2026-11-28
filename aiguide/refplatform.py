"""Reference platform of the numbers printed in the book.

Floating-point results of the experiments (training runs, tree splits, timing)
are reproducible bit for bit only on one platform: the same hardware family,
operating system, BLAS and libm. The book's numbers were produced on
macOS / arm64 with the libraries pinned in pyproject.toml. On another platform
(for example the Linux container of Appendix A) the algorithms are the same but
the last digits, and for chaotic training runs more than that, can differ.

`reference_numbers` marks a test that asserts such platform-bound numbers.
Off the reference platform it is skipped with a reason that starts with
REFPLATFORM; tools/run_tests.py reports these separately and never counts
them as passed.
"""
import os
import platform
import unittest

REFERENCE = ("Darwin", "arm64")
REASON = "REFPLATFORM: absolute numbers are verified only on " + "/".join(REFERENCE)


def current() -> tuple:
    """(system, machine). AIGUIDE_PLATFORM="Linux/x86_64" overrides it, to test this mechanism."""
    forced = os.environ.get("AIGUIDE_PLATFORM")
    return tuple(forced.split("/", 1)) if forced else (platform.system(), platform.machine())


def on_reference() -> bool:
    return current() == REFERENCE


def reference_numbers(obj):
    """Decorator for a test method or class that asserts platform-bound numbers."""
    return unittest.skipUnless(on_reference(), REASON)(obj)
