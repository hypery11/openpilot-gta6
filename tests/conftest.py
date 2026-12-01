"""Shared test helpers.

Some regression tests use frames captured from the game. Those frames are not part of the public
source tree (they are game footage), so the tests skip cleanly when the files are absent.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

DATA = Path(__file__).with_name("data")
ROOT = Path(__file__).resolve().parents[1]


def game_frame(name: str):
    """Load tests/data/<name> as BGR, or skip the test when the private capture is not present."""
    import cv2

    p = DATA / name
    if not p.exists():
        pytest.skip(f"private game capture tests/data/{name} not present")
    im = cv2.imread(str(p))
    assert im is not None, name
    return im


def require_file(path: Path, why: str) -> Path:
    if not path.exists():
        pytest.skip(f"{why}: {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path} not present")
    return path


def pytest_configure(config):
    config.addinivalue_line("markers", "realtime: real-time performance test (frame rates, latency); "
                                       "skipped on shared CI runners, run on a Mac with scripts/check.sh")


def pytest_collection_modifyitems(config, items):
    """Shared CI VMs are much slower than a real Mac: real-time performance tests (frame rates, latency) only give false failures there, so skip them; logic tests still run.
    OPGTA6_REALTIME_TESTS=1 forces them to run on CI too."""
    if os.environ.get("CI") != "true" or os.environ.get("OPGTA6_REALTIME_TESTS") == "1":
        return
    skip = pytest.mark.skip(reason="real-time performance test: CI runners are too slow; run scripts/check.sh on a Mac")
    for item in items:
        if "realtime" in item.keywords:
            item.add_marker(skip)
