"""Shared test helpers.

Some regression tests use frames captured from the game. Those frames are not part of the public
source tree (they are game footage), so the tests skip cleanly when the files are absent.
"""

from __future__ import annotations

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
