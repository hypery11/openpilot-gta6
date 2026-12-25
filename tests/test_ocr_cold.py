"""The long time limit of the text recognizer lasts until it has really read text (tools/ocr.py)."""
import numpy as np
import pytest

from tools import ocr


@pytest.mark.parametrize("answer, cold", [("[]", True), ('[{"text": "MAP", "conf": 1.0, "box": [0, 0, 1, 1]}]', False)])
def test_only_text_ends_the_cold_start(tmp_path, monkeypatch, answer, cold):
    """2026-12-20: warmed up with a black picture, every real picture then ran into the 3 s limit and nothing was ever read"""
    fake = tmp_path / "recognizer"
    fake.write_text(f"#!/bin/sh\nwhile read -r p; do echo '{answer}'; done\n")
    fake.chmod(0o755)
    monkeypatch.setattr(ocr, "ensure_binary", lambda: fake)
    o = ocr.Ocr()
    assert o.cold is cold
    o.read(np.zeros((64, 64, 3), np.uint8))
    assert o.cold is cold
    o.close()


def test_the_warm_up_picture_has_something_to_read():
    assert ocr._warm_up_picture().max() == 255
