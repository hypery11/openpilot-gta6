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


BROKEN = """#!/bin/sh
case "$*" in *--revision2*) a='[{"text": "MAP", "conf": 1.0, "box": [0, 0, 1, 1]}]' ;; *) a='{"error": "CRImageReaderError error 1."}' ;; esac
while read -r p; do echo "$a"; done
"""


def _broken(tmp_path, monkeypatch):
    fake = tmp_path / "recognizer"
    fake.write_text(BROKEN)
    fake.chmod(0o755)
    monkeypatch.setattr(ocr, "ensure_binary", lambda: fake)
    monkeypatch.delenv("OPGTA6_OCR_REVISION", raising=False)


def test_an_error_is_told_and_the_older_model_takes_over(tmp_path, monkeypatch, capfd):
    """2027-01-02: macOS could not load the current model (neural engine), each answer was an error, and the tools took it for a screen
    without text: the open map was "closed", the touchpad was pressed and the game ran on"""
    _broken(tmp_path, monkeypatch)
    o = ocr.Ocr()
    assert [t.text for t in o.read(np.zeros((64, 64, 3), np.uint8))] == ["MAP"]
    assert capfd.readouterr().err.count("CRImageReaderError error 1.") == 1
    o.close()


def test_the_older_model_can_be_asked_for(tmp_path, monkeypatch, capfd):
    _broken(tmp_path, monkeypatch)
    monkeypatch.setenv("OPGTA6_OCR_REVISION", "2")
    o = ocr.Ocr()
    assert o.read(np.zeros((64, 64, 3), np.uint8)) and not capfd.readouterr().err
    o.close()


def test_the_warm_up_picture_has_something_to_read():
    assert ocr._warm_up_picture().max() == 255
