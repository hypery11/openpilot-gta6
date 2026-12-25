"""The virtual camera follows only a share of small arrow angles (they are mostly wrong), and all of large ones."""
from types import SimpleNamespace

import numpy as np
import pytest

from opbridge.loop import camera
from opbridge.navinstr import camera_turn


def test_small_angles_count_a_quarter():
    assert camera_turn(0.0) == 0.0
    assert camera_turn(2.0) == pytest.approx(0.5)
    assert camera_turn(-4.0) == pytest.approx(-1.0)


def test_large_angles_count_fully():
    assert camera_turn(12.0) == pytest.approx(12.0)
    assert camera_turn(-20.0) == pytest.approx(-20.0)


def test_no_jump_and_never_backwards():
    a = np.arange(-25.0, 25.01, 0.1)
    z = np.array([camera_turn(float(x)) for x in a])
    d = np.diff(z)
    assert (d > 0).all()
    assert d.max() < 0.35  # 0.1 deg more arrow never turns the picture by more than 0.35 deg
    assert np.allclose(z, -z[::-1])


class Cam(camera.CameraMixin):
    def __init__(self, mode="on"):
        self.args, self.rec_phase, self.vyaw, self.frame_id = SimpleNamespace(vcam_yaw=mode), None, 0.0, 0


def drive(cam, monkeypatch, angle, n=40):
    monkeypatch.setattr(camera, "arrow_heading_luma", lambda y: angle)
    for _ in range(n):
        out = cam._vcam_yaw(np.zeros((1620, 8), np.uint8))
        cam.frame_id += 1
    return out


def test_bridge_uses_the_share(monkeypatch):
    assert drive(Cam(), monkeypatch, 2.0) == pytest.approx(0.5, abs=0.01)
    assert drive(Cam(), monkeypatch, 15.0) == pytest.approx(15.0, abs=0.1)


def test_unreadable_turned_away_or_off_gives_no_turn(monkeypatch):
    cam = Cam()
    drive(cam, monkeypatch, 8.0)
    assert abs(drive(cam, monkeypatch, None)) < 0.01
    assert abs(drive(cam, monkeypatch, 120.0)) < 0.01
    assert drive(Cam("off"), monkeypatch, 8.0) == 0.0
    cam.rec_phase = "reverse"
    assert drive(cam, monkeypatch, 8.0) == 0.0
