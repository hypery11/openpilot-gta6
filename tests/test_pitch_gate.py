"""The camera pitch calibration keeps openpilot from engaging only until openpilot has driven (opbridge/loop/gates.py: _pitch_block)."""
from types import SimpleNamespace

from opbridge.autopitch import AutoPitch
from opbridge.loop.gates import GatesMixin


class Gate(GatesMixin):
    def __init__(self):
        self.ap = AutoPitch(6.5)
        self.args = SimpleNamespace(vcam_autopitch=True)
        self.packer = SimpleNamespace(src_pitch_deg=6.5)


def _correcting():
    g = Gate()
    g.ap.first_t, g.ap.state, g.ap.step_t = 100.0, "correcting", 103.0
    return g


def test_waits_while_the_first_correction_runs():
    assert _correcting()._pitch_block(104.0)


def test_no_waiting_once_openpilot_has_driven():
    """2026-12-20, D80: 8 s of route following on a straight road because of a correction of 0.3 deg"""
    g = _correcting()
    g.ap.driven = True
    assert not g._pitch_block(104.0)


def test_another_car_starts_again():
    g = _correcting()
    g.ap.driven = True
    g.ap.reset()
    assert not g.ap.driven
    g.ap.first_t, g.ap.state, g.ap.step_t = 200.0, "correcting", 203.0
    assert g._pitch_block(204.0)


def _run(ap, still, seconds, slope, t0=100.0, pitch=7.0):
    for i in range(int(seconds * 20)):
        pitch = ap.add(t0 + i * 0.05, slope, still, pitch) or pitch
    return pitch


def test_standing_before_a_rise_does_not_turn_the_camera_once_openpilot_has_driven():
    """2026-12-20, D84: 115 s at a standstill moved the pitch from 7.0 to 9.5 deg"""
    ap = AutoPitch(6.5)
    ap.driven = True
    assert _run(ap, True, 60, -0.8) == 7.0


def test_standing_still_corrects_a_large_error_before_the_first_drive():
    assert abs(_run(AutoPitch(6.5), True, 2.5, -1.5, pitch=6.5) - 7.5) < 1e-9


def test_standing_correction_before_the_first_drive_stays_within_1_deg_and_then_counts_as_settled():
    """2026-12-23, D176: standing slope -1.45 to -1.8 deg took 6.5 -> 9.5 deg and a 30 s wait; driving brought it back to 7.1"""
    g = Gate()
    p = 6.5
    for k, slope in enumerate((-1.75, -1.80, -1.45)):
        out = _fill(g.ap, 100.0 + 3 * k, slope, still=True, pitch=p)
        p = out if out is not None else p
    assert abs(p - 7.5) < 1e-9
    assert g.ap.state == "converged" and g.ap.at_limit
    assert not g._pitch_block(110.0)  # no waiting for 30 s


def test_moving_calibration_may_still_go_beyond_the_standing_bound():
    ap = AutoPitch(6.5)
    assert _fill(ap, 0.0, -1.75, still=True) == 7.5
    new = _fill(ap, 10.0, -1.0, still=False, n=45, pitch=7.5)
    assert new is not None and abs(new - 7.8) < 1e-9


def test_still_corrects_while_moving_after_openpilot_has_driven():
    ap = AutoPitch(6.5)
    ap.driven = True
    assert 7.0 < _run(ap, False, 5, -0.5) <= 7.3


def _fill(ap, t0, slope, still, pitch=6.5, n=25, dt=0.1):
    """up to n samples of one slope, dt apart from t0; returns the first new pitch add() gives, or None."""
    for i in range(n):
        out = ap.add(t0 + i * dt, slope, still, pitch)
        if out is not None:
            return out
    return None


def test_small_standing_slope_before_driving_is_close_enough():
    """2026-12-23: standing slopes before the first drive went up 82 times and down 4 times; D131 stood 18 s, 6.5 -> 8.08 deg"""
    ap = AutoPitch(6.5)
    assert _fill(ap, 0.0, -0.45, still=True) is None
    assert ap.state == "converged"


def test_large_standing_error_is_still_corrected_before_pulling_away():
    ap = AutoPitch(6.5)
    assert _fill(ap, 0.0, -1.4, still=True) == 7.5  # at most 1 deg per standing step
    assert ap.state == "correcting"


def test_moving_calibration_keeps_its_fine_threshold():
    ap = AutoPitch(6.5)
    new = _fill(ap, 0.0, -0.45, still=False, n=45)
    assert new is not None and abs(new - (6.5 + 0.6 * 0.45)) < 1e-6


def test_gate_opens_after_one_small_standing_window():
    g = Gate()
    _fill(g.ap, 100.0, -0.4, still=True)
    assert not g._pitch_block(102.5)
