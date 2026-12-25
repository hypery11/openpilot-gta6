"""The set speed follows the true speed although a tall vehicle's camera makes everything look slower (2026-12-19, lifted pickup)."""
import pytest

from opbridge import routeodo
from opbridge.routeodo import TrueSpeedRatio


def drive(r, true, est, seconds, t=0.0, left=5000.0, misread=0):
    """Readings 4 per second in steps of 10 m, like the game shows them."""
    for k in range(int(seconds * 20)):
        t += 0.05
        left -= true * 0.05
        r.add_est(t, est)
        if k % 5 == 0:
            n = k // 5
            r.add_gt(t, 5.0 if misread and n % misread == 0 else round(left / 10.0) * 10.0)
    return t, left


@pytest.mark.parametrize("misread", [0, 9])
def test_learns_the_pickup(misread):
    r = TrueSpeedRatio()
    t, left = drive(r, 22.0, 15.0, 11.0, misread=misread)
    assert r.ratio == 1.0
    drive(r, 22.0, 15.0, 20.0, t, left, misread)
    assert r.ratio == pytest.approx(22.0 / 15.0, rel=0.06)


@pytest.mark.parametrize("true, est", [(16.0, 16.0), (14.0, 16.0), (18.0, 16.0), (17.0, 2.8), (9.0, 16.0)])
def test_leaves_the_set_speed_alone(true, est):
    """Right estimate, small errors, a failed estimate at night, a detour (distance falls slowly): never faster, never guessed."""
    r = TrueSpeedRatio()
    drive(r, true, est, 60.0)
    assert r.ratio == 1.0


def test_one_odd_window_is_not_enough():
    r = TrueSpeedRatio()
    t, left = drive(r, 16.0, 16.0, 24.5)
    t, left = drive(r, 25.0, 16.0, 12.0, t, left)
    drive(r, 16.0, 16.0, 24.5, t, left)
    assert r.ratio == 1.0


def test_recovers_after_a_change_to_a_low_car():
    r = TrueSpeedRatio()
    t, left = drive(r, 22.0, 15.0, 40.0)
    assert r.ratio > 1.3
    drive(r, 16.0, 16.0, 40.0, t, left)
    assert r.ratio == 1.0


def test_getting_back_in_keeps_the_ratio_until_measured():
    """Mostly the same car again; a lower one drives slower than set for two windows, never faster."""
    r = TrueSpeedRatio(1.5)
    r.reset()
    assert r.ratio == 1.5
    t, left = drive(r, 11.0, 11.0, 20.0)
    assert r.ratio == 1.5
    drive(r, 11.0, 11.0, 10.0, t, left)
    assert r.ratio == 1.0


def test_remembered_over_a_restart(tmp_path, monkeypatch):
    """D35: without it every start drove the pickup at 80 for 25-110 s."""
    monkeypatch.setattr(routeodo, "STATE", tmp_path / "speed_scale.json")
    assert routeodo.load_ratio() == 1.0
    routeodo.save_scale(0.8542)
    routeodo.save_ratio(1.55)
    assert (routeodo.load_scale(), routeodo.load_ratio(), routeodo.load_ratio("sim")) == (0.8542, 1.55, 1.0)
    assert TrueSpeedRatio(routeodo.load_ratio()).set_speed(60.0) == 39.0
    for bad in (0.4, 1.1, 2.5):
        routeodo.save_ratio(bad)
        assert routeodo.load_ratio() == 1.0 == TrueSpeedRatio(bad).ratio


def test_a_new_route_is_not_speed():
    r = TrueSpeedRatio()
    t, _ = drive(r, 16.0, 16.0, 6.0)
    for start in (4000.0, 3000.0, 2000.0, 1000.0):  # the route gets shorter in jumps
        t, _ = drive(r, 16.0, 16.0, 6.0, t, start)
    assert r.ratio == 1.0


@pytest.mark.parametrize("kph, ratio, want", [(60.0, 1.0, 60.0), (60.5, 1.0, 60.5), (None, 1.5, None), (81.0, 2.0, 40.0), (60.0, 1.47, 41.0)])
def test_set_speed_can_be_reached_with_the_buttons(kph, ratio, want):
    r = TrueSpeedRatio()
    r.ratio = ratio
    assert r.set_speed(kph) == want


def _dark_motorway(r, seconds, t=0.0, left=9000.0, true=16.0, up=0.35, sure_when_up=True):
    """The flow works only for a part `up` of every second and reads 0 or nothing in between (2026-12-20, D41)."""
    for k in range(int(seconds * 20)):
        t += 0.05
        left -= true * 0.05
        works = (k % 20) < 20 * up
        r.add_est(t, true if works else (None if k % 2 else 0.0), works and sure_when_up)
        if k % 5 == 0:
            r.add_gt(t, round(left / 10.0) * 10.0)
    return t, left


def test_flow_dropouts_do_not_lower_the_set_speed():
    """D41: 1.45 learned in a car whose true ratio was 1.0, set speed 60 -> 41 in fast traffic."""
    r = TrueSpeedRatio()
    _dark_motorway(r, 90.0, up=0.7, sure_when_up=False)
    assert r.ratio == 1.0
    trusting = TrueSpeedRatio()
    trusting.max_doubt = 9.0
    _dark_motorway(trusting, 90.0, up=0.7, sure_when_up=False)
    assert trusting.ratio > 1.2  # without the rule the same readings give the wrong ratio


def test_doubtful_windows_may_still_lower_the_ratio():
    """A dropout only makes the ratio too high, so a low one is true: another car on a dark road."""
    r = TrueSpeedRatio(1.5)
    t = left = None
    t, left = 0.0, 9000.0
    for k in range(40 * 20):
        t += 0.05
        left -= 0.8
        r.add_est(t, 16.0, False)
        if k % 5 == 0:
            r.add_gt(t, round(left / 10.0) * 10.0)
    assert r.ratio == 1.0


def test_no_reading_at_all_counts_as_doubt():
    r = TrueSpeedRatio()
    for k in range(40):
        r.add_est(k * 0.05, None, True)
    assert r.doubt == 0.0
    r.add_est(5.0, 10.0, True)  # nothing for 3 s
    assert r.doubt == pytest.approx(5.0 - 39 * 0.05)
