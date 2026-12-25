"""Route following gives more throttle when the car does not get faster (2026-12-19, D28: stopped on a ramp, reversed into the car behind)."""
import numpy as np
import pytest

from opbridge.turnassist import RouteFollower
from opgta6.control.recovery import RecoveryConfig, StuckRecovery

PATH = np.stack([np.arange(0.0, 40.0), np.zeros(40)], axis=1)


def _drive(need, v0, s=12.0, gain=9.0, wall=False, boost=True, held=None, rec=None):
    """need: throttle that just holds the speed. Returns speeds, throttles and when the stuck recovery would have started."""
    f, v, out, stuck, thr_d = RouteFollower(), v0, [], None, [0.0] * 4
    if not boost:
        f.cfg.boost_per_s = f.cfg.speed_lead_s = 0.0  # as it was on that day
    for i in range(int(s / 0.05)):
        t = 0.05 * i
        _, thr, brk = f.step(t, PATH, v)
        if held is not None and held[0] <= t < held[1]:
            thr = 0.0
            f.release_boost()
        if rec is not None and stuck is None and rec.update(t, engaged=True, throttle_cmd=thr, v_est=v, k_target=0.0) is not None:
            stuck = t
        thr_d = [*thr_d[1:], thr]  # 0.2 s of delay
        v = 0.0 if wall else max(0.0, v + 0.05 * (gain * (thr_d[0] - need) - 6.0 * brk))
        out.append((t, v, thr))
    return np.array(out), stuck


@pytest.mark.parametrize("need", [0.32, 0.38, 0.44])
def test_drives_up_a_ramp_that_used_to_stop_it(need):
    old, stuck = _drive(need, 3.5, boost=False, rec=StuckRecovery())
    assert old[-1, 1] < 1.5 and (need < 0.38 or stuck is not None)
    new, stuck = _drive(need, 3.5, rec=StuckRecovery())
    assert stuck is None and new[:, 1].min() > 0.3 and new[-60:, 1].min() > 1.8
    assert new[:, 2].max() <= 0.5 + 1e-9


@pytest.mark.parametrize("need", [0.38, 0.44])
def test_starts_on_the_ramp(need):
    new, stuck = _drive(need, 0.0, rec=StuckRecovery())
    assert stuck is None and new[-60:, 1].min() > 1.8


@pytest.mark.parametrize("need, gain", [(0.12, 9.0), (0.12, 14.0), (0.2, 6.0)])
def test_flat_road_is_not_driven_faster(need, gain):
    for v0 in (0.0, 3.5):
        new, _ = _drive(need, v0, gain=gain)
        old, _ = _drive(need, v0, gain=gain, boost=False)
        assert new[:, 1].max() < max(old[:, 1].max(), 13.0 / 3.6) + 0.5


def test_a_wall_still_counts_as_stuck():
    new, stuck = _drive(0.1, 0.0, wall=True, rec=StuckRecovery())
    assert stuck is not None and stuck < RecoveryConfig().stuck_time_s + 0.5


def test_nothing_is_saved_up_while_something_holds_the_car():
    held, _ = _drive(0.12, 0.0, s=8.0, held=(0.0, 6.0))
    fresh, _ = _drive(0.12, 0.0, s=2.0)
    after = held[held[:, 0] >= 5.999]
    assert after[:3, 2].max() <= 0.3  # nothing stored
    assert after[:20, 1].max() == pytest.approx(fresh[:20, 1].max(), abs=0.1)  # pulls away like any other start
