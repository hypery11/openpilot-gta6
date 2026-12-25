"""RouteFollower fill_m: the minimap draws the route only from some distance away, the rest is a straight fill from the car
(FollowConfig.fill_aim, 2026-12-22)."""
import numpy as np

from opbridge.turnassist import FollowConfig, RouteFollower


def _fill_path(first_x: float, first_y: float, line_y: float | None = None) -> np.ndarray:
    """Straight fill from the car to (first_x, first_y), then the drawn line straight ahead at y = line_y (default first_y)."""
    ly = first_y if line_y is None else line_y
    n = int(np.hypot(first_x, first_y))
    fill = np.stack([np.linspace(0.0, first_x, n, endpoint=False), np.linspace(0.0, first_y, n, endpoint=False)], axis=1)
    line = np.stack([np.arange(first_x, first_x + 40.0, 1.0), np.full(40, ly)], axis=1)
    return np.vstack([fill, line])


def _steer(path, fill_m: float, cfg: FollowConfig | None = None, v: float = 4.0, steps: int = 40):
    f = RouteFollower(cfg or FollowConfig(smith=False))
    out = None
    for i in range(steps):
        out = f.step(i * 0.05, path, v, fill_m=fill_m)
    return f, out


def test_long_fill_aims_at_the_first_drawn_point():
    p = _fill_path(12.0, -8.0)  # drawn line starts 14.4 m away, 34 deg to the right
    d = float(np.hypot(12.0, -8.0))
    f_old, _ = _steer(p, 0.0)
    f_new, _ = _steer(p, d)
    assert f_old.corner  # the 34 deg fill alone switched corner mode on
    assert not f_new.corner  # the drawn line itself is straight
    assert f_new.info["look"] >= d - 0.5
    assert f_new.info["look"] > f_old.info["look"] + 5.0
    assert abs(f_new.kappa) < 0.5 * abs(f_old.kappa)  # same direction, far gentler
    assert np.sign(f_new.kappa) == np.sign(f_old.kappa) == -1.0  # both toward the right
    assert f_new.info["fill"] == round(d, 1)


def test_short_fill_changes_nothing():
    p = _fill_path(2.4, -0.8)  # the usual 2-3 m under the arrow: look-ahead is longer anyway
    f_old, out_old = _steer(p, 0.0)
    f_new, out_new = _steer(p, 2.5)
    assert f_old.info["look"] == f_new.info["look"]
    assert out_old == out_new
    assert f_old.corner == f_new.corner


def test_switch_off():
    p = _fill_path(12.0, -8.0)
    _, out_old = _steer(p, 0.0)
    _, out_off = _steer(p, 14.4, FollowConfig(smith=False, fill_aim=False))
    assert out_old == out_off


def test_fill_kept_with_the_carried_line():
    """No line for a moment (doubtful arrow): the last line is carried along, and so is its fill."""
    p = _fill_path(12.0, -8.0)
    d = float(np.hypot(12.0, -8.0))
    f = RouteFollower(FollowConfig())
    for i in range(20):
        f.step(i * 0.05, p, 4.0, fill_m=d)
    f.step(20 * 0.05, None, 4.0, fill_m=0.0)
    assert f.info.get("fill") == round(d, 1)
