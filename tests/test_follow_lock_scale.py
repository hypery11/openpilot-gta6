"""RouteFollower.lock_scale: full-lock curvature shrinks with speed (lateral gains table). 2026-12-23 D224: the follower
used its low-speed full lock at 60 km/h."""
from opbridge.turnassist import FollowConfig, RouteFollower

TABLE_V = [0.0, 3.0, 5.0, 7.5, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0]
TABLE_G = [0.17, 0.17, 0.17, 0.17, 0.1521, 0.1002, 0.0696, 0.0516, 0.0409, 0.0309]


def _scale(v):
    import numpy as np
    return float(np.interp(abs(v), TABLE_V, TABLE_G)) / TABLE_G[0]


def _settled_stick(f, kappa, v):
    f.v_now = v
    u = 0.0
    for _ in range(200):
        u = f._stick(kappa, 0.05)
    return u


def test_low_speed_unchanged():
    a, b = RouteFollower(FollowConfig()), RouteFollower(FollowConfig())
    b.lock_scale = _scale
    for v in (0.0, 2.0, 5.0, 7.5):
        assert abs(_settled_stick(a, 0.05, v) - _settled_stick(b, 0.05, v)) < 1e-9


def test_more_stick_at_speed_and_smaller_prediction():
    a, b = RouteFollower(FollowConfig()), RouteFollower(FollowConfig())
    b.lock_scale = _scale
    ua, ub = _settled_stick(a, 0.02, 16.7), _settled_stick(b, 0.02, 16.7)
    assert ub > ua > 0.0  # the car turns less per stick at 60 km/h: more stick for the same curvature
    b.t_prev = 1.0
    b.u = 0.5
    b._stick(1.0, 0.05)  # full request, stick at 0.5 + slew
    a.t_prev = 1.0
    a.u = 0.5
    a.v_now = 16.7
    a._stick(1.0, 0.05)
    assert b.hist[-1][1] < a.hist[-1][1]  # Smith predictor expects less turning from the same stick at speed
