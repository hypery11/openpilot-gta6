"""Route following with the steering response of the small car as measured against its true heading (2026-12-20): straight up to a
corner, then 90 degrees. With the values the online identification had learned from the chase camera the stick swings on the way."""
import math

import numpy as np

from opbridge.turnassist import FollowConfig, RouteFollower

DT = 0.05


def _line(straight_m: float, side: int, r: float = 5.0) -> np.ndarray:
    a = np.arange(0, math.pi / 2, 0.1)
    p = np.concatenate([np.stack([np.arange(0, straight_m - r, 0.5), np.zeros(len(np.arange(0, straight_m - r, 0.5)))], 1),
                        np.stack([straight_m - r + r * np.sin(a), r - r * np.cos(a)], 1),
                        np.stack([np.full(90, straight_m), r + np.arange(0, 45, 0.5)], 1)])
    return p * [1, side]


def _drive(cfg: FollowConfig, side: int, off: float, gain: float, lag_s: float):
    """Returns (how often the stick changes sides beyond 0.3 before the corner, farthest from the line in m)."""
    line, f = _line(26.0, side), RouteFollower(cfg)
    x, y, psi, r, v, n = 0.0, off, 0.0, 0.0, 2.8, int(round(lag_s / DT))
    eff, sent, path, sticks, far = [0.0] * (n + 1), (0.0, 0.0), None, [], 0.0
    for i in range(240):
        if i % 2 == 0:
            co, si, d = math.cos(psi), math.sin(psi), line - [x, y]
            q = np.stack([d[:, 0] * co + d[:, 1] * si, -d[:, 0] * si + d[:, 1] * co], 1)
            path = q[int(np.argmin(np.hypot(*d.T))):][:40]
        u, *sent = f.step(i * DT, path, v, pedals=tuple(sent))
        eff.append(f.effect(u))
        r += (eff[-1 - n] * gain * v - r) * DT / 0.1
        psi -= r * DT
        v = max(0.0, v + (3.0 * sent[0] - 0.25 - 0.3 * v - 6.0 * sent[1]) * DT)
        x, y = x + v * math.cos(psi) * DT, y + v * math.sin(psi) * DT
        if x < 19.0:
            sticks.append(u)
        far = max(far, float(np.min(np.hypot(*(line - [x, y]).T))))
    z = np.sign(sticks) * (np.abs(sticks) > 0.3)
    return int((np.diff(z[z != 0]) != 0).sum()), far


def _all(predict_s=None, plant_gain=None):
    out = []
    for gain, lag in ((1.45, 0.5), (1.75, 0.3)):
        for side in (-1, 1):
            for off in (-1.5, 1.5):
                cfg = FollowConfig() if predict_s is None else FollowConfig(predict_s=predict_s, plant_gain=plant_gain)
                out.append(_drive(cfg, side, off, gain, lag))
    return out


def test_no_swinging_on_the_way_to_the_corner():
    ours = _all()
    assert max(n for n, _ in ours) <= 1 and max(far for _, far in ours) < 2.2
    learned = _all(1.17, 0.99)  # D80: five changes of side in 5 s
    assert max(n for n, _ in learned) >= 2 and sum(n for n, _ in learned) > 2 * sum(n for n, _ in ours)


def test_the_prediction_covers_the_delay_and_not_one_step_more():
    c = FollowConfig()
    f = RouteFollower(c)
    for i in range(40):
        f.hist.append((i * DT, -0.1, 0.0))
    assert len(f._pending(2.0, 4.0)) == round(c.predict_s / DT)
