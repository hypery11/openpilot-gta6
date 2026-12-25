"""Braked so long that the car must be standing: L2 goes off, in this game it would reverse (2026-12-20, D83)."""

import pytest

from opbridge.loop.drive import DriveMixin
from opbridge.supervisor import StandsUnderBrake

# D83, 18.45-21.1 s: (seconds, speed read in m/s, throttle, brake). No optical flow at all; the car stood after about 0.6 s of braking
D83 = [(18.45, 0.0, 0.49, 0.0), (18.65, 0.13, 0.49, 0.0), (18.85, 0.83, 0.0, 0.6), (19.05, 0.89, 0.0, 0.6), (19.25, 0.95, 0.0, 0.6),
       (19.45, 1.01, 0.0, 0.6), (19.65, 1.07, 0.0, 0.7), (19.85, 1.14, 0.0, 0.7), (20.05, 1.19, 0.0, 0.7), (20.25, 0.94, 0.0, 0.7),
       (20.45, 0.99, 0.0, 0.7), (20.65, 1.04, 0.0, 0.7), (20.85, 1.10, 0.0, 0.7), (21.05, 0.50, 0.0, 0.7)]


def run(s, rows, dt=0.01):
    """The rows held until the next one. Returns the times at which the rule was on."""
    on = []
    for (t0, v, thr, brk), (t1, *_) in zip(rows, rows[1:]):
        for i in range(round((t1 - t0) / dt)):
            if s.update(t0 + i * dt, v, thr, 0.0 if s.on else brk, None):
                on.append(t0 + i * dt)
    return on


def test_d83_lets_go_of_the_brake_before_the_car_swings_round():
    on = run(StandsUnderBrake(), D83)
    assert 19.5 < on[0] < 20.0, "the heading began to change at 19.5 s and had turned by 100 deg at 23 s"
    assert on[-1] > 21.0, "and it stays off while the reading goes on jumping"


@pytest.mark.parametrize("v0", [1.0, 3.0, 8.0, 17.0, 28.0])
@pytest.mark.parametrize("read", [0.5, 1.0])
@pytest.mark.parametrize("brk", [0.15, 0.35, 0.7])
def test_never_lets_go_while_the_car_still_rolls(v0, read, brk):
    """No flow, the speed read at half of the truth, and brakes 20 % weaker than the model: still on until the car stands."""
    from opbridge.state import pedal_decel

    s, v, t = StandsUnderBrake(), v0, 0.0
    for _ in range(120):
        s.update(t, v * read, 0.3, 0.0, None)
        t += 0.01
    t_on = t
    while v > 0.0:
        assert not s.update(t, v * read, 0.0, brk, None), f"let go at {v:.1f} m/s"
        v += 0.01 * (0.8 * pedal_decel(0.0, brk) if t - t_on > 0.45 else 0.0)
        t += 0.01


def test_flow_that_sees_the_car_moving_wins():
    s = StandsUnderBrake()
    for i in range(600):
        assert not s.update(i * 0.01, 0.6, 0.0, 0.5, 8.0)


def test_throttle_ends_it():
    s = StandsUnderBrake()
    run(s, D83)
    assert s.on
    for i in range(25):
        s.update(21.06 + i * 0.01, 0.5, 0.3, 0.0, None)
    assert s.on
    for i in range(10):
        s.update(21.32 + i * 0.01, 0.5, 0.3, 0.0, None)
    assert not s.on


def test_light_brake_taps_never_add_up():
    s = StandsUnderBrake()
    for i in range(6000):
        assert not s.update(i * 0.01, 5.0, 0.0, 0.5 if i % 100 < 40 else 0.0, None)


class _Car(DriveMixin):
    def __init__(self, rec_phase=""):
        self.stands, self.rec_phase, self.out, self.v_flow_raw = StandsUnderBrake(), rec_phase, (0.0, 0.0, 0.7), None


def test_reversing_out_of_a_jam_keeps_its_l2(capsys):
    car = _Car(rec_phase="reverse")
    for i in range(400):
        car._watch_stand(i * 0.01, 1.0)
    assert not car.stands.on
    car = _Car()
    for i in range(400):
        car._watch_stand(i * 0.01, 1.0)
    assert car.stands.on and capsys.readouterr().out.count("L2 off") == 1, "said once, not a hundred times a second"


def test_the_log_has_it():
    import inspect

    from opbridge.loop import recorder

    assert '"stands"' in inspect.getsource(recorder)
