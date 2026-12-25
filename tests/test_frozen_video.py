"""The stream stalls and the last picture is repeated: no throttle, no stuck recovery, then brake (2026-12-19, D14)."""
from types import SimpleNamespace

import pytest

from opbridge.loop.drive import DriveMixin
from opbridge.loop.gates import GatesMixin
from opbridge.sources import LiveFrames
from opbridge.supervisor import SupervisorConfig


class _Car(DriveMixin, GatesMixin):
    def __init__(self, age=0.0, recovering=False, manual=False, out=(0.1, 0.5, 0.0)):
        self.sup, self.frozen, self.out, self.sent = SupervisorConfig(), None, out, []
        self.age = age
        self.frames = SimpleNamespace(age_s=lambda now: self.age)
        self.recovery = SimpleNamespace(active=recovering, reset=self._abort)
        self.turn = SimpleNamespace(manual=manual)
        self.mapper = self.speed_tracker = SimpleNamespace(reset=lambda: None)
        self.sender = SimpleNamespace(send=lambda pad, mode: self.sent.append(pad))
        self.args = SimpleNamespace(game_deadzone=0.0)

    def _abort(self):
        self.recovery.active = False


def _step(car, age, v, active=True):
    car.age = age
    return car._drive_frozen(0.0, v, active)


def test_normal_gaps_do_nothing():
    car = _Car()
    assert not _step(car, 0.2, 15.0) and car.sent == []


def test_throttle_goes_first_and_the_brake_follows():
    car = _Car()
    assert _step(car, 0.4, 10.0)
    assert car.out == (0.1, 0.0, 0.0)  # steering held, throttle off
    _step(car, 1.1, 10.0, active=False)  # openpilot disengaged by the guard
    assert car.out[1] == 0.0 and car.out[2] == pytest.approx(0.35)
    _step(car, 1.0 + 10.0 / 4.0 + 0.1, 10.0, active=False)  # the speed is still the old reading, but the car has stopped
    assert car.out == (0.1, 0.0, 0.0)  # L2 in a stopped car = reverse
    assert not _step(car, 0.0, 0.0, active=False) and car.frozen is None


def test_standing_car_gets_no_pedal_at_all():
    car = _Car(out=(0.0, 0.5, 0.0))
    for age in (0.4, 1.0, 1.5, 5.0):
        assert _step(car, age, 0.03)
        assert car.out[1:] == (0.0, 0.0)


def test_a_reversing_recovery_is_aborted():
    car = _Car(recovering=True, out=(0.6, 0.0, 0.6))
    assert _step(car, 0.4, 2.0)
    assert not car.recovery.active and car.out == (0.0, 0.0, 0.0)


def test_a_braking_aeb_keeps_braking():
    car = _Car(out=(0.0, 0.0, 0.7))
    _step(car, 0.5, 12.0)
    assert car.out[2] == pytest.approx(0.7)


def test_player_driving_is_left_alone():
    assert not _step(_Car(), 3.0, 10.0, active=False)


def test_still_picture_is_not_a_stalled_stream(monkeypatch):
    now = [100.0]
    monkeypatch.setattr("opbridge.sources.time", SimpleNamespace(monotonic=lambda: now[0], sleep=lambda s: now.__setitem__(0, now[0] + s)))
    f = LiveFrames.__new__(LiveFrames)
    f.last_key = f.latest = f._capture_ns = None
    f._arrived = now[0]
    pic = SimpleNamespace(t_source_ns=5, t_capture_ns=0, data="x")  # same content …
    live = [True]

    def read():
        if live[0]:
            pic.t_capture_ns = int(now[0] * 1e9)  # … but the stream keeps delivering
        return SimpleNamespace(**vars(pic))

    f.r = SimpleNamespace(read_latest=read, writer_alive=lambda s: True)
    for _ in range(30):
        f.get(0.045)
    assert f.age_s(now[0]) < 0.05
    live[0] = False
    for _ in range(30):
        f.get(0.045)
    assert f.age_s(now[0]) > 1.0
