"""Safety guards in opbridge/loop/drive.py that sit between the recovery state machine and the pad."""

from types import SimpleNamespace as NS

from opbridge.loop.drive import DriveMixin
from opgta6.control.recovery import RecoveryOutput


class Bridge(DriveMixin):
    def __init__(self, obs=None, obs_t=0.0, arrow_deg=0.0, bike=False, on_foot=False, foot_since=None):
        self.aeb = NS(obs=obs, obs_t=obs_t)
        self.arrow = (0.0, arrow_deg)
        self.args = NS(bike=bike, drive=True)
        self.on_foot = on_foot
        self.foot_since = foot_since

    def _cam_misaligned(self, now, deg):
        return abs(self.arrow[1]) > deg


FWD = RecoveryOutput("forward", steer=-0.95, throttle=0.3)


def test_recovery_forward_stops_for_a_person_ahead():
    b = Bridge(obs=NS(name="person", gap_m=4.0), obs_t=10.0)
    out = b._rec_front_guard(FWD, 10.2, 1.5)
    assert out.throttle == 0.0 and out.brake > 0 and out.steer == FWD.steer
    # standing still: no L2 (that would reverse)
    assert b._rec_front_guard(FWD, 10.2, 0.0).brake == 0.0


def test_recovery_forward_ignores_far_or_stale_or_rear_view_obstacles():
    assert Bridge(obs=NS(name="person", gap_m=12.0), obs_t=10.0)._rec_front_guard(FWD, 10.2, 1.0) is FWD
    assert Bridge(obs=NS(name="car", gap_m=4.0, how="ground"), obs_t=10.0)._rec_front_guard(FWD, 10.2, 1.0) is FWD  # cars only < 3 m
    assert Bridge(obs=NS(name="person", gap_m=2.0), obs_t=9.0)._rec_front_guard(FWD, 10.2, 1.0) is FWD  # stale
    assert Bridge(obs=NS(name="person", gap_m=2.0), obs_t=10.0, arrow_deg=150.0)._rec_front_guard(FWD, 10.2, 1.0) is FWD
    rev = RecoveryOutput("reverse", steer=0.9, brake=0.6)
    assert Bridge(obs=NS(name="person", gap_m=2.0), obs_t=10.0)._rec_front_guard(rev, 10.2, 1.0) is rev


def test_bike_fall_latches_only_after_a_sudden_stop():
    import time

    now = time.monotonic()
    fs = now - 3.0
    b = Bridge(bike=True, foot_since=fs)
    b._speed_hist = [(fs - 0.5, 6.0), (fs - 0.2, 4.0), (fs, 0.0)]  # hit something: 6 m/s to 0 within 0.5 s
    b.v_abs = 0.0
    assert b._maybe_on_foot(now)
    assert b._maybe_on_foot(now + 5.0)  # latched while the "on foot" stretch lasts
    b.foot_since = None
    assert not b._maybe_on_foot(now + 6.0)

    soft = Bridge(bike=True, foot_since=fs)  # openpilot braking to a stop: still slow in the last 0.6 s
    soft._speed_hist = [(fs - 2.0, 6.0), (fs - 1.0, 2.5), (fs - 0.5, 1.2), (fs, 0.0)]
    soft.v_abs = 0.0
    assert not soft._maybe_on_foot(now)

    still = Bridge(bike=True, foot_since=fs)  # standing still at the start (rider read as on foot at night)
    still.v_abs = 0.0
    assert not still._maybe_on_foot(now)

    car = Bridge(bike=False, foot_since=fs)
    car._speed_hist = [(fs - 0.3, 6.0)]
    car.v_abs = 0.0
    assert not car._maybe_on_foot(now)



def test_recovery_forward_trusts_only_ground_contact_for_vehicles():
    # a "car" measured by width under our own roof line is usually our own truck bed
    assert Bridge(obs=NS(name="car", gap_m=0.5, how="width"), obs_t=10.0)._rec_front_guard(FWD, 10.2, 1.0) is FWD
    assert Bridge(obs=NS(name="car", gap_m=1.5, how="ground"), obs_t=10.0)._rec_front_guard(FWD, 10.2, 1.0).throttle == 0.0
    # people count however they were measured (feet hidden by the bonnet)
    assert Bridge(obs=NS(name="person", gap_m=3.0, how="top"), obs_t=10.0)._rec_front_guard(FWD, 10.2, 1.0).throttle == 0.0


class _Sender:
    def __init__(self):
        self.sent = []

    def send(self, pad, flags):
        self.sent.append(pad)


def _jacked(obs=None, obs_t=0.0, since=8.5, last=10.0):
    b = Bridge(obs=obs, obs_t=obs_t)
    b.sender = _Sender()
    b.recovery = NS(active=False, reset=lambda: None)
    b.escape_until = -1e9
    b.door_threat_since, b.door_threat_t = since, last
    return b


def test_carjack_escape_drives_off_when_someone_is_at_the_door():
    b = _jacked()
    assert b._carjack_escape(10.1, 0.0)
    assert b.sender.sent[-1].r2 > 0 and b.sender.sent[-1].l2 == 0 and b.out[1] == 0.9
    assert b._carjack_escape(11.0, 2.0)  # keeps going for 1.5 s ...
    assert not _jacked(since=None)._carjack_escape(12.0, 5.0)  # ... then hands back


def test_carjack_escape_never_drives_into_something_ahead_or_while_moving():
    assert not _jacked(obs=NS(name="car", gap_m=5.0), obs_t=10.0)._carjack_escape(10.1, 0.0)
    assert not _jacked(obs=NS(name="person", gap_m=3.0), obs_t=10.0)._carjack_escape(10.1, 0.0)
    assert not _jacked()._carjack_escape(10.1, 6.0)  # already driving: nobody pulls the door
    assert not _jacked(since=9.5)._carjack_escape(10.1, 0.0)  # seen for only 0.6 s: someone walking past
    stuck = _jacked()
    stuck.gave_up_until = 9.0  # the stuck recovery just gave up: driving forward would only hit things
    assert not stuck._carjack_escape(10.1, 0.0)
    assert not _jacked(last=9.0)._carjack_escape(10.1, 0.0)  # not seen any more


def test_carjack_escape_never_runs_from_the_police():
    cop = _jacked()
    cop.police_t = 5.0  # a police car with its lights on 5 s ago
    assert not cop._carjack_escape(10.1, 0.0)
    wanted = _jacked()
    wanted.wanted_since = 8.0
    assert not wanted._carjack_escape(10.1, 0.0)
