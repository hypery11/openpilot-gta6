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
    b.backed = []
    b.recovery = NS(active=False, reset=lambda: None, trigger_turnaround=lambda now, side: b.backed.append((now, side)) or True)
    b.escape_until = b.escape_stop_until = -1e9
    b.red_escapes = []
    b.red_hold = b.crawl_stop = NS(holding=False)
    b.sup = NS(frozen_brake=0.5)
    b.door_threat_since, b.door_threat_t = since, last
    return b


def _at_red(since=8.5, last=10.0):
    b = _jacked(since=since, last=last)
    b.red_hold = NS(holding=True)
    return b


def test_carjack_escape_at_a_red_light_moves_up_a_little_and_stops_again():
    """D88: 0.9 throttle for 1.5 s while RedHold was holding: 24 km/h into crossing traffic, then 60 s in the junction."""
    b = _at_red()
    assert b._carjack_escape(10.1, 0.0) and b.out[1] == 0.9
    assert b._carjack_escape(11.2, 2.5) and b.out[1] == 0.9
    assert b._carjack_escape(11.4, 3.3) and b.out[1] == 0.0 and b.out[2] == 0.5  # 1.2 s, then the brake
    assert b.sender.sent[-1].l2 > 0 and b.sender.sent[-1].r2 == 0
    assert b._carjack_escape(12.0, 1.2) and b.out[2] == 0.5
    assert not b._carjack_escape(12.2, 0.5)  # standing: no L2 (reverse), RedHold goes on
    assert b.escape_stop_until < 12.2
    assert not b._carjack_escape(12.3, 1.5)  # ... and it does not come back


def test_carjack_escape_at_a_red_light_never_brakes_for_long():
    b = _at_red()  # a speed misread in the dark never falls: L2 would reverse the car
    b._carjack_escape(10.1, 0.0)
    assert b._carjack_escape(12.0, 5.0) and b.out[2] == 0.5
    assert not b._carjack_escape(14.0, 5.0)


def test_carjack_escape_at_a_red_light_at_most_twice():
    b = _at_red()
    for t in (10.1, 20.1):
        b.door_threat_since, b.door_threat_t = t - 1.5, t
        assert b._carjack_escape(t, 0.0)
        b._carjack_escape(t + 2.0, 0.0)
    b.door_threat_since, b.door_threat_t = 28.6, 30.1
    assert not b._carjack_escape(30.1, 0.0)  # 6-7 m nearer to the line already: next is the crossing traffic
    b.door_threat_since, b.door_threat_t = 118.6, 120.1
    assert b._carjack_escape(120.1, 0.0)  # another light


def test_carjack_escape_while_route_following_waits_stops_again_too():
    b = _jacked()
    b.crawl_stop = NS(holding=True)
    b._carjack_escape(10.1, 0.0)
    assert b._carjack_escape(11.4, 3.3) and b.out[2] == 0.5


def test_carjack_escape_without_a_light_drives_on():
    b = _jacked()
    b._carjack_escape(10.1, 0.0)
    assert b._carjack_escape(11.5, 4.0) and b.out[1] == 0.9
    assert not b._carjack_escape(11.7, 5.0)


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


def test_carjack_escape_backs_away_when_the_way_ahead_is_blocked():
    truck = NS(name="truck", gap_m=0.0, box=(0.55, 0.3, 0.95, 0.8))
    b = _jacked(obs=truck, obs_t=10.0)
    assert not b._carjack_escape(10.1, 0.0)  # never forward into the truck: the reverse recovery takes over
    assert b.backed == [(10.1, 0.01)] and not b.sender.sent
    assert not b._carjack_escape(10.2, 0.0) and len(b.backed) == 1  # once per 10 s
    left = _jacked(obs=NS(name="truck", gap_m=0.0, box=(0.05, 0.3, 0.45, 0.8)), obs_t=10.0)
    left._carjack_escape(10.1, 0.0)
    assert left.backed == [(10.1, -0.01)]


def test_carjack_escape_does_not_back_away_without_a_reason():
    truck = NS(name="truck", gap_m=0.0)
    busy = _jacked(obs=truck, obs_t=10.0)
    busy.recovery.active = True  # a recovery is already running
    passer = _jacked(obs=truck, obs_t=10.0, since=9.5)  # someone walking past
    cop = _jacked(obs=truck, obs_t=10.0)
    cop.police_t = 5.0
    free = _jacked()  # nothing ahead: drives off forward as before
    for b in (busy, passer, cop, free):
        b._carjack_escape(10.1, 0.0)
        assert not b.backed
    assert free.sender.sent[-1].r2 > 0


def test_carjack_escape_does_not_lunge_at_people_further_ahead():
    people = _jacked(obs=NS(name="person", gap_m=9.3, box=(0.45, 0.4, 0.5, 0.6)), obs_t=10.0)
    assert not people._carjack_escape(10.1, 0.0) and not people.sender.sent and len(people.backed) == 1
    car = _jacked(obs=NS(name="car", gap_m=9.3), obs_t=10.0)
    assert car._carjack_escape(10.1, 0.0) and car.sender.sent[-1].r2 > 0  # a car that far away: enough room
    far = _jacked(obs=NS(name="person", gap_m=20.0), obs_t=10.0)
    assert far._carjack_escape(10.1, 0.0)


def test_carjack_escape_keeps_the_real_red_hold():
    """The same order as in run.py: RedHold is not updated while the car moves up, and goes on holding afterwards."""
    from opbridge.supervisor import RedHold

    b = _jacked(since=None)
    b.red_hold = RedHold()
    dt, v, t, hold = 0.05, 0.0, 10.0, []
    while t < 30.0:
        if t >= b.escape_stop_until:
            b.red_hold.update(t, v, True, v < 0.5, 0.0, t, False)
        if 14.0 <= t < 15.2:  # somebody walks up and stands at the door
            b.door_threat_since, b.door_threat_t = 13.5, t
        if not b._carjack_escape(t, v):
            b.out = (0.0, 0.0 if b.red_hold.holding else 0.5, 0.0)
        v = max(0.0, v + dt * (3.5 * b.out[1] - 11.0 * b.out[2] - (1.5 if b.out[1] == 0.0 else 0.0)))  # letting go brakes too
        hold.append((t, v, b.red_hold.holding))
        t += dt
    moved = [h for h in hold if h[1] > 0.5]
    assert 1.0 < moved[-1][0] - moved[0][0] < 3.5 and 2.0 < sum(h[1] * dt for h in hold) < 6.0
    assert all(h[2] for h in hold if h[0] > 10.1) and hold[-1][1] == 0.0


def test_carjack_escape_counts_a_red_light_still_in_view():
    """D208: after two move-ups at red the backing-away recovery disengaged openpilot and RedHold let go; the next escape
    drove off into the junction at red although the light was still in view."""
    b = _jacked()
    b.red_light_t = 9.0  # seen 1.1 s ago, nothing holding any more
    assert b._carjack_escape(10.1, 0.0) and b.out[1] == 0.9
    assert b._carjack_escape(11.4, 3.3) and b.out[1] == 0.0 and b.out[2] == 0.5  # moves up only, then brakes
    b = _jacked()
    b.red_light_t = 9.0
    b.red_escapes = [5.0, 7.0]  # both move-ups used
    assert not b._carjack_escape(10.1, 0.0)  # stays: running the red is worse (D88, D95)
    b = _jacked()
    b.red_light_t = 0.0  # last red 10 s ago: gone
    b._carjack_escape(10.1, 0.0)
    assert b._carjack_escape(11.5, 4.0) and b.out[1] == 0.9
