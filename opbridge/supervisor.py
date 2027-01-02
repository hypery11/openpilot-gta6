"""opbridge decision timing: when to switch to route following, how long to wait, how
long to pause after giving up, how far the camera may drift before R3 pulls it back.

All of it lives in the [supervisor] section of the settings (opbridge/settings.py); editing configs/opbridge.local.toml
takes effect while driving, and `--set supervisor.parked_wait_s=8` works for
A/B. Used in: opbridge/run.py, opbridge/loop/drive.py, nav.py, gates.py.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from opbridge.state import pedal_decel


@dataclass
class SupervisorConfig:
    # after unstuck recovery (opgta6/control/recovery.py) tries too often
    # within window_s and gives up: stay disengaged this long before retrying
    give_up_pause_s: float = 15.0
    # when disengaging because of no lane, camera drift or wrong-way, first brake to a stop in the current
    # direction for this long (2026-11-20: letting go let the car coast at 26 km/h into grass and a wall)
    brake_hold_s: float = 4.0
    # openpilot quits on its own (excessiveActuation, commIssue) while we still want to
    # drive: brake to a stop for this long (2026-11-20: coasted 15 s with nobody in control)
    op_fault_brake_s: float = 6.0
    # The car already rolls when the bridge starts and openpilot has not sent anything yet: brake (2026-12-19, D15: coasted at 23 km/h
    # for 4.4 s, over the median and into the oncoming lanes). Faster than start_roll_mps for start_roll_s
    start_roll_mps: float = 2.0
    start_roll_s: float = 0.4
    # Route following let go because openpilot sees a lane, but openpilot is not driving after this long: follow the route
    # again (2026-12-19, D17: nobody drove for 6.6 s at 27 km/h, the car rolled over the curb onto the sidewalk)
    handover_s: float = 1.0
    # Stream stalled, the last picture is repeated (2026-12-19, D14: 2.2 s while the bridge pressed R2 0.5 at a picture that
    # did not move, then took the car for stuck and reversed into traffic)
    frozen_ease_s: float = 0.35  # no new picture for this long: throttle off, steering held, stuck recovery aborted
    frozen_stop_s: float = 1.0  # …for this long: disengage and brake
    frozen_brake: float = 0.35  # L2
    # Expected deceleration at that L2 (m/s²), rather too high: the speed cannot be seen, and L2 in a stopped car = reverse
    frozen_decel: float = 4.0
    # engaged and stopped where no lane is visible (dirt slope, middle of an intersection)
    # this long, with a route → switch to route following (2026-11-20 run 13: kept waiting)
    stall_to_route_s: float = 6.0
    # stopped and openpilot cannot engage (parking lot, farm, off road) this long, with a route → switch to route following
    noengage_to_route_s: float = 8.0
    # route line missing this long while route following → abandon this turn / route following
    route_lost_s: float = 4.0
    # route behind the car (U-turn needed) this long before doing a K-turn
    route_behind_s: float = 1.0
    # max K-turns within kturn_window_s (prevents turning around in place forever)
    kturn_max: int = 5
    kturn_window_s: float = 60.0
    # no U-turns in traffic; drive straight ahead this long instead: openpilot takes over once it sees a lane, and GTA
    # re-plans the route (2026-11-22 run 93: a K-turn in traffic hit
    # the car alongside → its driver got out and started a fight)
    go_forward_s: float = 12.0
    # openpilot engaged within this long → assume we are in traffic (no U-turn)
    traffic_after_engaged_s: float = 20.0
    # route following blocked by a stopped obstacle this long before reversing around it: cars queueing
    # at an intersection will move (measured: reversing after 2.5 s left the car crooked in traffic)
    parked_wait_s: float = 15.0
    # just handed over because "openpilot is blocked by a stopped obstacle": go around
    # after this long (2026-11-21: 25 s + 15 s before reversing started, too long)
    parked_wait_handoff_s: float = 3.0
    # route following keeps the car while the GPS line this far ahead (real metres) points more than this many degrees away from
    # where the car is heading (GatesMixin._route_elsewhere)
    handover_route_m: float = 12.0
    handover_route_deg: float = 30.0
    # route seen on the minimap within this long → still counts as having a route
    route_memory_s: float = 180.0
    # no lane lines for this long → treat as an unmarked road, limit to --unmarked-kph
    # (2026-11-20 run 18: drove into a vegetable patch on a farm track at cruise speed)
    no_lines_s: float = 3.0
    # wrong-way recovery back to the right side makes no progress this
    # long → give up, mute wrong-way detection for wrong_way_mute_s
    wrong_way_stuck_s: float = 15.0
    wrong_way_mute_s: float = 30.0
    # camera (minimap arrow angle) off the rear of the car by more than this many degrees: engagement not allowed
    cam_gate_deg: float = 12.0
    # when stopped, press R3 to pull the camera back behind the car at this offset
    # (2026-11-20 run 20: at 24° off, neither side acted; stuck for 2 minutes)
    cam_reset_deg_stopped: float = 25.0
    # route following: press R3 at this offset; engaged: disengage after 1 s at
    # this offset (with the camera facing sideways openpilot is not seeing ahead)
    cam_reset_deg_driving: float = 35.0
    # route following: R3 turns the camera to the back for 0.6 s, and AEB and the lane finder with it, so not for the lag of
    # the chase camera in a sharp turn (106 of 130 resets since 2026-12-19 evening were at 35-60 deg): at once only from here
    # on, or when it stays beyond cam_reset_deg_driving this long
    cam_reset_deg_now: float = 60.0
    cam_reset_off_s: float = 2.5
    # min interval between two R3 resets (route following / stopped)
    cam_reset_every_s: float = 3.0
    cam_reset_every_stopped_s: float = 4.0
    # offset beyond cam_gate_deg blocking engagement this long → also press R3
    cam_gate_reset_s: float = 3.0
    # how long to hold R3 (GTA needs to see a press and a release before it pulls the chase camera back behind the car)
    cam_reset_press_s: float = 0.4
    # after an R3 reset, the camera counts as back behind the car after this long (before that
    # the minimap rotation and arrow angle disagree, so the route looks like it is behind)
    cam_settle_s: float = 1.5


class SteadyLine:
    """Has one line of our lane been seen steadily? >= p_min in share_min of the last ~tau_s (exponential average).
    Lifts the unmarked speed cap (--unmarked-kph), which wanted both lines: a city street with a double yellow on the left and a
    kerb on the right never has the right one (2026-12-23 D156: 25 s at 19 km/h with set 60). Since 12-20 this lifts the cap
    for 15 of 74 capped minutes (24 random moments: all paved, marked roads) and for none of D144's 66 s of gravel and dirt
    track (one line >= 0.3 in 0.7 % of its frames, single frames, max 0.43)."""

    def __init__(self, p_min: float = 0.3, share_min: float = 0.6, tau_s: float = 1.0) -> None:
        self.p_min, self.share_min, self.tau_s = p_min, share_min, tau_s
        self.share = 0.0
        self.at: float | None = None

    def update(self, now: float, left: float, right: float) -> bool:
        dt = 0.0 if self.at is None else min(0.2, max(0.0, now - self.at))
        self.at = now
        self.share += dt / (self.tau_s + dt) * ((1.0 if max(left, right) >= self.p_min else 0.0) - self.share)
        return self.share >= self.share_min


@dataclass
class LostLane:
    """openpilot drives and sees neither a lane nor a road edge for hold_s → hand over to route following.

    Only driving counts. 2026-12-20, D79: the car crossed the stop line, saw no lines inside the junction and was braked to a
    stop by openpilot for a red light; the time went on running while it stood, it was disengaged after 2.5 s, and route
    following, which knows nothing about lights, drove through. In 10 of 24 such hand-overs openpilot was braking to a stop.
    Standing without a lane is the business of StoppedNoLane."""

    hold_s: float = 2.5
    min_mps: float = 2.0
    _since: float | None = None

    def update(self, now: float, v: float, driving: bool, blind: bool, turning: bool, stopping: bool) -> bool:
        """driving: openpilot engaged; blind: no lane, no edge; turning: a GPS turn is in progress; stopping: openpilot brakes
        to a stop or wants to stay stopped."""
        if not driving or not blind or v <= self.min_mps or stopping:
            self._since = None
        elif not turning and self._since is None:
            self._since = now
        return self.hold_s > 0 and self._since is not None and now - self._since > self.hold_s


# How long a red light still counts after it was last seen, for the two rules that keep a standing car at the light
# (StoppedNoLane, RedHold). It was 3 s ("looked for every 0.5 s, found in about 8 of 10 pictures"). 2026-12-21, D108: at night
# the car stood 30 s at a red light whose lamps were at the very top edge of the picture; for 5 s nothing red was found, both
# rules let go after 3 s and route following crossed the junction at red. In all recorded stops 20 of 47 gaps between two
# sightings of a red light in the same stop were longer than 3 s, 8 longer than 8 s. The cost: a car stopped by a lamp that was
# no light at all waits up to 5 s longer before route following takes it (4 such departures in all drives); openpilot driving off
# on green is not held longer, RedHold lets go when the model wants to go for 1 s, and a green light seen clears the red at once.
RED_GAP_S = 8.0


@dataclass
class StoppedNoLane:
    """openpilot has stopped the car where it sees no lane (dirt slope, middle of a junction, road end), and a GPS route is known
    → route following gets it out after hold_s. With a red light in sight it waits for openpilot, but not for ever: at night
    other red lamps are taken for one."""

    hold_s: float = 6.0
    red_fresh_s: float = RED_GAP_S
    red_max_s: float = 60.0  # D81: red for more than 40 s
    waiting: bool = False  # would have handed over, but for the light
    _since: float | None = None

    def update(self, now: float, stopped: bool, red_t: float) -> bool:
        """stopped: openpilot engaged, standing, no lane, route known, nothing ahead. red_t: when a red light was last seen."""
        self._since = (now if self._since is None else self._since) if stopped else None
        held = 0.0 if self._since is None else now - self._since
        self.waiting = held > self.hold_s and now - red_t < self.red_fresh_s and held <= self.red_max_s
        return held > self.hold_s and not self.waiting


@dataclass
class RedHold:
    """openpilot has stopped for a red light → no throttle until the light has changed or the model clearly wants to go.

    2026-12-20, D81: the model stood at a red light and went on saying "stay stopped", but its plan jumped from 0 to +2 m/s²
    4.0 s after the last braking. The latch of patch 0008 that should prevent this has never closed (it asks whether the model
    was the plan's source, and the planner has overwritten that by then). The car rolled 3-4 m forward three times, until the
    light was above the picture; then route following drove through. Seen 325 times in all drives, 26 of the last 81 at a red
    light. The other 55 were on grass, on the shoulder or on an empty road, where starting again is just what is needed:
    so this asks for a light."""

    stand_mps: float = 0.5
    red_fresh_s: float = RED_GAP_S
    go_accel: float = 0.25  # m/s², for go_s: the model wants to go (standing still it says about 0 whatever is ahead)
    go_s: float = 1.0
    # longer than a red phase; at night other red lamps are taken for a light. Summed up until the car has moved: 2026-12-20, D84
    # stood 115 s on an empty road before the warning lamps of far towers, the time began again after a release of 1 s
    max_s: float = 60.0
    # Before the car has driven: a red spot near a junction may also be a stop sign (2026-12-30, D411/D412: 60 s each before one 60 m
    # away, at night). Nothing in one picture tells the two apart (class "stop sign", letters, height above the horizon, distance
    # of the junction: all measured, all overlap), but real lights change: 49 waits until green took 7 s (median), 30 s at most,
    # four real start holds 6-23 s
    start_max_s: float = 35.0
    again_mps: float = 2.0  # the car has moved: a new stop, the time begins again
    # Before the car has driven at all (start hold): this many vehicles drove past us and on ahead (PassingTraffic) → the
    # "light" is not ours. 2026-12-23, D203/D204: 60 s each standing in a motorway lane for a far lamp while traffic in our
    # direction drove past. Census of all 21 start holds (scratch/op10/start_overtakers.py): 5 of 11 false ones end earlier
    # (D153, D180, D197, D203, D204: 144 s), none of the 4 real reds; one unclear (D96, behind a stopped truck). Only at the
    # start: at a junction right turners pass on red, and a stop after driving is mostly a real light.
    start_passes: int = 3
    holding: bool = False
    why: str = ""  # reason of the last release
    _held: float = 0.0
    _last: float = 0.0
    _go_t: float | None = None
    _given_up: bool = False
    _driven: bool = False

    @property
    def given_up(self) -> bool:
        """The "light" stayed red for too long: do not stop for it a second time."""
        return self._given_up

    @property
    def driven(self) -> bool:
        """The car has driven (faster than again_mps) since the start, and not only rolled out before we had it: 2027-01-02, D433 did at
        up to 10 km/h, and stood 60 s for a far light on a road without a junction."""
        return self._driven

    def update(self, now: float, v: float, driving: bool, waits: bool, accel: float, red_t: float, lead_off: bool,
               passes: int = 0, ours: bool = True) -> bool:
        """driving: openpilot has the pedals. waits / accel: the model wants to stay stopped / its acceleration. red_t: when a red
        light was last seen. lead_off: the car ahead drives off: close up behind it, the model stops again at the line.
        passes: vehicles that drove past us and on ahead during this hold (PassingTraffic). ours: we have given throttle before."""
        if v > self.again_mps:
            self._given_up, self._held, self._driven = False, 0.0, self._driven or ours
        red = now - red_t < self.red_fresh_s
        if not self.holding:
            if driving and v < self.stand_mps and waits and red and not lead_off and not self._given_up:
                self.holding, self._last, self._go_t = True, now, None
            return self.holding
        self._held, self._last = self._held + now - self._last, now
        self._go_t = (now if self._go_t is None else self._go_t) if accel > self.go_accel else None
        limit = self.max_s if self._driven else self.start_max_s
        if self._held > limit:
            self.holding, self._given_up, self.why = False, True, f"still red after {limit:.0f} s"
        elif not self._driven and passes >= self.start_passes:
            self.holding, self._given_up, self.why = False, True, f"{passes} vehicles drove past us and on: not our light"
        elif not driving or not red or lead_off or v > self.again_mps or (self._go_t is not None and now - self._go_t >= self.go_s):
            self.holding, self.why = False, ""
        return self.holding


VEH_PASSING = ("car", "truck", "bus", "motorcycle")


class PassingTraffic:
    """Vehicles that come from beside us and drive on ahead while we stand (chase camera, normalized boxes, our own car left
    out). A track counts when it has ended (not seen for gap_s) if, within 0.3-5 s, its lower edge rose from beside us
    (>= start_y) by >= rise while the box shrank to <= shrink² of its area, and its last centre lies in the band of the road
    ahead (right turners and parked cars beside us end outside it). Same rule as scratch/op10/overtakers.py and
    start_overtakers.py, where it was measured."""

    start_y, rise, shrink = 0.60, 0.12, 0.72
    band = (0.40, 0.68)
    gap_s, min_iou = 0.9, 0.25

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.tracks: list[list[tuple[float, tuple[float, float, float, float]]]] = []
        self.passes: list[float] = []

    @staticmethod
    def _iou(a, b) -> float:
        w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
        i = max(0.0, w) * max(0.0, h)
        return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)

    def _passed(self, tr) -> bool:
        for j in range(2, len(tr)):
            tj, bj = tr[j]
            aj = (bj[2] - bj[0]) * (bj[3] - bj[1])
            for ti, bi in tr[:j]:
                if (0.3 <= tj - ti <= 5.0 and bi[3] >= self.start_y and bi[3] - bj[3] >= self.rise
                        and aj <= self.shrink ** 2 * (bi[2] - bi[0]) * (bi[3] - bi[1])):
                    return True
        return False

    def _end(self, tr) -> None:
        b = tr[-1][1]
        if self.band[0] <= (b[0] + b[2]) / 2 <= self.band[1] and self._passed(tr):
            self.passes.append(tr[-1][0])

    def update(self, t: float, boxes) -> None:
        """boxes: vehicles in this picture, (x0, y0, x1, y1) as a fraction of the picture, our own car already left out."""
        live = []
        for tr in self.tracks:
            if t - tr[-1][0] < self.gap_s:
                live.append(tr)
            else:
                self._end(tr)
        self.tracks = live
        for z in boxes:
            best = max(self.tracks, key=lambda k: self._iou(k[-1][1], z), default=None)
            if best is not None and self._iou(best[-1][1], z) > self.min_iou and best[-1][0] < t:
                best.append((t, tuple(z)))
            else:
                self.tracks.append([(t, tuple(z))])

    def count(self) -> int:
        return len(self.passes)


@dataclass
class StopWish:
    """openpilot brakes to a stop before a turn → that stop lasts until the car stands or openpilot clearly goes on.

    2026-12-20, D82: braking for a red light with -1.1 m/s², the request faded to -0.48 at 6.5 km/h, as at the end of every soft
    stop. The turn waited only below -0.5, took that for "no longer stopping", and route following drove into the junction with
    half throttle. Of 71 hand-overs in all drives 14 came within 1.5 s of such braking, 7 of them with a red light in sight.
    A red light is not asked for here: in 18 pictures of other hand-overs the "light" was nearly always a tower lamp, a red
    hand for pedestrians or a tail light, and waiting for those would let the car roll past its corner."""

    start_accel: float = -0.5  # m/s²
    stand_mps: float = 1.0
    stay_accel: float = 0.05  # standing: the plan wants no more than this
    go_accel: float = 0.25  # it wants to drive on, for go_s
    go_s: float = 0.5
    coast_accel: float = -0.2  # rolling on above coast_mps without braking, for coast_s: it was only slowing down
    coast_mps: float = 2.5
    coast_s: float = 1.0
    stopping: bool = False
    _go_t: float | None = None
    _coast_t: float | None = None

    def update(self, now: float, v: float, driving: bool, accel: float, should_stop: bool, at_corner: bool = False) -> bool:
        """driving: openpilot has the pedals. accel / should_stop: what its plan / the model asks for.
        at_corner: steering has to begin now or the car rolls past the corner."""
        if not driving:
            self.stopping, self._go_t, self._coast_t = False, None, None
            return False
        if accel < self.start_accel or (v < self.stand_mps and (should_stop or accel <= self.stay_accel)):
            self.stopping, self._go_t, self._coast_t = True, None, None
            return True
        if not self.stopping:
            return False
        self._go_t = (now if self._go_t is None else self._go_t) if accel > self.go_accel else None
        rolling = v > self.coast_mps
        if rolling and at_corner:
            self.stopping = False
        coast = rolling and accel > self.coast_accel
        self._coast_t = (now if self._coast_t is None else self._coast_t) if coast else None
        if ((self._go_t is not None and now - self._go_t >= self.go_s)
                or (self._coast_t is not None and now - self._coast_t >= self.coast_s)):
            self.stopping = False
        return self.stopping


@dataclass
class CrawlStop:
    """Route following comes up to a turn on its own (it took over further back, so the approach phase that waits for openpilot is
    skipped) and openpilot, which still looks at the road, wants to stop there → stop once, and go on when it wants to go.

    2026-12-20, D80: the GPS line bent away 42 m before a right turn, route following took over, and drove past a red light into
    crossing traffic at 14 km/h while openpilot asked for -0.6 to -2.0 m/s² for 8 s; AEB had to stop the car twice.

    2026-12-20, D85, the first long drive with it: it let go at red three times out of five (the lamp not found for 3 s while the
    model still wanted to stop, twice; the model's wish gone for a single moment) and once it stopped the car in the middle of
    the junction, at green, for 53 s.

    2026-12-30, D412: in a turn it needed a red light in sight. The bridge took the wheel 13 m before a stop line and drove over it
    at 11 km/h while openpilot asked for -0.3 to -0.8 m/s² all the way. In 9 of 20 rolling hand-overs since D60 there was a line or a
    stop sign ahead, and there openpilot's wish took 3 to 15 km/h off by the corner; in 8 of 9 without one it asked for next to
    nothing. So until the car turns only the steering is the bridge's: `listens` says so, a stop comes from openpilot's own slowing."""

    wish_s: float = 0.3
    stand_s: float = 1.0
    max_s: float = 6.0  # openpilot often never wants to go where it sees no lane
    red_max_s: float = 60.0  # with a red light in sight
    red_fresh_s: float = 3.0
    red_gap_s: float = 5.0  # once stopped for a red light: the lamp may be missed this long (D85: up to 3.8 s)
    go_s: float = 1.0  # openpilot must want to go on for this long
    turned_deg: float = 15.0  # already turning into the new road: too late to stop
    forget_s: float = 5.0  # the turn out of sight this long: the next one is another one
    holding: bool = False
    listens: bool = False  # before the turn: slowing is openpilot's
    stopped: bool = False  # openpilot itself has stopped before this turn: once is enough
    _near_t: float = -1e9
    _heading0: float = 0.0
    _done: bool = False
    _wish_t: float | None = None
    _t0: float = 0.0
    _stood_t: float | None = None
    _go_t: float | None = None

    def model_wish(self, now: float, v: float, accel: float, should_stop: bool, red_t: float) -> bool:
        """`wish` once the turn has begun, from the model alone (openpilot is off). At a red light: it brakes or wants to stay.
        Without one: it has come to a stop. Standing it always says "stay", so then the car goes on after stand_s."""
        stay = v < 1.0 and should_stop
        if now - red_t < (self.red_gap_s if self.holding else self.red_fresh_s):
            return accel < -0.5 or stay
        return stay and not self.holding and not self.stopped

    def update(self, now: float, v: float, crawl: bool, near: bool, heading: float, wish: bool, red_t: float,
               past: bool = False) -> bool:
        """crawl: the bridge steers up to a turn, or follows the route without a turn phase. near: a spoken turn is close. heading: of the car (rad). wish: openpilot
        brakes to a stop or wants to stay stopped. red_t: when a red light was last seen. past: the car is in the junction
        already (PastCorner): too late to stop. True = stop, stay stopped."""
        if near:
            if now - self._near_t > self.forget_s:
                self._heading0, self._done, self._wish_t, self.stopped = heading, False, None, False
            self._near_t = now
            if not crawl:
                self._heading0, self.stopped = heading, self.stopped or v < 0.5
        self.listens = False
        if self.holding:
            self._stood_t = (now if self._stood_t is None else self._stood_t) if v < 0.5 else None
            self._go_t = None if wish else now if self._go_t is None else self._go_t
            go = (self._go_t is not None and now - self._go_t >= self.go_s
                  and self._stood_t is not None and now - self._stood_t >= self.stand_s)
            limit = self.red_max_s if now - red_t < self.red_gap_s else self.max_s
            if go or not crawl or now - self._t0 > limit or now - self._near_t > self.forget_s:
                self.holding, self._done = False, True
            return self.holding
        turned = abs(math.degrees(math.remainder(heading - self._heading0, math.tau)))
        before = crawl and near and not self._done and not past and turned <= self.turned_deg
        self.listens = before and not self.stopped
        if not (before and wish):
            self._wish_t = None
            return False
        self._wish_t = now if self._wish_t is None else self._wish_t
        if now - self._wish_t >= self.wish_s:
            self.holding, self._t0, self._stood_t, self._go_t = True, now, None, None
        return self.holding


@dataclass
class PastCorner:
    """Has the car driven past the corner point of the GPS line since the turn began? Then it stands in the junction if it stops.

    D85: stops before the line came after 5, 6 and 13 m with the corner 10, 13 and 15 m ahead; the two in the junction after 20 and
    23 m with the corner 19 and 13 m ahead."""

    default_m: float = 12.0
    _corner: float | None = None
    _driven: float = 0.0
    _last: float = 0.0

    def update(self, now: float, v: float, turning: bool, corner_m: float | None) -> bool:
        """turning: the turn itself is in progress. corner_m: distance to the corner on the minimap, read when it begins."""
        if not turning:
            self._corner = None
            return False
        if self._corner is None:
            self._corner, self._driven, self._last = self.default_m if corner_m is None else corner_m, 0.0, now
        self._driven, self._last = self._driven + max(v, 0.0) * (now - self._last), now
        return self._driven > self._corner


@dataclass
class JustTurned:
    """Is the car still in the junction in which the bridge has just turned? Then a red light ahead belongs to the next junction.

    2026-12-20, D87: stopped for a car 2 m behind its own right turn, then held there for 59 s by a light 100 m ahead; drivers got
    out and pulled the player from the car. The size of the lamp does not tell them apart (night: 16 px here, 14 px at a real stop).
    All 89 stands with a red light since 12-19 20:00, looked at in pictures: 2, 7 and 13 m behind a turn the car was in the
    junction, at 23 m and more it stood at the next stop line."""

    clear_m: float = 15.0
    turned_deg: float = 30.0  # turned this much, or past the corner point: the turn did get into the junction
    _inside: bool = False
    _driven: float = 0.0
    _last: float = 0.0

    def update(self, now: float, v: float, turning: bool, turned: float, past: bool) -> bool:
        """turning: the turn itself is in progress. turned: degrees so far. past: PastCorner."""
        if turning:
            self._inside, self._driven, self._last = self._inside or past or turned >= self.turned_deg, 0.0, now
            return False
        if self._inside:
            self._driven, self._last = self._driven + max(v, 0.0) * (now - self._last), now
            self._inside = self._driven <= self.clear_m
        return self._inside


@dataclass
class StandsUnderBrake:
    """The brake has been on for so long that the car must be standing, whatever the speed reading says: let go of L2, in this game
    L2 in a standing car means reverse.

    2026-12-20, D83: in the dark there was no optical flow, so the speed came from openpilot's camera odometry, and a car passing
    right in front made that jump between 1 and 5 m/s. Reading 3 -> 4 km/h the brake stayed on for 2 s; the car reversed with the
    wheel at the left stop and swung round by 100 deg. Replayed on the 155 live drives that logged the flow: 5 hits, every one of
    them standing, reversing or swinging round; none while the car was still rolling forward."""

    delay_s: float = 0.45  # the pedal takes effect this late
    factor: float = 2.5  # the speed was read this much too low at worst (dark roads: about half)
    plus_mps: float = 1.0
    flow_mps: float = 2.0  # optical flow above this: the car does move
    go_s: float = 0.3  # throttle for this long: driving again
    max_s: float = 8.0
    on: bool = False
    _t: float | None = None
    _past: deque = field(default_factory=deque)
    _since: float | None = None
    _v0: float = 0.0
    _dv: float = 0.0
    _go: float = 0.0
    _on_t: float = 0.0

    def update(self, now: float, v: float, thr: float, brk: float, v_flow: float | None) -> bool:
        """thr, brk: the pedals really sent since the last call; v_flow: raw optical flow speed (m/s), None = none."""
        dt = 0.0 if self._t is None else min(0.2, max(0.0, now - self._t))
        self._t = now
        self._past.append((now, v))
        while self._past[0][0] < now - 1.0:
            self._past.popleft()
        moving = v_flow is not None and v_flow > self.flow_mps
        if self.on:
            self._go = self._go + dt if thr > 0.05 else 0.0
            if moving or self._go >= self.go_s or now - self._on_t > self.max_s:
                self.reset()
            return self.on
        if brk < 0.12:
            self._since = None
            return False
        if self._since is None:
            self._since, self._dv, self._v0 = now, 0.0, max(q for _, q in self._past)
        if moving:
            self._dv, self._v0 = 0.0, max(v, v_flow)
        if now - self._since > self.delay_s:
            self._dv -= dt * pedal_decel(0.0, brk)
        if self._dv > self.factor * self._v0 + self.plus_mps:
            self.on, self._on_t, self._go = True, now, 0.0
        return self.on

    def reset(self) -> None:
        self.on, self._since = False, None


@dataclass
class ParkStop:
    """Braking to a stop when the program ends: is the car standing? Then L2 has to be let go, in this game it means reverse.

    2026-12-28: the speed was not measured any more after the request to end, so the brake was held for a fixed time, up to 5 s.
    In the simulator the car stands after about 2.7 s; L2 held longer is reverse in the game (D83). 532 of 602 logged endings
    ran on such an old speed."""

    delay_s: float = 0.45  # the pedal takes effect this late
    stand_mps: float = 0.5
    max_s: float = 6.0
    _t0: float | None = None
    _t: float = 0.0
    _v0: float = 0.0
    _dv: float = 0.0

    def update(self, now: float, v: float, v_flow: float | None, brk: float) -> bool:
        """v: speed estimate; v_flow: optical flow speed, None = no fresh one; brk: L2 being sent. True = let go."""
        if self._t0 is None:
            self._t0 = self._t = now
            self._v0 = max(v, v_flow or 0.0)
        if now - self._t0 > self.delay_s:
            self._dv -= min(0.2, now - self._t) * pedal_decel(0.0, brk)  # negative = slowing down
        self._t = now
        if v_flow is None:  # not measured (dark road): go by the brake's known effect
            return self._dv >= self._v0 or now - self._t0 > self.max_s
        # a single zero from the flow right after the start of braking is not a stop
        return (v_flow < self.stand_mps and self._dv >= 0.3 * self._v0) or now - self._t0 > self.max_s


@dataclass
class NoProgress:
    """openpilot holds on where it sees no lane, and the car gets nowhere → time to hand over to route following.

    stall_to_route_s needs a real standstill. 2026-12-19: on the shoulder of a highway the car crept forward every few
    seconds (never still for more than 5 s) and covered 30 m in 75 s. Here only the distance covered counts.
    Something ahead counts by its share of the time: overtaking trucks and phantom cones flash up for 0.1 s
    (second live run, same day: a 3 s reset on each of them kept the rule from ever firing).
    Replay of 22.8 h of drives: 38 hand-overs (1.7 per hour).
    """

    window_s: float = 20.0
    max_m: float = 15.0
    max_ahead: float = 0.25  # something ahead for at least this share of the time = queueing or blocked, not this case
    _q: deque = field(default_factory=deque)  # (time, metres since the previous sample, something ahead)

    def update(self, now: float, v: float, holding: bool, ahead: bool) -> bool:
        """holding: openpilot engaged, no lane lines, GPS route known. ahead: model lead or YOLO within 15 m. True = hand over now."""
        q = self._q
        if not holding or (q and now - q[-1][0] > 1.0):
            q.clear()
        if not holding:
            return False
        q.append((now, max(0.0, v) * (now - q[-1][0]) if q else 0.0, ahead))
        while now - q[0][0] > self.window_s:
            q.popleft()
        if now - q[0][0] < self.window_s - 0.5 or sum(x[1] for x in q) >= self.max_m:
            return False
        if sum(x[2] for x in q) >= self.max_ahead * len(q):
            return False
        q.clear()
        return True


def route_shift(route_xy) -> float | None:
    """How far the GPS line is shifted sideways from the car (m, left positive): straight fit 6-14 m ahead, carried back to
    the car. The first metres are the straight "arrow -> line" filler and don't count. A line that starts at the car and
    merely curves away gives no shift to that side. None = not readable, or not straight there."""
    if route_xy is None:
        return None
    p = np.asarray(route_xy, float)
    p = p[(p[:, 0] >= 6.0) & (p[:, 0] <= 14.0)]
    if len(p) < 5:
        return None
    b, a = np.polyfit(p[:, 0], p[:, 1], 1)
    resid = float(np.sqrt(np.mean((p[:, 1] - a - b * p[:, 0]) ** 2)))
    return None if resid > 0.6 or abs(math.degrees(math.atan(b))) > 20.0 else float(a)


BESIDE_M = 4.0  # the GPS line this far to the side = not on our road


def line_beside(route_xy) -> float | None:
    """Sideways position of the GPS line 5 m ahead (m, left positive; 3 m ahead if it ends before that). Unlike route_shift()
    also for a line that runs at an angle to the car, so it says nothing about the carriageway: see BlindBesideRoute.
    A line that does not even reach 3 m ahead leaves to the side or backwards: then the side its far end is on, if that is at least
    BESIDE_M away (2026-12-19, D20: a bend without markings, openpilot went straight on into a car park; the line was 11 m to
    the left, dropped out of these readings as soon as it lay beside the car, and the count started over)."""
    if route_xy is None or len(route_xy) < 2:
        return None
    p = np.asarray(route_xy, float)
    p = p[np.argsort(p[:, 0])]
    x = next((x for x in (5.0, 3.0) if p[-1, 0] >= x), None)
    if x is None:
        end = float(route_xy[-1][1])
        return end if abs(end) >= BESIDE_M else None
    return float(np.interp(x, p[:, 0], p[:, 1]))


def cam_needs_reset(arrow_deg: float, off_s: float, cfg: SupervisorConfig) -> bool:
    """Route following: is the camera really turned away (R3 pulls it back), or only lagging behind the car in a turn?
    off_s: how long it has been beyond cam_reset_deg_driving."""
    a = abs(arrow_deg)
    return a > cfg.cam_reset_deg_now or (a > cfg.cam_reset_deg_driving and off_s > cfg.cam_reset_off_s)


def keep_explains(side: str | None, beside_m: float | None) -> bool:
    """"Keep left/right" is announced: the GPS line may leave us to that side, KeepAssist changes lanes for it. It does not explain a
    line on the other side (2026-12-20, D69: "keep left", the line 5-9 m to the right, every check was off and openpilot drove over the
    double yellow line without a lane in sight). beside_m: line_beside(); 398 recorded drives: 14 s like that, 2 hand-overs."""
    if side not in ("left", "right"):
        return False
    return beside_m is None or (beside_m > -1.0 if side == "left" else beside_m < 1.0)


@dataclass
class BlindBesideRoute:
    """openpilot drives, sees no lane, and the GPS line stays well beside the car → we are not on the road we should be on.

    2026-12-19, D17: along grass and sidewalk for over a minute with lane probabilities of 0.01-0.03. The GPS line was 4-13 m
    to the left, but at an angle, so route_shift() gave nothing; the minimap check said "road" there.
    Read again from 4.9 h of driving without a visible lane: 230 hits with these limits; on 24 pictures spread over them the car
    was on grass, sidewalk, shoulder, rails, a yard or the wrong lane in nearly all. With a visible lane and at 40 km/h or less
    the line is this far off in 3 % of the pictures."""

    limit_m: float = BESIDE_M
    hold_s: float = 2.5  # of driving; standing still neither counts nor starts over (stall_to_route_s covers that)
    max_mps: float = 11.1
    _held: float = 0.0
    _side: int = 0
    _read_t: float = -1e9

    def update(self, read_t: float, beside_m: float | None, strip_m: float | None, v: float, blind: bool) -> bool:
        """read_t: when the line was read; beside_m: line_beside(); strip_m: as in RouteSide; blind: openpilot drives, no
        turn in progress, no lane in sight. True = hand over to route following now."""
        dt, fresh = read_t - self._read_t, read_t != self._read_t
        if not blind:
            self._held, self._side = 0.0, 0
            self._read_t = read_t
            return False
        if not fresh:
            return False
        self._read_t = read_t
        side = 0 if beside_m is None or abs(beside_m) < self.limit_m or v > self.max_mps else (1 if beside_m > 0 else -1)
        # a median on the way to a line on the right: RouteSide slows down until there is a gap
        if side < 0 and strip_m is not None and strip_m >= RouteSide.strip_m:
            side = 0
        if side == 0 or side != self._side or dt > 1.6:
            self._held, self._side = 0.0, side
            return False
        if v > 0.5:
            self._held += dt
        return self._held >= self.hold_s - 0.1


def bend_watch(instr, beside_m: float | None, turn_m: float) -> tuple[bool, str | None]:
    """What the announced instruction leaves to BendAway: (may it look, only at lines that leave to this side; None = both).

    A spoken turn close ahead is the business of TurnAssist. "Keep left/right" is not: KeepAssist changes lanes, and without a lane in
    sight it cannot. 2027-01-02, D435: "keep left, 0 m" stood there for 16 s of a left bend without visible markings, the rule was off all
    the time, and openpilot drove straight on into a flower bed; D265 and D423 waited 1-1.5 s for the same reason. Only to its own side: a
    line that goes the other way behind the fork is the next corner (D436, the same junction: openpilot was in its lane)."""
    side = getattr(instr, "side", None)
    if side not in ("left", "right"):
        return True, None
    near = instr.dist_m is None or instr.dist_m < turn_m
    if getattr(instr, "kind", "") != "keep":
        return not near, None
    return True, side if near or keep_explains(side, beside_m) else None


@dataclass
class BendAway:
    """openpilot drives, sees no lane, and the GPS line bends away from where openpilot is going → hand over before the bend, not
    after it (BlindBesideRoute needs the car to be beside the line already).

    2026-12-19, D20 and D21: bends without visible markings; openpilot steered 0 and went straight on, into a car park and over a
    kerb. Read again from 5.0 h of driving without a visible lane: 255 hits that come before the car is beside the line; in 147
    of them it was 8 s later. On 24 pictures spread over all 255 about 19 were right, also most of those without that outcome
    (shoulder, grass, dirt road). D20: 18.4 s instead of 35.6 s, D21: 10.1 s instead of 33 s.

    "Where openpilot is going" is its own plan. Until 2027-01-02 it was the curvature it wants now, and that in real metres against a
    line in map metres (3-5 times longer while driving): a car in the middle of a bend seemed to go straight on. Of 38 hand-overs read
    again from 261 drives (D178-D441) 8 were not needed, openpilot was taking the bend (D315, D425: out of the bend, stop, three changes
    of driver), and one more probably not (D424 at 131 s: it asked for 0.025 1/m, the bend needed 0.027). 8 others come 0.4-4 s earlier,
    toward railings, grass and a flower bed, 6 come 0.4-0.9 s later; 6 are new, 4 of them under "keep left/right" (bend_watch).

    Only without any lane in sight. Until 2027-01-02 one line of two was enough to hand over as well (2026-12-19, D23, when openpilot
    could not steer below 14 km/h). All 7 live acts since D178, in pictures: openpilot was braking for a red light (D425, run over;
    D438), was in its lane (D248, D441), was already in the wrong branch, and route following went for a tree or across the yellow line
    (D284, D318); one right (D244), and there the last line was gone 0.5 s later.

    gentle: a line that leaves at a small angle lies beside us, it does not bend away. 2026-12-20, D80: 23 deg, 4.5 m, on a straight
    road 42 m before a spoken right turn -> route following, which knows no lights, drove 34 s (D74, D75: the same at 17-27 deg).
    Real bends in the same drives: 50-61 deg. Since openpilot steers below 14 km/h (12-19 23:30), 46 drives, 32 hits: 5 gone, in the
    pictures all 5 in our own lane or road; 5 come 0.5-1.6 s later, one of them already left of the double yellow line.

    max_mps: 2026-12-23, D160: off a motorway ramp at 41-48 km/h into a junction at night, no line >= 0.3, the GPS line 7-11 m off
    openpilot's path from 75.0 s; the rule waited until the car was below 40 km/h and handed over at 77.8 s on the far kerb (stuck
    on rubble for 2 min). Replayed from the logged readings over 235 live drives since 12-18 (6 m everywhere): 60 km/h instead of 40
    adds no hand-over, it makes 3 come 0.6-2.0 s earlier, all 3 real in the pictures (D160, the same junction on 12-23 01:21, a
    grass embankment on 12-20); none above 60 km/h."""

    # all lengths in metres of the minimap configuration (1.6-5.2 real ones, opbridge/mapscale.py)
    limit_m: float = BESIDE_M  # between the line and openpilot's plan, 11 m ahead (8 m if the line ends before that)
    hold_s: float = 0.5
    min_mps: float = 0.8
    max_mps: float = 16.7  # 60 km/h (was 40 until D160)
    turn_m: float = 15.0  # (real metres) a spoken turn this close is the business of TurnAssist
    gentle_deg: float = 30.0  # the line's direction 5 -> 11 m ahead, seen from the car; below this ...
    gentle_limit_m: float = 6.0  # ... it has to be this far off
    diff_m: float | None = None  # last reading, left positive
    _since: float | None = None
    _side: int = 0
    _read_t: float = -1e9

    @staticmethod
    def apart(route_xy, plan, curv_left: float, k: float) -> float | None:
        """GPS line minus openpilot's plan (map metres, left positive); None if the line cannot be read that far ahead.
        plan: (x, y left positive) in real metres or None; curv_left: curvature openpilot wants now (1/m); k: real metres per map metre.
        A plan that ends before the place looked at (slow, or about to stop) swings about at its end (9 wrong hits in 261 drives with its
        last point): then the curvature."""
        if route_xy is None or len(route_xy) < 2:
            return None
        p = np.asarray(route_xy, float)
        p = p[np.argsort(p[:, 0])]
        x = next((x for x in (11.0, 8.0) if p[-1, 0] >= x), None)
        if x is None:
            return line_beside(route_xy)
        ours = 0.5 * curv_left * k * x * x
        if plan is not None and len(plan[0]) > 2:
            n = int(np.argmax(plan[0])) + 1  # a plan that turns more than 90 deg comes back
            if plan[0][n - 1] >= x * k:
                ours = float(np.interp(x * k, plan[0][:n], plan[1][:n])) / k
        return float(np.interp(x, p[:, 0], p[:, 1])) - ours

    @staticmethod
    def direction(route_xy) -> float | None:
        """Angle between the GPS line 5 -> 11 m ahead and the car (deg, unsigned); None if it ends before that."""
        p = np.asarray(route_xy, float)
        p = p[np.argsort(p[:, 0])]
        if p[-1, 0] < 11.0:
            return None
        y5, y11 = np.interp([5.0, 11.0], p[:, 0], p[:, 1])
        return abs(math.degrees(math.atan2(y11 - y5, 6.0)))

    def update(self, read_t: float, route_xy, plan, curv_left: float, k: float, v: float, blind: bool, only: str | None = None) -> bool:
        """read_t, blind: as in BlindBesideRoute; plan, curv_left, k: as in apart(); only: count only a line that leaves to this side
        (bend_watch). True = hand over now."""
        dt, fresh = read_t - self._read_t, read_t != self._read_t
        self._read_t = read_t
        if fresh:
            self.diff_m = self.apart(route_xy, plan, curv_left, k)
        if not blind or not self.min_mps <= v <= self.max_mps:
            self._since = None
            return False
        if not fresh:
            return False
        y, limit = self.diff_m, self.limit_m
        if y is not None:
            deg = self.direction(route_xy)
            limit = self.gentle_limit_m if deg is not None and deg < self.gentle_deg else limit
        side = 0 if y is None or abs(y) < limit else (1 if y > 0 else -1)
        if only is not None and side != (1 if only == "left" else -1):
            side = 0
        if side == 0 or side != self._side or dt > 1.6 or self._since is None:
            self._since = read_t if side else None
            self._side = side
            return False
        return read_t - self._since >= self.hold_s - 0.05


@dataclass
class YellowAndLine:
    """Wrong side of the road, told by two weak signs together: a yellow line close on our right, and the GPS line on our right too.

    2026-12-19, D22: under a bridge openpilot drifted across the double yellow and stopped nose to nose with a car. The yellow line
    was read 2.3 m to the right, but only in two frames out of three (every miss restarted opbridge/wrongway.py), and without
    visible lanes that check is not trusted alone. The GPS line was 2-4 m to the right, but RouteSide wants 3 m, does not look while
    a turn is announced, nor while the car stands. Together they need neither lanes nor an unbroken reading.
    Read again from 11.8 h of recordings: 39 hits, in 38 the car really was left of the yellow line (oncoming lane, shoulder,
    median); the other was a turn lane at night 11 m before the turn, left out in run.py.
    2026-12-31: with the lines up to 50 m ahead as well (wrongway.yellow_lines_far) 7 hits more in 219 recordings, all of them real."""

    line_m: float = 1.0  # GPS line at least this far to the right
    near_m: float = 3.5  # yellow line at most this far to the right: farther ones belong to other roads
    side_m: float = 0.5
    window_s: float = 2.0
    need_s: float = 1.0  # both signs for this long in total within window_s
    max_mps: float = 11.1  # as RouteSide: faster than 40 km/h, steering across is worse than driving on
    _seen: list = field(default_factory=list)  # (time, seconds) with both signs
    _t: float | None = None

    def update(self, now: float, yellow_m: list[float], shift_m: float | None, v: float, holding: bool) -> bool:
        """yellow_m: sideways positions of the yellow lines (left positive), empty if not read just now; shift_m: route_shift();
        holding: openpilot drives, no exit or turn right ahead. True = hand over now."""
        dt = 0.0 if self._t is None else min(0.2, max(0.0, now - self._t))
        self._t = now
        if not holding or v > self.max_mps or any(y > self.side_m for y in yellow_m):
            self._seen.clear()  # a yellow line on the left = where it belongs
            return False
        self._seen = [s for s in self._seen if now - s[0] <= self.window_s]
        if shift_m is not None and shift_m <= -self.line_m and any(-self.near_m <= y < -self.side_m for y in yellow_m):
            self._seen.append((now, dt))
        return sum(s[1] for s in self._seen) >= self.need_s - 0.01


@dataclass
class RouteSide:
    """openpilot drives, but the GPS line is shifted well to the right of the car → we are on the wrong carriageway.

    2026-12-19: openpilot drifted into a left-turn lane, went straight on over the junction and ended up in the oncoming lanes,
    nose to nose with a van. No yellow line on the right (opbridge/wrongway.py saw nothing), no spoken turn. The GPS line
    was 4-6 m to the right for 8 s before that; while driving normally it stays within 1.5 m.
    Only the distance 5-10 m ahead (first idea) also fired in plain right-hand bends: 4 of 6 hits in 0.6 h were wrong.
    Read again from 3.8 h of recordings: 36 hits at 40 km/h or less; in most of 18 looked at, the car really was somewhere
    wrong (oncoming lane, grass, gore area, turn lane). The others were mostly "keep right" exits, left out in run.py.
    2026-12-20: two of four live hits were wrong: on a wide motorway the line can lie several lanes to the right. Route following
    then steered across the lanes (D38, D43; in D43 into a pickup). Both times the yellow line was on our left, where it belongs,
    in 90 % and 100 % of the last 1.5 s, at four real hits never. Over 3 s it does not separate them (D43: 45 %, a guard rail in
    orange lamp light: 28 %)."""

    limit_m: float = 3.0
    hold_s: float = 1.4  # the line is read about twice a second: about three readings in a row
    max_mps: float = 11.1  # 40 km/h: above that it was a missed motorway exit, and steering across is worse than driving on
    back_m: float = 1.5  # openpilot gets the car back only once the line is this close again
    # A median or verge at least this wide in between (MinimapRoute.strip_between) → don't steer across. The first live run
    # did, and ended in the hedge on the median
    strip_m: float = 0.9
    crawl_kph: float = 25.0  # speed limit while on the wrong side, until there is a gap
    clear_s: float = 2.0  # back to normal only after this long: subtitles over the minimap look like the line for a few seconds
    own_share: float = 0.6  # yellow line on the left in this share of the last own_s seconds = our own carriageway: no new hit
    own_s: float = 1.5
    wrong: bool = False  # on the wrong side now
    _since: tuple[float, float] | None = None  # time and speed when the line was first too far to the right
    _beyond_t: float = -1e9
    _read_t: float = -1e9
    _own: list = field(default_factory=list)  # (time, yellow line on our left)

    def update(self, now: float, read_t: float, shift_m: float | None, strip_m: float | None, v: float, holding: bool,
               yellow_left: bool = False) -> bool:
        """read_t: when the line was read; shift_m: route_shift(); strip_m: widest strip that is not road between us and
        the line; holding: openpilot drives and no turn is in progress; yellow_left: a yellow line on our left and none on our
        right, read just now. True = hand over to route following now."""
        self._own = [q for q in self._own if now - q[0] <= self.own_s] + [(now, yellow_left)]
        if not holding or now - self._beyond_t > 4.0:
            self.wrong = False
        if not holding or read_t - self._read_t > 1.5:
            self._since = None
        if read_t == self._read_t:
            return False
        self._read_t = read_t
        if not holding:
            return False
        if shift_m is None or shift_m > -self.limit_m:
            self._since = None
            self.wrong = self.wrong and read_t - self._beyond_t <= self.clear_s
            return False
        self._beyond_t = read_t
        self._since = (read_t, v) if self._since is None else self._since
        # slow now, or slow when it began (the car may have sped up in the wrong lane since)
        own = sum(q[1] for q in self._own) >= self.own_share * len(self._own)
        if read_t - self._since[0] >= self.hold_s - 0.1 and min(self._since[1], v) <= self.max_mps and not own:
            self.wrong = True
        return self.wrong and v <= self.max_mps and strip_m is not None and strip_m < self.strip_m
