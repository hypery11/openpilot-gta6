"""openpilot has stopped at a red light: route following, which knows nothing about lights, must not drive on
(opbridge/supervisor.py LostLane and StoppedNoLane, opbridge/redlight.py)."""
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

from opbridge.redlight import MIN_CONF, GreenLight, lamps, red_light, signal_lamps, still_red
from opbridge.supervisor import CrawlStop, JustTurned, LostLane, PastCorner, RedHold, StoppedNoLane


def _drive(rule, samples, blind=True, turning=False, hz=20):
    """samples: (seconds, speed m/s, openpilot's acceleration). Returns the first hand-over time, or None."""
    t = 0.0
    for seconds, v, a in samples:
        for _ in range(int(seconds * hz)):
            stopping = a < -0.5 or (v < 1.0 and a <= 0.05)
            if rule.update(t, v, True, blind, turning, stopping):
                return t
            t += 1 / hz
    return None


def test_braking_to_a_stop_inside_the_junction_is_not_a_lost_lane():
    # 2026-12-20, D79: no lines from 35.3 s on, 5.2 m/s and braking, standing from 36.2 s; was handed over at 37.8 s
    assert _drive(LostLane(), [(0.5, 5.2, -1.9), (0.5, 1.6, -2.85), (20.0, 0.0, -1.9)]) is None


def test_standing_does_not_count_even_when_openpilot_wants_to_go():
    assert _drive(LostLane(), [(1.5, 4.0, 0.3), (10.0, 0.0, 2.0), (1.5, 4.0, 0.3)]) is None


def test_driving_on_without_a_lane_still_hands_over():
    t = _drive(LostLane(), [(10.0, 4.0, 0.2)])
    assert t is not None and 2.4 < t < 2.7
    assert _drive(LostLane(), [(10.0, 4.0, 0.2)], blind=False) is None
    assert _drive(LostLane(), [(10.0, 4.0, 0.2)], turning=True) is None
    assert _drive(LostLane(hold_s=0.0), [(10.0, 4.0, 0.2)]) is None  # --lost-lane-s 0 = off


def _stand(rule, seconds, red=lambda t: False, hz=20):
    red_t = -1e9
    for i in range(int(seconds * hz)):
        t = 100.0 + i / hz
        if red(t - 100.0):
            red_t = t
        if rule.update(t, True, red_t):
            return t - 100.0
    return None


def test_standing_off_the_road_hands_over_after_six_seconds():
    t = _stand(StoppedNoLane(), 60)
    assert t is not None and 6.0 <= t < 6.2


def test_waits_while_a_red_light_is_in_sight_and_then_a_little_longer():
    rule = StoppedNoLane()
    assert _stand(rule, 20, red=lambda t: True) is None and rule.waiting
    t = _stand(StoppedNoLane(), 60, red=lambda t: t < 15 and t % 2 < 0.1)  # seen in some pictures only
    assert t is not None and 22 < t < 22.5  # last seen at 14 s, RED_GAP_S later


def test_does_not_wait_for_ever():
    # at night the warning lamp of a tower looks like a red light
    t = _stand(StoppedNoLane(), 90, red=lambda t: True)
    assert t is not None and 60.0 <= t < 60.2


def test_moving_starts_the_wait_again():
    rule = StoppedNoLane()
    assert not rule.update(0.0, True, -1e9) and not rule.update(5.0, True, -1e9)
    assert not rule.update(5.5, False, -1e9) and not rule.update(6.5, True, -1e9) and rule.update(12.6, True, -1e9)


def _street(colour=(45, 40, 215), at=(1160, 288), size=(10, 8)):
    b = np.full((1080, 1920, 3), (200, 190, 180), np.uint8)
    cv2.ellipse(b, at, (size[0] // 2, size[1] // 2), 0, 0, 360, colour, -1)
    return b


def test_a_small_red_lamp_is_proposed_and_others_are_not():
    x, y, w, h = lamps(_street())[0]
    assert abs(x + w / 2 - 1160) < 2 and abs(y + h / 2 - 288) < 2
    assert not lamps(_street(colour=(60, 200, 60)))  # green
    assert not lamps(_street(size=(90, 60)))  # an awning, a sign
    assert not lamps(_street(at=(960, 800)))  # tail lights of the car ahead


@pytest.mark.parametrize("name,box,hit", [("traffic light", (225, 136, 265, 152), True), ("car", (225, 136, 265, 152), False),
                                          ("traffic light", (20, 20, 60, 36), False), ("traffic light", (0, 0, 480, 288), False)])
def test_only_a_light_around_the_lamp_counts(name, box, hit):
    def detect(piece):
        return [NS(name=name, conf=0.4, xyxy=box)] if piece.shape[:2] == (288, 480) else []

    conf, lamp = red_light(_street(), detect)
    assert (conf >= MIN_CONF) is hit and (lamp is not None) is hit


def _crawl(samples, red=lambda t: False, rule=None, near=lambda t: True, heading=lambda t: 0.0, hz=20, past=lambda t: False):
    """samples: (seconds, speed, openpilot wants to stop). Returns the spans in which the car is held."""
    rule, t, red_t, spans = rule or CrawlStop(), 100.0, -1e9, []
    for seconds, v, wish in samples:
        for _ in range(int(seconds * hz)):
            if red(t - 100.0):
                red_t = t
            was = rule.holding
            if rule.update(t, v, True, near(t - 100.0), heading(t - 100.0), wish, red_t, past(t - 100.0)) != was:
                if not was:
                    spans.append([round(t - 100.0, 2), None])
                else:
                    spans[-1][1] = round(t - 100.0, 2)
            t += 1 / hz
    return spans


def test_route_following_stops_before_the_turn_when_openpilot_wants_to():
    # 2026-12-20, D80: 14 km/h, -0.6 to -2.0 m/s2 asked from 9 m before the turn on; nothing stopped the car but AEB, in the junction
    (a, b), = _crawl([(1.0, 3.9, False), (1.5, 3.0, True), (2.0, 0.0, True), (5.0, 0.0, False)])
    assert 1.2 < a < 1.5 and 5.4 < b < 5.7  # goes on when openpilot has wanted to for a second


def test_it_stops_once_and_not_for_ever():
    (a, b), = _crawl([(60.0, 0.0, True)])
    assert 5.9 < b - a < 6.2
    (a, b), = _crawl([(90.0, 0.0, True)], red=lambda t: True)
    assert 59.9 < b - a < 60.2


def test_it_does_not_stop_in_the_middle_of_the_turn_or_away_from_one():
    assert not _crawl([(2.0, 3.0, False), (5.0, 3.0, True)], heading=lambda t: 0.3 * t)
    assert not _crawl([(5.0, 3.0, True)], near=lambda t: False)
    assert not _crawl([(0.2, 3.0, True), (0.5, 3.0, False)] * 5)  # a short wish


def test_it_stays_at_a_red_light_that_is_missed_for_a_while():
    """2026-12-20, D85: lamp not found for 3.8 s, the model still wanted to stop, the car turned left on red"""
    (a, b), = _crawl([(40.0, 0.0, True)], red=lambda t: t < 20 or 23.8 < t < 30)
    assert 34.8 < b < 35.2  # 5 s after the light was really gone


def test_a_single_moment_without_the_wish_to_stop_is_not_enough():
    """D85, 281 s: released at red after 2.3 s because one answer of the model said "go\""""
    (a, b), = _crawl([(3.0, 0.0, True), (0.1, 0.0, False), (10.0, 0.0, True), (3.0, 0.0, False)], red=lambda t: True)
    assert 14.0 < b < 14.3


def test_it_does_not_stop_inside_the_junction():
    """D85, 74 s: stopped 10 m behind the corner point at a green light and stood there for 53 s"""
    assert not _crawl([(5.0, 2.7, True), (20.0, 0.0, True)], red=lambda t: True, past=lambda t: True)


def test_past_the_corner():
    p = PastCorner()
    assert not p.update(0.0, 4.0, False, None)
    got = [p.update(1.0 + i * 0.05, 4.0, True, 13.0 if i < 5 else 2.0) for i in range(100)]  # the distance at the beginning counts
    assert 63 <= got.index(True) <= 67
    assert not p.update(7.0, 4.0, False, None) and not p.update(7.1, 4.0, True, None)  # the next turn


def _night_lamp(red=(40, 40, 230)):
    img = np.full((1080, 1920, 3), 8, np.uint8)
    cv2.circle(img, (1000, 60), 16, red, -1)
    cv2.circle(img, (1000, 60), 12, (255, 255, 255), -1)  # overexposed core
    return img


def test_a_near_lamp_at_night_with_a_white_core_is_found():
    """D85, 23-43 s: red on only 42-45 % of the box of the lamp straight ahead, it was never looked at"""
    (x, y, w, h), = lamps(_night_lamp())
    assert abs(x + w / 2 - 1000) < 2 and abs(y + h / 2 - 60) < 2 and 30 <= w <= 34


def test_a_known_lamp_counts_until_it_goes_out():
    lamp = lamps(_night_lamp())[0]
    assert still_red(_night_lamp(), lamp)
    assert not still_red(_night_lamp(red=(60, 220, 60)), lamp)  # green now
    assert not still_red(np.roll(_night_lamp(), 60, axis=1), lamp)  # another one elsewhere


def test_a_known_lamp_needs_no_new_yolo_confirmation():
    """D107 (12-21): a real red at night was confirmed by YOLO only now and then (0.10-0.20 against MIN_CONF 0.14, no
    confirmation from 359.5 s on); a rule that dropped a lamp 8 s after its last confirmation let route following drive
    across the junction at red. A lamp that is still lit keeps counting, however long YOLO stays silent."""
    import opbridge.redlight as rl
    assert not hasattr(rl, "RECONFIRM_S") and not hasattr(rl, "keeps_red")
    lamp = lamps(_night_lamp())[0]
    assert still_red(_night_lamp(), lamp)


def test_the_next_turn_is_judged_afresh():
    spans = _crawl([(40.0, 0.0, True)], near=lambda t: t < 10 or t > 20)
    assert len(spans) == 2 and spans[1][0] > 20


def test_the_learned_steering_response_is_not_used_by_default():
    from opbridge.steerid import SteerIdConfig
    from opbridge.turnassist import FollowConfig

    assert not SteerIdConfig().apply  # it learns the chase camera, not the car (D80: 1.17 s instead of 0.6 s)
    assert 0.5 <= FollowConfig().predict_s <= 0.65 and 1.1 <= FollowConfig().plant_gain <= 1.4


def _hold(seconds, red=lambda t: True, accel=lambda t: 0.01, waits=lambda t: True, lead_off=lambda t: False, v=lambda t: 0.0, hz=20, driven=True):
    """Spans in which the car is held at the light; red is looked for every 0.5 s. driven: the car has come here on its own."""
    rule, red_t, spans = RedHold(), -1e9, []
    if driven:
        rule.update(-1.0, 5.0, True, False, 0.0, red_t, False)
    for i in range(int(seconds * hz)):
        t = i / hz
        if i % 10 == 0 and red(t):
            red_t = t
        was = rule.holding
        if rule.update(t, v(t), True, waits(t), accel(t), red_t, lead_off(t)) != was:
            spans.append([round(t, 2), None]) if not was else spans[-1].__setitem__(1, round(t, 2))
    return spans


def test_stays_at_the_red_light_until_it_changes():
    # 2026-12-20, D81: the plan went to +2 m/s2 after 4.0 s although the model said "stay" (0.01 m/s2) and the light was red for 40 s
    (a, b), = _hold(60.0, red=lambda t: t < 40.0)
    assert a == 0.0 and 47.0 < b < 48.2


def test_a_missed_picture_or_a_flicker_of_the_model_does_not_release():
    assert _hold(40.0, red=lambda t: int(t * 2) % 5 != 0, accel=lambda t: 0.4 if t % 3 < 0.6 else 0.0) == [[0.5, None]]


def test_goes_when_the_model_clearly_wants_to_or_the_car_ahead_drives_off():
    (a, b), = _hold(20.0, accel=lambda t: 0.5 if t >= 10.0 else 0.0, waits=lambda t: t < 10.0)
    assert 10.9 < b < 11.2
    (a, b), = _hold(20.0, lead_off=lambda t: t >= 5.0)
    assert 4.9 < b < 5.2


def test_no_hold_without_a_light_while_driving_or_when_the_model_wants_to_go():
    assert not _hold(30.0, red=lambda t: False)  # grass, shoulder, empty road: 55 of 81 stops
    assert not _hold(30.0, v=lambda t: 3.0)
    assert not _hold(30.0, waits=lambda t: False)


def test_a_red_lamp_that_never_goes_out_holds_for_a_minute_only():
    (a, b), = _hold(200.0)
    assert 60.0 <= b < 60.2
    assert len(_hold(200.0, v=lambda t: 5.0 if 100.0 < t < 101.0 else 0.0)) == 2  # once it has moved, the next light counts


def test_where_it_was_put_the_car_waits_no_longer_than_real_lights_take():
    """2026-12-30, D411/D412: 60 s before a stop sign 60 m away; 49 real waits took 30 s at most"""
    (a, b), = _hold(200.0, driven=False)
    assert 35.0 <= b < 35.2
    (a, b), = _hold(60.0, red=lambda t: t < 23.0, driven=False)  # the longest real one at the start
    assert 30.0 < b < 31.2


def test_a_turn_waits_as_long_as_the_light_holds():
    from opbridge.turnassist import TurnAssist

    def start(red):
        ta, ins = TurnAssist(), NS(side="right", dist_m=5.0, kind="turn")
        for i in range(int(50 * 20)):
            t = i / 20
            ta.update(t, ins, 0.0, 0.0, True, corner_m=5.0, hold=True, red=red and t < 40.0)
            if ta.phase == "manual":
                return t
        return None

    without, with_light = start(False), start(True)
    assert without is not None and without < 40.0 <= with_light < 40.2


def _wish(samples, corner=False, hz=20):
    """samples: (seconds, speed, plan's acceleration, model says stop). Returns whether the stop still lasts after each of them."""
    from opbridge.supervisor import StopWish

    rule, t, out = StopWish(), 100.0, []
    for seconds, v, a, stop in samples:
        for _ in range(int(seconds * hz)):
            rule.update(t, v, True, a, stop, corner)
            t += 1 / hz
        out.append(rule.stopping)
    return out


def test_a_soft_stop_before_a_turn_is_still_a_stop_when_the_braking_fades():
    # 2026-12-20, D82: -1.1 m/s2, then -0.48 at 6.5 km/h and about 0 at 3 km/h; route following took over and ran the red light
    fading = [(1.0, 4.0, -1.1, False), (0.4, 1.8, -0.45, False), (0.4, 1.2, -0.1, False), (5.0, 0.0, 0.1, True)]
    assert _wish(fading) == [True] * 4
    assert _wish(fading + [(1.0, 0.0, 0.9, False)])[-1] is False  # openpilot drives on: now the turn


def test_only_slowing_down_does_not_keep_the_turn_waiting():
    slower = [(1.0, 7.0, -0.8, False), (0.5, 5.0, -0.1, False), (1.0, 4.5, 0.0, False)]
    assert _wish(slower) == [True, True, False]
    assert _wish([(1.0, 7.0, -0.8, False), (0.1, 5.0, -0.4, False)], corner=True) == [True, False]  # or it rolls past the corner
    assert _wish([(3.0, 5.0, -0.4, False)]) == [False]


def test_driving_away_is_not_an_option_while_a_star_is_on():
    """The anti-carjack rule asks wanted_since; it was only kept with --exit-on-wanted-s (D82: drove off from an officer)."""
    import inspect

    from opbridge.loop import vision

    src = inspect.getsource(vision)
    assert "wanted_since" in src and "exit_on_wanted_s" not in src


def _after_turn(samples, turned=68.0, past=True, hz=20):
    """samples: (seconds, speed, in the turn). [(time, still in the junction)] at every change."""
    rule, t, out = JustTurned(), 0.0, []
    for seconds, v, turning in samples:
        for _ in range(int(seconds * hz)):
            now = rule.update(t, v, turning, turned if turning else 0.0, past and turning)
            if not out or out[-1][1] != now:
                out.append((round(t, 2), now))
            t += 1 / hz
    return out


def test_a_light_seen_from_inside_the_junction_belongs_to_the_next_one():
    # 2026-12-20, D87: stopped 2 m behind its own right turn and was held there for 59 s by the light 100 m ahead
    assert _after_turn([(5.0, 2.0, True), (1.0, 1.7, False), (60.0, 0.0, False)]) == [(0.0, False), (5.0, True)]


def test_the_stop_line_of_the_next_junction_counts_again():
    # 2026-12-20, 13:20: the real stops came 23 to 34 m behind the turn, those inside the junction after 2, 7 and 13 m
    spans = _after_turn([(5.0, 2.0, True), (60.0, 2.0, False)])
    assert [s[1] for s in spans] == [False, True, False] and 12.0 < (spans[2][0] - 5.0) * 2.0 < 18.0


def test_a_turn_that_never_got_into_the_junction_does_not_count():
    assert _after_turn([(60.0, 0.0, True), (30.0, 0.0, False)], turned=2.0, past=False) == [(0.0, False)]
    assert _after_turn([(9.0, 2.0, True), (30.0, 0.0, False)], turned=9.0, past=True)[-1][1]  # far enough in, angle misread


def test_without_a_turn_nothing_changes():
    assert _after_turn([(30.0, 0.0, False), (30.0, 5.0, False)]) == [(0.0, False)]


RED, AMBER, GREEN = (40, 30, 200), (60, 170, 215), (70, 170, 50)  # BGR of the ring around the overexposed core


def _signal(*lamps_):
    """Dusk, dark housings; lamps_: (x, y, colour) with a cream core of 5 px in a ring of 9 px, as in D89."""
    b = np.full((1080, 1920, 3), (120, 150, 175), np.uint8)
    for x, y, colour in lamps_:
        cv2.circle(b, (x, y), 4, colour, -1)
        cv2.circle(b, (x, y), 2, (225, 250, 240), -1)
    return b


HAND = (1400, 330, RED)  # a pedestrian's red hand, always lit


def _changes(phases, every=0.5):
    """phases: (seconds, lamps). Returns the times at which "turned green" was reported."""
    g, t, out = GreenLight(), 0.0, []
    for seconds, lit in phases:
        picture = _signal(*lit)
        for _ in range(round(seconds / every)):
            if g.update(t, picture) == g.change_s:
                out.append(t)
            t += every
    return out


def test_lamps_of_a_signal_by_day():
    red, green = signal_lamps(_signal((1080, 262, RED), (1106, 262, GREEN), (900, 262, AMBER)))
    assert len(red) == 1 and len(green) == 1
    assert abs(red[0][0] + red[0][2] / 2 - 1080) < 2 and abs(green[0][0] + green[0][2] / 2 - 1106) < 2


def test_our_light_turns_green_while_a_red_hand_stays_lit():
    # 2026-12-20, D89: red for 14 s, green for 11 s, amber; the red hand beside it held the car for 60 s
    cycle = [(14.0, [HAND, (1080, 262, RED)]), (11.0, [HAND, (1106, 262, GREEN)]), (3.0, [HAND, (1093, 262, AMBER)])]
    out = _changes(cycle * 2)
    assert len(out) == 2 and 14.0 <= out[0] <= 15.0 and 42.0 <= out[1] <= 43.0


def test_a_signal_with_the_lamps_below_each_other():
    out = _changes([(5.0, [(1080, 240, RED)]), (5.0, [(1080, 266, GREEN)])])
    assert len(out) == 1


def test_what_is_not_a_change_to_green():
    assert not _changes([(20.0, [HAND, (1106, 262, GREEN)])])  # green all the time: says nothing about the red one
    assert not _changes([(10.0, [(1080, 262, RED), (1106, 262, GREEN)]), (10.0, [(1106, 262, GREEN)])])  # a green thing beside a lamp
    assert not _changes([(10.0, [(1080, 262, RED)]), (10.0, [(1400, 262, GREEN)])])  # another place
    assert not _changes([(10.0, [(1080, 262, RED)]), (10.0, [(1054, 262, GREEN)])])  # red is on the left
    assert not _changes([(10.0, [(1080, 262, RED)]), (10.0, [])])  # hidden by a truck
    assert not _changes([(10.0, [(1080, 262, RED)]), (0.5, [(1106, 262, GREEN)]), (10.0, [(1080, 262, RED)])])  # one picture only


def test_green_change_starts_over_after_a_pause():
    g = GreenLight()
    red, green = _signal((1080, 262, RED)), _signal((1106, 262, GREEN))
    assert not any(g.update(0.5 * k, red) for k in range(4))
    assert not any(g.update(60.0 + 0.5 * k, green) for k in range(6))  # nobody looked for a minute


def _pair_seconds(lit, seconds=5.0):
    g = GreenLight()
    picture = _signal(*lit)
    return [g.update(0.5 * k, picture) for k in range(round(seconds / 0.5))]


def test_two_green_lamps_at_the_same_height_are_our_light():
    # 2026-12-20, D88: both lamps green for 57 s, a red hand at the side and the red light of the next junction lower down
    ours = [(849, 274, GREEN), (974, 275, GREEN)]
    s = _pair_seconds([*ours, HAND, (980, 372, RED)])
    assert s[:2] == [0.0, 0.0] and all(x == GreenLight.pair_s for x in s[2:])


def test_green_lamps_that_say_nothing():
    assert not any(_pair_seconds([(849, 274, GREEN)]))  # one only: D85, the pin of the destination
    assert not any(_pair_seconds([(849, 274, GREEN), (974, 275, GREEN), (1100, 275, RED)]))  # red for one of the lanes
    assert not any(_pair_seconds([(849, 274, GREEN), (974, 300, GREEN)]))  # not at the same height
    assert not any(_pair_seconds([(190, 200, GREEN), (320, 201, GREEN)]))  # another direction, at the side
    assert not any(_pair_seconds([(849, 430, GREEN), (974, 430, GREEN)]))  # the next junction


def test_red_counts_again_as_soon_as_the_pair_is_gone():
    g = GreenLight()
    green, amber = _signal((849, 274, GREEN), (974, 275, GREEN)), _signal((830, 274, AMBER), (955, 275, AMBER))
    assert [g.update(0.5 * k, green) for k in range(4)][-1] == g.pair_s < 2.0
    assert not any(g.update(2.0 + 0.5 * k, amber) for k in range(4))


def test_a_larger_picture_gives_the_same():
    red, green = (cv2.resize(_signal(lamp), None, fx=1.5, fy=1.5, interpolation=cv2.INTER_LINEAR) for lamp in ((1080, 262, RED), (1106, 262, GREEN)))
    g = GreenLight()
    out = [g.update(0.5 * k, red if k < 5 else green) for k in range(9)]
    assert out.count(g.change_s) == 1


def test_a_red_light_missed_for_five_seconds_still_holds_the_car():
    """D108 (12-21, night): the lamps of our light were at the top edge of the picture and not found from 65.3 s to 70.0 s; both
    rules let go after 3 s and route following crossed at red. The car stays now, and goes RED_GAP_S after the last sighting."""
    from opbridge.supervisor import RED_GAP_S
    seen = lambda t: t < 30.3 or 35.0 <= t < 45.0  # noqa: E731
    (a, b), = _hold(70.0, red=seen)
    assert a == 0.0 and 45.0 + RED_GAP_S - 0.6 < b < 45.0 + RED_GAP_S + 0.1
    assert _stand(StoppedNoLane(), 40, red=seen) is None


def _turn(v0, asks, corner_m=12.0, red=lambda s: False, stood_before=False, turn_at=99.0, hz=20, seconds=14.0):
    """The bridge has the wheel from 0 m on and would drive at v0; the model asks for asks(metres driven) m/s². Returns (metres, km/h, held)."""
    rule, past, t, red_t, v, x, out = CrawlStop(), PastCorner(), 100.0, -1e9, v0, 0.0, []
    for _ in range(20):  # openpilot has the pedals, the turn is announced
        rule.update(t, 0.0 if stood_before else v0, False, True, 0.0, False, red_t)
        t += 1 / hz
    for _ in range(int(seconds * hz)):
        a = asks(x)
        if red(x):
            red_t = t
        heading = 0.0 if x < turn_at else 0.4
        rule.update(t, v, True, True, heading, rule.model_wish(t, v, a, v < 0.3 and a < 0.1, red_t), red_t, past.update(t, v, True, corner_m))
        slow = max(0.0, -a) if rule.listens else 0.0
        v = 0.0 if rule.holding and v < 0.6 else max(0.0, v - (3.0 if rule.holding else slow) / hz) if rule.holding or slow else min(v0, v + 1.5 / hz)
        x, t = x + v / hz, t + 1 / hz
        out.append((x, v * 3.6, rule.holding))
    return out


def test_up_to_the_turn_slowing_stays_with_openpilot():
    """2026-12-30, D412: line 13 m ahead at the hand-over, openpilot asked for -0.3 to -0.8 m/s², the car drove over it at 11 km/h"""
    asks = lambda x: float(np.interp(x, [0, 4, 8, 11.5, 13, 16], [-0.34, -0.24, -0.31, -0.81, -1.0, 0.5]))  # noqa: E731
    at_line = min(_turn(12 / 3.6, asks), key=lambda q: abs(q[0] - 11.5))
    assert at_line[1] < 8.5


def test_a_stop_before_the_turn_is_short_without_a_red_light_and_happens_once():
    out = _turn(12 / 3.6, lambda x: -1.2 if x < 9 else 0.0, corner_m=20.0)
    held = sum(h for *_, h in out) / 20
    assert 1.0 < held < 2.6 and min(v for _, v, _ in out) < 0.5
    assert out[-1][0] > 12.0  # goes on, although the model, standing, always says "stay"
    k = max(i for i, q in enumerate(out) if q[2])
    assert all(v > 1.0 for _, v, _ in out[k + 20:])


def test_the_model_no_longer_slows_the_car_once_it_turns_or_after_its_own_stop():
    slow = lambda x: -1.0  # noqa: E731
    assert min(v for _, v, _ in _turn(3.0, slow, turn_at=0.0, seconds=6)) > 10.0  # the view swings: its wish means nothing
    assert min(v for _, v, _ in _turn(3.0, slow, stood_before=True, seconds=6)) > 10.0  # openpilot has stopped at the line already


def test_a_red_light_missed_for_a_while_still_holds_the_turn():
    """D85: 3.8 s without the lamp while the model wanted to stop"""
    rule, t, red_t, held = CrawlStop(), 100.0, -1e9, []
    for i in range(20 * 20):
        s = i / 20
        if s < 5 or 8.8 < s < 12:
            red_t = t
        rule.update(t, 0.0, True, True, 0.0, rule.model_wish(t, 0.0, 0.0, True, red_t), red_t)
        held.append(rule.holding)
        t += 0.05
    assert all(held[10:16 * 20]) and not any(held[19 * 20:])
