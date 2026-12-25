"""The turn after a turn: the 5 s pause afterwards hid it (2026-12-20, D77: left, then right 44 m on; openpilot had sped up to 27 km/h
and the car was 10 m from the corner when slowing down began)."""
from opbridge.navinstr import TurnInstr
from opbridge.turnassist import TurnAssist


def after_left_turn() -> TurnAssist:
    ta = TurnAssist()
    ta.side = "left"
    ta._go("cooldown", 100.0, "lane found")
    return ta


def first_approach(ta, instr, engaged=True, v=4.0, until=104.9):
    t = 100.1
    while t < until:
        if ta.update(t, instr(t), 0.0, v, engaged, lane_ok=True) == "approach":
            return t
        t += 0.1
    return None


def test_the_next_turn_is_seen_during_the_pause():
    t = first_approach(after_left_turn(), lambda t: TurnInstr("right", 34.0 - 4.0 * (t - 100.0)))
    assert t is not None and t < 101.2


def test_a_second_turn_to_the_same_side_counts_when_it_is_farther_away():
    assert first_approach(after_left_turn(), lambda t: TurnInstr("left", 60.0 - 4.0 * (t - 100.0))) is not None


def test_the_turn_just_made_does_not_start_again():
    assert first_approach(after_left_turn(), lambda t: TurnInstr("left", 0.0)) is None


def test_one_odd_reading_does_not_end_the_pause():
    assert first_approach(after_left_turn(), lambda t: TurnInstr("right", 40.0) if 101.0 < t < 101.4 else TurnInstr("left", 0.0)) is None


def test_the_pause_stays_while_openpilot_has_not_taken_over():
    """run.py follows the route again only out of the pause (resume)."""
    ta = after_left_turn()
    assert first_approach(ta, lambda t: TurnInstr("right", 34.0), engaged=False) is None
    assert ta.phase == "cooldown" and ta.resume(104.9, "test")


def test_no_waiting_time_when_no_turn_was_made():
    # 2026-12-20, D87 (the same in two other drives): 18 m before a right turn route following had helped for 1.3 s without a turn;
    # the 5 s of cooldown then ran until the car was in the junction at 27 km/h
    ta = TurnAssist()
    ta.start_crawl(100.0, "the GPS line bends away")
    ta._go("cooldown", 101.3, "lane found")
    phases = [(round(101.3 + k / 20, 2), ta.update(101.3 + k / 20, TurnInstr("right", 17.0), 0.0, 4.0, True)) for k in range(1, 41)]
    assert next(t for t, p in phases if p == "approach") < 102.2


def test_an_old_turn_does_not_hold_back_the_next_one():
    ta = TurnAssist()
    ta.done = ("right", 50.0)  # made 51 s ago, the same side
    ta.start_crawl(100.0, "the GPS line bends away")
    ta._go("cooldown", 101.3, "lane found")
    assert "approach" in [ta.update(101.3 + k / 20, TurnInstr("right", 17.0), 0.0, 4.0, True) for k in range(1, 41)]
