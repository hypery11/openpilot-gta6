"""DistCheck: distance readings of the turn instruction that fall faster than a car drives are held back (blurred digits)."""
from opbridge.navinstr import DistCheck, TurnInstr


def feed(seq, step=0.5):
    c = DistCheck()
    out = []
    for i, d in enumerate(seq):
        r = c.update(i * step, None if d is None else TurnInstr("left", d))
        out.append(None if r is None else r.dist_m)
    return out


def test_d125_dropped_digits_are_held_back():
    # 2026-12-22 D125: "111" read as 11, "107" as 1, the next readings right
    assert feed([139, 134, 11, 107, 1, 96, 93]) == [139, 134, None, 107, None, 96, 93]


def test_normal_countdown_passes():
    seq = [80, 74, 68, 61, 55, 49, 42, 36, 30, 24, 17, 11, 5, 0]
    assert feed(seq) == seq


def test_fast_motorway_countdown_passes():
    seq = [300, 285, 270, 255, 240]  # 30 m/s, readings 0.5 s apart
    assert feed(seq) == seq


def test_real_fall_is_taken_two_readings_later():
    # route recalculated: the turn is suddenly 40 m away and stays there
    assert feed([200, 195, 40, 37, 34, 31]) == [200, 195, None, None, 34, 31]


def test_d125_live_readings_two_misreads_that_fit_each_other():
    # live: 134, then 11 and 1 (they fit each other), then right again
    assert feed([134, 11, 1, 96, 9, 93]) == [134, None, None, 96, None, 93]


def test_rise_is_always_taken():
    assert feed([5, 0, 0, 180, 176]) == [5, 0, 0, 180, 176]


def test_after_a_gap_anything_is_taken():
    c = DistCheck()
    assert c.update(0.0, TurnInstr("right", 150)).dist_m == 150
    assert c.update(5.0, TurnInstr("right", 20)).dist_m == 20  # box was hidden for 5 s


def test_no_box_and_unreadable_pass_through():
    c = DistCheck()
    assert c.update(0.0, None) is None
    r = c.update(0.5, TurnInstr("left", None))
    assert r is not None and r.dist_m is None


def test_held_back_reading_keeps_side_and_kind():
    c = DistCheck()
    c.update(0.0, TurnInstr("right", 120, "turn"))
    r = c.update(0.5, TurnInstr("right", 12, "turn"))
    assert (r.side, r.kind, r.dist_m) == ("right", "turn", None)


def test_two_misreads_that_disagree_are_both_held_back():
    assert feed([130, 13, 1, 120]) == [130, None, None, 120]


def test_d125_replay_burst_of_three_agreeing_misreads():
    # offline 2 Hz replay of D125: 125 (right), then 12, 11, 1 for 1.5 s (cut-off digits that agree), then 96
    assert feed([125, 12, 11, 1, 96]) == [125, None, None, None, 96]


def test_d126_leading_digit_lost():
    # D126 27 s: "138" read as 38
    assert feed([141, 38, 135]) == [141, None, 135]


def test_three_digit_to_two_digit_countdown_passes():
    seq = [110, 104, 99, 93, 88]
    assert feed(seq) == seq
