"""Keep left next to a yellow line: no lane change when the line is missed in a few pictures (D47, 2026-12-20)."""
from opbridge.turnassist import KeepAssist
from opbridge.wrongway import LeftYellow, YellowLine


class Instr:
    kind, side, dist_m = "keep", "left", 130.0


def line(y):
    return [YellowLine(y, 0.0, 300)]


def drive(pictures, dt=0.2):
    """pictures: yellow lines per picture, 5 per second as in the bridge. Returns the phases of the keep rule."""
    ly, ka, out = LeftYellow(), KeepAssist(), []
    for i, lines in enumerate(pictures):
        t = 10.0 + i * dt
        for k in range(4):  # the control loop runs more often than the vision
            now = t + k * dt / 4
            out.append(ka.update(now, Instr(), 15.0, True, None, 0, left_yellow=ly.update(now, t, lines)))
    return out


def test_one_missed_picture_does_not_start_a_lane_change():
    assert set(drive([line(2.0), line(2.0), [], line(2.0), [], [], [], line(1.6), line(2.0)])) <= {"hold", ""}


def test_a_car_on_the_yellow_line_does_not_move_further_left():
    assert set(drive([line(0.4), line(0.0), line(0.3), [], line(-0.3), line(0.2)])) <= {"hold", ""}


def test_the_lane_change_starts_when_the_line_is_really_gone():
    p = drive([line(2.0)] * 3 + [[]] * 20)
    assert p[0] == "hold" and "signal" in p
    # 3 s after the last sighting (third picture at 10.4 s), not earlier
    assert abs(p.index("signal") * 0.05 - (0.4 + 3.0)) < 0.11, p.index("signal")


def test_lines_that_say_nothing_about_a_lane_on_the_left():
    for y in (-2.0, 6.0):  # on the right (wrong side, handled elsewhere), or with a whole lane in between
        assert drive([line(y)])[0] == "signal", y


def test_an_old_measurement_is_not_renewed():
    ly = LeftYellow()
    assert ly.update(10.0, 10.0, line(2.0)) and ly.update(12.9, 10.0, line(2.0))
    assert not ly.update(13.1, 10.0, line(2.0))  # the vision stopped: the same old lines do not count for ever
