"""The speed: the middle one of the optical flow, openpilot's own reading and what our pedals make of the last estimate; and the
road drawn under our own car must not tell openpilot how fast we think we are."""
import numpy as np
import pytest

from opbridge.frames import ChaseCam, VCamSpec, VirtualCamera
from opbridge import profiles
from opbridge.state import MotionEstimator, SpeedSources, accel_bounds

DT = 0.05


def drive(flow, co, thr, brk=0.0, v0=0.0, seconds=6.0, driving=True):
    """flow, co: functions of (t, estimate); the reading of openpilot is given as true speed (before co_scale)."""
    s, m, t = SpeedSources(1.17), MotionEstimator(max_accel=5.0), 100.0
    m.update(t, v0, 0.0)
    m.speed.hist.extend([v0] * 5)
    out = []
    for i in range(int(seconds / DT)):
        t += DT
        c = co(i * DT, m.speed.v)
        v = s.merge(flow(i * DT, m.speed.v), None if c is None else c * s.co_scale, m.speed.v, thr if driving else None, brk, DT)
        m.update(t, v, 0.0, accel_bounds(thr, brk) if driving else None)
        out.append(m.speed.v)
    return np.array(out)


def test_two_sources_that_agree_give_the_speed():
    assert drive(lambda t, v: 15.0, lambda t, v: 15.0, 0.3, v0=14.0)[-1] == pytest.approx(15.0, abs=0.3)


def test_a_flow_that_drops_to_zero_changes_little():
    # D107, D299, D317: dark road, the flow reads 0 or half the speed under throttle; four rules stood here before
    v = drive(lambda t, v: 0.0 if t > 1 else 16.0, lambda t, v: 16.0, 0.35, v0=16.0)
    assert v.min() > 14.0


def test_a_truck_passing_a_standing_start_does_not_hold_the_speed_down():
    v = drive(lambda t, v: -11.0, lambda t, v: min(10.0, 3.0 * t), 0.45, seconds=4.0)  # D349
    assert v[-1] > 5.0


def test_no_flow_at_all_takes_openpilot():
    assert drive(lambda t, v: None, lambda t, v: 20.0, 0.3, v0=12.0, seconds=8.0)[-1] == pytest.approx(20.0, abs=0.5)


def test_moving_off_into_a_turn_without_flow():
    # D66 at night: 17 m counted, 36 m driven, because the estimate stayed near standstill
    true = lambda t: max(0.0, 1.5 * (t - 2.0))  # noqa: E731
    v = drive(lambda t, v: 0.0 if t < 2.0 else None, lambda t, v: true(t), 0.4, seconds=6.0)
    assert v[-1] == pytest.approx(true(6.0), rel=0.15)


def test_one_wild_reading_of_openpilot_changes_little():
    v = drive(lambda t, v: None, lambda t, v: 40.0 if 3.0 < t < 3.08 else 10.0, 0.2, v0=10.0)
    assert v.max() < 10.5


def test_openpilot_reading_too_fast_does_not_carry_the_estimate_away():
    # little to see on bare concrete: openpilot takes the usual speed of such a road (D380: 83 at a true 45)
    v = drive(lambda t, v: 13.0, lambda t, v: 20.0, 0.25, v0=13.0, seconds=8.0)
    assert v.max() < 14.0


def test_the_estimate_does_not_freeze_between_two_sources_that_disagree():
    # D377: flow 8, openpilot 18 for 10 s under half throttle: the middle one must not be "as before" for ever
    v = drive(lambda t, v: 8.0, lambda t, v: 18.0, 0.5, v0=9.0, seconds=8.0)
    assert v[-1] > 14.0


def test_standing_still_reads_zero():
    assert drive(lambda t, v: 0.0, lambda t, v: 0.0, 0.0, v0=0.0).max() == 0.0
    assert drive(lambda t, v: 0.0, lambda t, v: 0.0, 0.0, brk=0.4, v0=8.0)[-1] < 0.1


def test_without_openpilot_the_flow_alone():
    s = SpeedSources()
    assert s.merge(7.0, None, 5.0, 0.3, 0.0, DT) == 7.0
    assert s.merge(None, None, 5.0, 0.3, 0.0, DT) is None
    assert s.merge(-4.0, None, None, None, 0.0, DT) == -4.0  # reversing with the camera turned round


def test_somebody_else_drives():
    # our pedals say nothing then: the third value is the estimate as it is
    s = SpeedSources()
    assert s.merge(5.0, 15.0 * s.co_scale, 9.0, None, 0.0, DT) == pytest.approx(9.0)


def _camera():
    return VirtualCamera(ChaseCam(pitch_deg=6.4), VCamSpec(x_m=1.0, height_m=1.5, pitch_deg=0.0), ego_rect=(0.42, 0.53, 0.59, 0.81))


def _road(shift_m: float, vc, line_m: float | None = None, stop_m: float | None = None) -> np.ndarray:
    """The chase camera's picture of a road covered with stones, after driving shift_m; line_m: grey road with a white line there;
    stop_m: grey road with a stop line across it, 0.5 m long, so far ahead of the chase camera at first."""
    src = vc.src
    tex = np.random.default_rng(3).integers(60, 200, (512, 128)).astype(np.uint8)
    img = np.full((src.height * 3 // 2, src.width), 128, np.uint8)
    u = np.arange(src.width) - 0.5 * src.width
    for r in range(src.height // 2, src.height):
        down = np.arctan((r - 0.5 * src.height) / src.focal) + np.radians(src.pitch_deg)
        if down < 0.03:
            continue
        ahead = src.height_m / np.tan(down)
        side = u / src.focal * np.hypot(ahead, src.height_m) * np.cos(down - np.radians(src.pitch_deg))
        if stop_m is not None:
            img[r] = np.where((np.abs(side) < 2.5) & (abs(ahead + shift_m - stop_m) < 0.25), 220, 90)
        elif line_m is None:
            img[r] = tex[int((ahead + shift_m) * 3) % 512, (side * 3).astype(int) % 128]
        else:
            img[r] = np.where(np.abs(side - line_m) < 0.1, 230, 90)
    return img


def _filled(speed: float, sharp: bool = False):
    vc = _camera()
    if sharp:
        vc._smooth_fill = lambda y, uv, motion: (y, uv)
    a = b = None
    for i in range(30):
        vc.pack(_road(0.5 * i, vc), (speed * DT, 0.0))
        a, b = b, vc.y[: vc.dst_h, : vc.dst_w].astype(int).copy()
    return vc, a, b


def test_the_filled_road_has_no_moving_texture():
    # and not because it is empty: without the averaging the stones are there
    vc, a, b = _filled(10.0)
    inner = np.zeros_like(vc.gfill_y)
    y0, y1 = (vc.roi[1] + 3 * vc.roi[3]) // 4, vc.roi[3]
    inner[y0:y1] = vc.gfill_y[y0:y1]
    assert inner.sum() > 1000
    seen = np.zeros_like(inner)
    seen[y0:y1] = ~vc.gfill_y[y0:y1]
    rough = lambda im, m: np.abs(np.diff(im, axis=0))[m[1:] & m[:-1]].mean()  # noqa: E731
    assert rough(b, inner) < 0.35 * rough(b, seen)


def test_the_filled_road_does_not_depend_much_on_our_speed():
    # before 2026-12-29 openpilot read our own speed back from it (echo 1.0 below 25 km/h) and confirmed every estimate that was too high
    diff = {}
    for sharp in (False, True):
        (vc, _, slow), (_, _, fast) = _filled(2.0, sharp), _filled(20.0, sharp)
        diff[sharp] = np.abs(slow - fast)[vc.gfill_y].mean()
    # the coarse blocks of this road are hard to average; on recorded roads openpilot reads 0.05 of a change of our speed back (18 pieces,
    # 2026-12-30), without the averaging 0.8-1.0
    assert diff[True] > 20.0 and diff[False] < 0.6 * diff[True]


def test_lane_lines_stay_in_the_filled_road():
    vc = _camera()
    for i in range(20):
        vc.pack(_road(0.6 * i, vc, line_m=1.8), (0.6, 0.0))
    y = vc.y[: vc.dst_h, : vc.dst_w].astype(int)
    rows = [r for r in range(vc.roi[1] + 40, vc.roi[3], 40) if vc.gfill_y[r].sum() > 100]
    contrast = [np.max(y[r][vc.gfill_y[r]]) - np.median(y[r][vc.gfill_y[r]]) for r in rows]
    assert len(rows) > 3 and np.median(contrast) > 40


def test_the_factor_of_openpilots_reading_follows_the_camera_of_the_profile():
    # 1.17 everywhere made the simulated car 17 % too fast: 189 pictures in contact with another car (2026-12-29)
    assert profiles.get("gta-vcam").co_scale == pytest.approx(1.17, abs=0.02)
    assert profiles.get("simgta-vcam").co_scale == pytest.approx(0.94, abs=0.02)


def test_averaging_the_fill_leaves_a_lane_line_where_it_is():
    # averaged only forwards along our own path, a line stood up to 0.27 m further out when the car turned more than the road; that
    # looks like a tighter curve, so openpilot turned still more: standing starts in curves ended in the next lane (simulator, 2026-12-30)
    vc = VirtualCamera(ChaseCam(hfov_deg=70.0, height_m=3.1, pitch_deg=6.5, x_m=-9.6), VCamSpec(x_m=1.0, height_m=1.5, pitch_deg=0.0),
                       ego_rect=(0.42, 0.53, 0.59, 0.81))
    h, w = vc.gfill_y.shape
    f, cx, hz = vc.f, w / 2, h / 2
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ahead = np.where(yy > hz + 2, f * 1.5 / np.maximum(yy - hz, 1e-3), 1e6)
    left = (cx - xx) * ahead / f
    vc.gfill_y[:] = ahead < 40  # judge the average itself, not where it is used
    y = np.where((np.abs(left - 1.0) < 0.08) & (ahead < 60), 200, 60).astype(np.uint8)
    out, _ = vc._smooth_fill(y, np.full((h // 2, w // 2, 2), 128, np.uint8), (0.5, 0.5 / 125))
    for x in (8.0, 10.0, 14.0):
        row = out[int(round(hz + f * 1.5 / x))].astype(float) - 60
        seen = np.clip(row, 4, None) - 4
        assert (cx - (seen * np.arange(w)).sum() / seen.sum()) * x / f == pytest.approx(1.0, abs=0.06), x
        assert row.max() > 25  # and is still a line, although 16 cm wide and blurred by the turn


def test_pulling_away_is_not_read_too_slow_because_openpilot_is_late():
    # openpilot's reading is 0.4 s old; at 1.6 m/s2 that is 2 km/h, and a speed that is too low asks for too much steering
    true = lambda t: 1.6 * t  # noqa: E731
    v = drive(lambda t, v: None, lambda t, v: true(max(0.0, t - 0.4)), 0.5, seconds=5.0)
    assert v[-1] == pytest.approx(true(5.0), abs=0.35)


def test_a_stop_line_under_the_car_is_one_line_in_its_place():
    """2026-12-30, D408/D412/D413: eight pale bars over 8 m instead of the line, and openpilot let go of the brake"""
    vc, step, stop = _camera(), 0.3, 26.0
    for i in range(33):  # until it is 6.5 m ahead of the virtual camera, in the middle of the hidden road
        vc.pack(_road(step * i, vc, stop_m=stop), (step, 0.0))
    y = vc.y[: vc.dst_h, : vc.dst_w].astype(int)
    rows = np.arange(vc.roi[1] + 6, vc.roi[3] - 6)
    mid = y[rows, vc.dst_w // 2 - 20: vc.dst_w // 2 + 20].mean(1)
    assert vc.gfill_y[rows, vc.dst_w // 2].all()
    ahead = vc.f * vc.vc.height_m / (rows + 0.5 - 0.5 * vc.dst_h)
    want = stop - step * 32 - (vc.vc.x_m - vc.src.x_m)
    line = np.abs(ahead - want) < 0.15
    assert mid[line].min() > 170  # there it is ...
    assert mid[np.abs(ahead - want) > 0.6].max() < 100  # ... and nowhere else


def test_dashes_of_a_lane_line_are_still_averaged():
    """They pass all the time: moved with our own speed they would tell openpilot our own estimate again"""
    vc = _camera()
    y = np.full((vc.dst_h, vc.dst_w), 90, np.uint8)
    yy, xx = np.mgrid[0:vc.dst_h, 0:vc.dst_w].astype(np.float32)
    ahead = np.where(yy > vc.dst_h / 2 + 2, vc.f * vc.vc.height_m / np.maximum(yy - vc.dst_h / 2, 1e-3), 1e6)
    left = (vc.dst_w / 2 - xx) * ahead / vc.f
    y[(np.abs(left - 1.0) < 0.08) & (ahead % 4.0 < 1.5)] = 220
    x0, y0, x1, y1 = vc.roi
    small = y[y0:y1, x0:x1][::2, ::2][: (y1 - y0) // 2, : (x1 - x0) // 2]
    assert vc._paint_across(small.copy(), (0.5, 0.0)) is None
