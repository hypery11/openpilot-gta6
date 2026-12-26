"""Even pictures for openpilot (2026-12-26): it counts every picture as 50 ms. The game runs at 30 fps, so the newest picture was
33 or 66 ms after the last one, 18.2 a second (253 drives): to the model the car speeded up and slowed down all the time.
Now one picture leaves every 50 ms and the road in it is moved to that moment."""
import numpy as np

from opbridge.frames import ChaseCam, EvenClock, PictureLead, VCamSpec, VirtualCamera, picture_motion, sleep_until


def _run_clock(procs):
    c = EvenClock()
    t, sent = 0.0, []
    for p in procs:
        t += p  # working on the picture
        t = max(t, c.due(t))
        c.sent(t)
        sent.append(t)
    return np.diff(sent)


def test_even_clock_sends_every_50_ms():
    assert np.allclose(_run_clock([0.016, 0.012, 0.030, 0.016, 0.045, 0.010, 0.016]), 0.05)


def test_even_clock_does_not_catch_up_after_a_stall():
    """Two pictures back to back make modeld skip one (commIssue, 2026-11-20)."""
    g = _run_clock([0.016, 0.016, 0.120, 0.010, 0.010, 0.060, 0.016, 0.016])
    assert g.min() >= 0.048 - 1e-9
    assert abs(g[2] - 0.05) < 1e-9 and abs(g[-1] - 0.05) < 1e-9


def test_even_clock_never_runs_ahead():
    """D375: pictures sent every 48 ms (even = false) pushed the clock 2 ms further each time; switched on 25 s later, no picture
    left for 986 ms."""
    c = EvenClock()
    t = 5.0
    for _ in range(500):
        c.sent(t)
        t += 0.048
    assert c.due(t) - t <= 0.05


def test_picture_lead_with_two_very_different_ages():
    """D375, first pictures after the start: the median of two ages lay between them, none was near it -> not a number."""
    import warnings

    lead = PictureLead()
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # numpy only warns; the result was silently -0.05 s
        for due, t in ((10.0, 9.98), (10.05, 3.0), (10.10, 10.08), (10.15, 10.13)):
            s = lead.seconds(due, t)
    assert abs(s - PictureLead.LEAD_S) < 0.001


def test_sleep_until_is_exact_although_the_system_sleeps_too_long():
    now = [0.0]

    def sleep(s):
        now[0] += s * 1.35 + 0.0001

    sleep_until(0.030, clock=lambda: now[0], sleep=sleep)
    assert 0.030 <= now[0] < 0.031


def test_picture_lead_evens_out_a_30_fps_game():
    """Pictures 33 or 66 ms apart, shown every 50 ms: after moving them the shown moments are 50 ms apart."""
    lead = PictureLead()
    shown, raw = [], []
    for k in range(200):
        due = 10.0 + 0.05 * k
        src = np.floor((due - 0.018) * 30.0) / 30.0  # newest game picture when work on it starts
        shown.append(src + lead.seconds(due, src))
        raw.append(src)
    assert np.ptp(np.diff(raw)[60:]) > 0.03  # what openpilot got before
    assert np.ptp(np.diff(shown)[60:]) < 0.004


def test_picture_lead_works_with_any_clock_offset_and_is_limited():
    lead = PictureLead()
    for k in range(100):
        due = 5.0 + 0.05 * k
        s = lead.seconds(due, due - 3.0)  # constant offset between the two clocks
    assert abs(s - PictureLead.LEAD_S) < 1e-6
    assert lead.seconds(due + 0.05, due - 3.4) <= PictureLead.MAX_S + 1e-9  # stalled stream: do not run ahead for ever


def test_picture_motion_uses_the_geometry_of_the_picture():
    """The speed openpilot gets is scaled (about 0.82 for the small car), the road in the picture moves by the unscaled one.
    10 drives: the road moved 1.15x further than the hole filling pushed it (median)."""
    dx, dpsi = picture_motion((16.4, 0.1), 0.82, 0.05)
    assert abs(dx - 1.0) < 1e-6 and abs(dpsi - 0.005) < 1e-9
    assert picture_motion(None, 0.82, 0.05) is None
    assert picture_motion((10.0, 0.0), 0.0, 0.1) == (1.0, 0.0)  # no usable scale: as it is


def _vc():
    return VirtualCamera(ChaseCam(pitch_deg=6.5), VCamSpec(x_m=1.0, height_m=1.5, pitch_deg=0.0), temporal=False)


def _frame(vc, spots):
    nv12 = np.zeros((1620, 1920), np.uint8)
    nv12[1080:] = 128
    for u, v in spots:
        nv12[int(v) - 3: int(v) + 4, int(u) - 3: int(u) + 4] = 255
    return nv12


def _centre(vc, buf, u, v, r=60):
    y = np.frombuffer(buf, np.uint8)[: vc.stride * vc.y_height].reshape(vc.y_height, vc.stride)[:1208, :1928]
    a, b = max(0, int(v) - r), max(0, int(u) - r)
    ys, xs = np.nonzero(y[a: int(v) + r, b: int(u) + r] > 110)
    assert len(xs) > 0
    return xs.mean() + b, ys.mean() + a


def test_road_is_moved_to_the_moment_it_is_shown():
    """A mark 30 m ahead, shown when the car is 2 m further: it appears at 28 m. The sky does not move."""
    vc = _vc()
    us, vs = vc.ground_to_src(30.0, 1.5)
    sky = (700.0, 120.0)
    nv12 = _frame(vc, [(us, vs), sky])
    ud, vd = vc.ground_to_dst(28.0, 1.5)
    x, y = _centre(vc, vc.pack(nv12, ahead=(2.0, 0.0)), ud, vd, 40)
    assert abs(x - ud) < 3 and abs(y - vd) < 3
    a = np.frombuffer(vc.pack(nv12), np.uint8).copy()
    b = np.frombuffer(vc.pack(nv12, ahead=(2.0, 0.0)), np.uint8)
    top = vc.stride * 590
    assert np.array_equal(a[:top], b[:top])


def test_moving_the_road_and_turning_the_camera_work_together():
    """1.0 m further, turned left by 0.02 rad, camera turned 3 deg to the right: exact position of a road mark."""
    vc = _vc()
    us, vs = vc.ground_to_src(28.0, 0.5)
    dx, dpsi, yaw = 1.0, 0.02, 3.0
    x, y = 28.0 - dx * np.cos(dpsi / 2), 0.5 - dx * np.sin(dpsi / 2)
    a = -dpsi + np.radians(yaw)  # into the new heading, then into the camera turned right
    xc, yc = np.cos(a) * x - np.sin(a) * y, np.sin(a) * x + np.cos(a) * y
    ud, vd = vc.ground_to_dst(xc, yc)
    u, v = _centre(vc, vc.pack(_frame(vc, [(us, vs)]), yaw_deg=yaw, ahead=(dx, dpsi)), ud, vd, 40)
    assert abs(u - ud) < 3 and abs(v - vd) < 3


def test_vehicles_are_not_moved_with_the_road():
    """The car ahead drives too: it stays where it was seen."""
    vc = _vc()
    nv12 = np.full((1620, 1920), 60, np.uint8)
    nv12[1080:] = 128
    nv12[430:500, 1100:1200] = 255
    bb = [(1100.0, 430.0, 1200.0, 500.0, 28.0, False)]
    ud, vd = vc._dst_of(*vc._src_ray_at(1150.0, 465.0, 28.0))
    p = _centre(vc, vc.pack(nv12, billboards=bb), ud, vd, 150)
    q = _centre(vc, vc.pack(nv12, billboards=bb, ahead=(1.0, 0.0)), ud, vd, 150)
    assert abs(p[0] - q[0]) < 3 and abs(p[1] - q[1]) < 4


def test_picture_section_is_a_live_setting(tmp_path):
    from opbridge.settings import Settings

    f = tmp_path / "s.toml"
    f.write_text("[picture]\neven = false\n")
    s = Settings(files=[f])
    assert s["picture"].even is False
    assert Settings(files=[])["picture"].even is True
