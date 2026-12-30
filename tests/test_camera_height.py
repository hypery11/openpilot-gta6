"""The chase camera is higher behind a tall vehicle; openpilot then sees narrower lanes. The lane width tells within seconds."""
import numpy as np
import pytest

from opbridge.camheight import CameraHeight, CameraHeightConfig


def lanes(c, width, seconds, t=0.0, prob=0.9, v=12.0, yaw=0.0):
    """20 model pictures a second; returns the first new scale and the time after it."""
    for _ in range(int(seconds * 20)):
        t += 0.05
        s = c.see(t, width, prob, v, yaw)
        if s is not None:
            return s, t
    return None, t


def test_never_measured_takes_the_width_after_a_few_seconds():
    s, t = lanes(CameraHeight(None), 2.15, 20.0)
    assert s == pytest.approx(1.30, abs=0.03) and t < 6.0
    assert lanes(CameraHeight(None), 3.5, 20.0)[0] == pytest.approx(0.80, abs=0.02)


def test_the_same_car_on_narrow_and_wide_roads_changes_nothing():
    """Small car, 288 drives: the width alone gives 0.67 to 0.95 for a true 0.80."""
    for width in (2.95, 3.5, 4.1):
        assert lanes(CameraHeight(0.80), width, 60.0)[0] is None


def test_notices_the_pickup_after_the_small_car_and_back():
    s, t = lanes(CameraHeight(0.80), 2.2, 30.0)
    assert s == pytest.approx(1.27, abs=0.03) and t < 12.0
    s, t = lanes(CameraHeight(1.32), 3.5, 30.0)
    assert s == pytest.approx(0.80, abs=0.02) and t < 12.0


def test_only_sure_lines_on_a_straight_road_at_speed_count():
    for kw in ({"prob": 0.5}, {"yaw": 0.08}, {"v": 3.0}):
        assert lanes(CameraHeight(None), 2.15, 30.0, **kw)[0] is None


def test_the_same_body_in_the_picture_is_the_same_car():
    """Four of 276 drives of the small car were on really narrow (or very wide) lanes. Its body is 0.174-0.21 of the picture wide, the pickup's
    0.154-0.172."""
    c = CameraHeight(0.80, body=0.186)
    c.body_now = 0.194
    assert lanes(c, 2.45, 60.0)[0] is None
    c = CameraHeight(0.80, body=0.186)
    c.body_now = 0.161
    assert lanes(c, 2.2, 60.0)[0] == pytest.approx(1.27, abs=0.03)


def test_measures_again_after_a_change():
    """Far too high a camera: the model sees the lanes less narrow than they are (pickup 1.17-1.23 at first, 1.24-1.31 the second time,
    true 1.32). see() gets the width in the old geometry again, so a better value shows as a narrower lane."""
    c = CameraHeight(0.80)
    s1, t = lanes(c, 2.35, 30.0)
    s2, t2 = lanes(c, 2.13, 30.0, t)
    assert s1 == pytest.approx(1.19, abs=0.02) and s2 == pytest.approx(1.31, abs=0.02)
    assert t2 - t > 3.0, "the model has to forget the old view first"
    assert lanes(c, 2.13, 30.0, t2)[0] is None and c.done


def test_never_goes_on_changing():
    c, t, n = CameraHeight(None), 0.0, 0
    for k in range(20):
        s, t = lanes(c, 2.0 if k % 2 else 3.5, 20.0, t)
        n += s is not None
    assert n <= 4 and c.done


def test_a_clearly_different_body_needs_less_from_the_lanes():
    """2026-12-22: the pickup on wide lanes gave only 1.01 (1.26 x the small car's scale)."""
    c = CameraHeight(0.80, body=0.186)
    c.body_now = 0.157
    assert lanes(c, 2.76, 30.0)[0] == pytest.approx(1.01, abs=0.02)
    assert lanes(CameraHeight(0.80), 2.76, 30.0)[0] is None  # body not known: not enough
    c = CameraHeight(0.80, body=0.186)
    c.body_now = 0.205  # measured a little wide, on the wide lanes of a motorway
    assert lanes(c, 4.05, 30.0)[0] is None


def test_waits_for_the_measured_body_when_one_is_stored():
    c = CameraHeight(0.80, body=0.186)
    s, t = lanes(c, 2.2, 30.0)
    assert s is None and not c.done
    c.body_now = 0.161
    assert lanes(c, 2.2, 5.0, t)[0] is not None


def test_says_it_once_until_the_player_gets_into_a_car_again():
    c = CameraHeight(0.80)
    s, t = lanes(c, 2.2, 30.0)
    assert s is not None
    assert lanes(c, 2.2, 30.0, t)[0] is None and c.done
    assert lanes(c, 3.5, 60.0, t + 30.0)[0] is None, "a wide road later in the drive is not another car"
    c.reset(s)
    assert lanes(c, 3.5, 60.0, t + 60.0)[0] == pytest.approx(0.80, abs=0.02)


def test_a_width_no_vehicle_gives_is_not_used():
    """Two lines that are not one lane (a whole carriageway, a bike lane)."""
    assert lanes(CameraHeight(None), 7.5, 30.0)[0] is None
    assert lanes(CameraHeight(None), 1.0, 30.0)[0] is None


def test_can_be_switched_off():
    assert lanes(CameraHeight(None, CameraHeightConfig(enabled=False)), 2.15, 30.0)[0] is None


# --- the picture and the speed follow the height ---------------------------------------------------------------------


def test_geometry_leaves_the_small_car_alone_and_scales_a_tall_one():
    from opbridge.camheight import geometry

    for scale in (0.72, 0.80, 0.87):
        assert geometry(scale, 0.80) == 1.0
    assert geometry(1.32, 0.80) == pytest.approx(1.65)
    assert geometry(1.0, 1.0) == 1.0  # simulator


def test_virtual_camera_moves_to_a_higher_chase_camera():
    """The same ground point is found again when only the assumed chase camera changes to the real one."""
    from opbridge.frames import ChaseCam, VCamSpec, VirtualCamera

    low = ChaseCam(height_m=3.1, x_m=-9.6, pitch_deg=6.4)
    vc = VirtualCamera(low, VCamSpec(x_m=1.0, height_m=1.5))
    want = VirtualCamera(ChaseCam(height_m=5.1, x_m=-15.8, pitch_deg=6.4), VCamSpec(x_m=1.0, height_m=1.5), boxes_h=3.1)
    assert vc.set_src_geometry(5.1, -15.8, background=False)
    assert vc.ground_to_src(15.0, 1.75) == pytest.approx(want.ground_to_src(15.0, 1.75))
    assert vc.src.pitch_deg == 6.4 and vc.fill_frac_model == pytest.approx(want.fill_frac_model)
    vc.set_src_pitch(6.8, background=False)
    assert vc.src.height_m == 5.1, "a later pitch correction keeps the height"


def test_vehicle_state_is_stored_per_profile(tmp_path, monkeypatch):
    from opbridge import routeodo as ro

    monkeypatch.setattr(ro, "STATE", tmp_path / "s.json")
    assert ro.stored("gta-vcam") is None and ro.load_body("gta-vcam") is None
    ro.save_scale(1.3, "gta-vcam")
    ro.save_body(0.161, "gta-vcam")
    assert ro.stored("gta-vcam") == 1.3 and ro.load_body("gta-vcam") == 0.161 and ro.stored("simgta-vcam") is None


class _Lines:
    def __init__(self, width):
        import types

        line = lambda y: types.SimpleNamespace(x=[0.0, 50.0], y=[y, y], z=[0.0, 0.0])  # noqa: E731
        self.laneLines = [line(-3 * width / 2), line(-width / 2), line(width / 2), line(3 * width / 2)]
        self.laneLineProbs = [0.5, 0.9, 0.9, 0.5]


def _bridge(monkeypatch, tmp_path, scale, body, profile="gta-vcam"):
    import threading
    import types

    from opbridge import profiles, routeodo as ro
    from opbridge.frames import VirtualCamera
    from opbridge.loop.calib import CalibMixin

    monkeypatch.setattr(ro, "STATE", tmp_path / "s.json")
    p = profiles.get(profile)
    b = CalibMixin()
    b.profile, b.chase = p, p.chase()
    b.packer = VirtualCamera(b.chase, p.vcam)
    b.speed_scale, b.calib = scale, ro.SpeedScaleCalibrator(scale)
    b.cam_height = CameraHeight(scale, None, body)
    b.geo_k, b.geo_want, b.chase_ref = 1.0, None, p.chase()
    b.rec_phase, b.on_foot, b.ap_skip_until, b.gain_adapt_reset = "", False, 0.0, False
    b.lock = threading.Lock()
    b.ego_finder, b.own_box_saved, b.mask_margin_top = None, None, 0.03
    b._chase_view = lambda now: True
    b.args = types.SimpleNamespace(cruise_kph=60.0)
    return b, ro


def test_a_change_to_the_pickup_changes_speed_picture_and_memory(monkeypatch, tmp_path):
    import time

    b, ro = _bridge(monkeypatch, tmp_path, 0.80, 0.186)
    b.sm = {"modelV2": _Lines(2.15)}
    b.cam_height.body_now = 0.161
    for k in range(400):
        b._camera_height(k * 0.05, 12.0, 0.0)
    for k in range(100):  # the tables are rebuilt in the background
        if b.geo_k != 1.0 and not b.packer._building:
            break
        time.sleep(0.05)
        b._camera_height(20.0 + k * 0.05, 12.0, 0.0)
    assert b.speed_scale == b.calib.scale == pytest.approx(1.30, abs=0.02)
    assert b.geo_k == pytest.approx(b.speed_scale / 0.80)
    assert b.chase.height_m == pytest.approx(3.1 * b.geo_k) and b.chase.x_m == pytest.approx(-9.6 * b.geo_k)
    assert ro.stored("gta-vcam") == pytest.approx(b.speed_scale, abs=1e-3) and ro.load_body("gta-vcam") == 0.161
    assert b.gain_adapt_reset


def test_the_small_car_keeps_everything(monkeypatch, tmp_path):
    b, ro = _bridge(monkeypatch, tmp_path, 0.80, None)
    b.sm = {"modelV2": _Lines(3.6)}
    b.cam_height.body_now = 0.186
    for k in range(400):
        b._camera_height(k * 0.05, 12.0, 0.0)
    assert b.speed_scale == 0.80 and b.geo_k == 1.0 and b.geo_want is None and not b.gain_adapt_reset
    assert ro.load_body("gta-vcam") == 0.186, "remembered, to tell it from another car next time"


def test_width_is_read_in_the_geometry_in_use(monkeypatch, tmp_path):
    """Behind the pickup with its height known openpilot sees 3.5 m lanes; that must not look like the small car."""
    b, _ = _bridge(monkeypatch, tmp_path, 1.32, None)
    b.geo_k = 1.65
    b.sm = {"modelV2": _Lines(3.5)}
    for k in range(400):
        b._camera_height(k * 0.05, 12.0, 0.0)
    assert b.speed_scale == 1.32 and b.cam_height.done and b.cam_height.by_width == pytest.approx(1.32, abs=0.03)


def test_the_simulator_stores_nothing(monkeypatch, tmp_path):
    b, ro = _bridge(monkeypatch, tmp_path, 1.0, None, "simgta-vcam")
    b.sm = {"modelV2": _Lines(1.8)}
    for k in range(400):
        b._camera_height(k * 0.05, 12.0, 0.0)
    assert b.speed_scale == pytest.approx(1.55, abs=0.02) and not ro.STATE.exists()


def test_the_own_car_is_remembered_with_the_camera_height(monkeypatch, tmp_path):
    """2026-12-28 (D378): started with the pickup's camera height but the small car's boxes, openpilot took the pickup's roof for a car
    7 m ahead and stopped."""
    import types

    b, ro = _bridge(monkeypatch, tmp_path, 1.32, 0.161)
    ro.save_own_box((0.4, 0.5, 0.6, 0.9, 0.02))
    box = (0.412, 0.488, 0.605, 0.857)
    b.packer.set_ego_rect(box, background=False)
    b.ego_finder = types.SimpleNamespace(n_seen=5)
    b.cam_height.done = True
    b._camera_height(1.0, 12.0, 0.0)
    assert ro.load_own_box()[0] == 0.4, "seen only a few times"
    b.ego_finder.n_seen = 20
    b._camera_height(2.0, 12.0, 0.0)
    assert ro.load_own_box() == (*box, 0.03) and ro.load_own_box("simgta-vcam") is None
    ro.save_scale(1.3)
    assert ro.load_own_box() == (*box, 0.03) and ro.stored() == 1.3


def test_another_vehicle_forgets_the_old_box(monkeypatch, tmp_path):
    b, ro = _bridge(monkeypatch, tmp_path, 0.80, 0.186)
    ro.save_own_box((0.4, 0.5, 0.6, 0.9, 0.02))
    b.sm = {"modelV2": _Lines(2.15)}
    b.cam_height.body_now = 0.161
    for k in range(200):
        b._camera_height(k * 0.05, 12.0, 0.0)
    assert b.speed_scale > 1.2 and ro.load_own_box() is None


def test_the_new_vehicle_is_remembered_before_its_height_is_final(monkeypatch, tmp_path):
    """2026-12-30 (D413/D414): the height was stored, the box only with the last of several corrections, and the drive ended before it.
    The next one started with the height alone and stood 60 s behind its own tailgate."""
    import types

    b, ro = _bridge(monkeypatch, tmp_path, 0.80, 0.186)
    ro.save_own_box((0.4, 0.5, 0.6, 0.9, 0.02))
    box = (0.412, 0.488, 0.605, 0.857)
    b.packer.set_ego_rect(box, background=False)
    b.ego_finder, b.own_box_saved = types.SimpleNamespace(n_seen=20), (*box,)
    b.packer.set_src_geometry = lambda *a: False  # the picture stays as it is: widths as in the 3.1 m geometry
    b.sm = {"modelV2": _Lines(2.3)}
    b.cam_height.body_now = 0.161
    k = 0
    while b.cam_height.again == 0:
        b._camera_height(k * 0.05, 12.0, 0.0)
        k += 1
    assert ro.load_own_box() is None and not b.cam_height.done
    b._camera_height(k * 0.05, 12.0, 0.0)
    assert ro.load_own_box() == (*box, 0.03), "with the first height, not with the last"
    b.sm = {"modelV2": _Lines(2.0)}
    for q in range(k, k + 400):
        b._camera_height(q * 0.05, 12.0, 0.0)
        assert ro.load_own_box() == (*box, 0.03), "a better height is not another vehicle"
    assert b.cam_height.again >= 2


@pytest.mark.parametrize("bad", ["x", [0.4, 0.5, 0.6], [0.6, 0.5, 0.4, 0.9, 0.0], [0.4, 0.5, 1.6, 0.9, 0.0], [0.4, 0.5, 0.6, 0.9, 0.5], [None] * 5, 3.0])
def test_a_broken_own_box_is_ignored(monkeypatch, tmp_path, bad):
    from opbridge import routeodo as ro

    monkeypatch.setattr(ro, "STATE", tmp_path / "s.json")
    ro._save("gta-vcam:own_box", bad)
    assert ro.load_own_box() is None


def test_default_boxes_hide_the_same_part_of_the_picture():
    import dataclasses

    from opbridge import profiles
    from opbridge.frames import VirtualCamera

    p = profiles.get("gta-vcam")
    src, k = p.chase(), 1.66
    far = dataclasses.replace(src, height_m=src.height_m * k, x_m=src.x_m * k)
    X, Y = np.meshgrid(np.linspace(1.0, 60.0, 200), np.linspace(-8.0, 8.0, 81))
    v = VirtualCamera(src, p.vcam, ego_boxes=p.ego_boxes)
    want = v._occluded(src, X, Y)
    assert 0.02 < want.mean() < 0.6
    assert (v._occluded(far, k * X, k * Y) == want).mean() > 0.999
    w = VirtualCamera(far, p.vcam, ego_boxes=p.ego_boxes, boxes_h=src.height_m)  # started with the higher camera
    assert (w._occluded(far, k * X, k * Y) == want).mean() > 0.999


def test_two_threads_do_not_lose_each_others_values(monkeypatch, tmp_path):
    import threading

    from opbridge import routeodo as ro

    monkeypatch.setattr(ro, "STATE", tmp_path / "s.json")
    T = [threading.Thread(target=lambda n=n: [ro._save(f"{n}{k}", k) for k in range(40)]) for n in "abcd"]
    [t.start() for t in T], [t.join() for t in T]
    assert len(ro._read_state()) == 160


def test_a_roof_below_the_top_of_the_yolo_box_is_kept(monkeypatch, tmp_path):
    from opbridge import routeodo as ro

    monkeypatch.setattr(ro, "STATE", tmp_path / "s.json")
    ro.save_own_box((0.41, 0.511, 0.592, 0.846, -0.004))  # roof lights: the measured roof lies lower (RoofEdge)
    assert ro.load_own_box() == (0.41, 0.511, 0.592, 0.846, -0.004)


def test_back_in_the_old_car_the_picture_is_the_same_as_after_a_fresh_start():
    """2026-12-28 (D380): from the pickup back to the small car while driving; nothing of the pickup may stay in openpilot's picture."""
    import dataclasses

    from opbridge import profiles
    from opbridge.frames import VirtualCamera

    p = profiles.get("gta-vcam")
    src, k, box = p.chase(), 1.665, (0.39, 0.52, 0.61, 0.84)
    fresh = VirtualCamera(src, p.vcam, ego_boxes=p.ego_boxes)
    was = VirtualCamera(dataclasses.replace(src, height_m=src.height_m * k, x_m=src.x_m * k), p.vcam, ego_boxes=p.ego_boxes,
                        ego_rect=(0.40, 0.51, 0.60, 0.90), boxes_h=src.height_m)
    rng = np.random.default_rng(1)
    im = np.repeat(np.repeat(rng.integers(0, 255, (135, 160), np.uint8), 12, 0), 12, 1)
    for n in range(4):
        was.pack(np.roll(im, 12 * n, 0), (0.8, 0.0), 0.0)
    assert was.set_src_geometry(src.height_m, src.x_m, background=False)
    for c in (was, fresh):
        c.set_ego_rect(box, background=False)
    for n in range(120):  # the history used for filling the hidden road runs out
        a, b = (bytes(c.pack(np.roll(im, 12 * n, 0), (0.8, 0.0) if n else None, 0.0)) for c in (was, fresh))
    assert a == b
