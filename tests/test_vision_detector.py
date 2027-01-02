"""Lead-car tracking / TTC / emergency braking (synthetic boxes) and the YOLO Core ML detector (skipped without a model file)."""

import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from opgta6.vision.camera_model import CameraModel, EgoCarBox, ego_car_polygons
from opgta6.vision.detector import (
    Detection,
    DetectorResult,
    LeadTracker,
    LeadTrackerConfig,
    ObjectDetector,
    find_model,
    night_gamma_for,
    small_model,
)

CAM = CameraModel.sim_chase(1280, 720)
EGO_FRONT = LeadTrackerConfig().ego_front_m
_EGO = np.concatenate(ego_car_polygons(CAM, EgoCarBox(margin_m=0.0)))
EGO_TOP, EGO_U0, EGO_U1 = float(_EGO[:, 1].min()), float(_EGO[:, 0].min()), float(_EGO[:, 0].max())


def obj_box(gap: float, y: float = 0.0, length: float = 4.5, width: float = 1.85, height: float = 1.5) -> np.ndarray:
    """A box-shaped object gap meters ahead of the ego front bumper at lateral y -> detection box (the bottom edge hidden by the ego car is cut off)."""
    x0 = EGO_FRONT + gap
    pts = np.array([[x, yy, z] for x in (x0, x0 + length) for yy in (y - width / 2, y + width / 2) for z in (0.0, height)])
    uv, ok = CAM.project(pts)
    assert ok.all()
    b = np.array([uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()], np.float32)
    if b[3] > EGO_TOP and b[2] > EGO_U0 and b[0] < EGO_U1:
        b[3] = max(b[1] + 2, EGO_TOP)
    return np.clip(b, 0, [1280, 720, 1280, 720]).astype(np.float32)


def det(box, name="car", conf=0.8, cls_id=2):
    return Detection(cls_id, name, conf, np.asarray(box, np.float32))


def test_ttc_from_box_growth_and_distance():
    """Lead car closing at 5 m/s: TTC = gap / 5; gap is estimated from ground projection (far) or car width (near, box bottom hidden by the ego car)."""
    trk = LeadTracker(cam=CAM)
    v_close, fps = 5.0, 30.0
    got = []
    for i in range(int(3.6 * fps)):
        t = i / fps
        gap = 30.0 - v_close * t
        r = trk.update([det(obj_box(gap))], t, (1280, 720))
        if t > 0.8 and r.lead is not None and r.lead.ttc_s is not None:
            got.append((gap, r.lead.gap_m, r.lead.ttc_s))
    assert len(got) > 50
    for gap, gap_est, ttc in got[::10]:
        assert gap_est == pytest.approx(gap, rel=0.15), (gap, gap_est)
        assert ttc == pytest.approx(gap / v_close, rel=0.10), (gap, ttc)
    # must also be right at close range (box bottom hidden by the ego car, box width used instead)
    near = [g for g in got if g[0] < 12.5]
    assert near and all(abs(ttc - gap / v_close) / (gap / v_close) < 0.10 for gap, _, ttc in near)


def test_emergency_brake_on_low_ttc():
    trk = LeadTracker(cam=CAM)
    fired_at = None
    for i in range(150):
        t = i / 30.0
        gap = 25.0 - 10.0 * t  # closing on a stopped car at 36 km/h
        if gap < 2.0:
            break
        r = trk.update([det(obj_box(gap))], t, (1280, 720))
        if r.emergency_brake and fired_at is None:
            fired_at = gap
            assert "TTC" in r.reason or "very close" in r.reason
    assert fired_at is not None and 12.5 < fired_at < 16.0  # TTC 1.4 s × 10 m/s ≈ 14 m


def test_ego_car_is_never_the_lead():
    trk = LeadTracker(cam=CAM)
    ego = det([EGO_U0, EGO_TOP, EGO_U1, 720.0])
    for i in range(10):
        r = trk.update([ego], i / 30.0, (1280, 720))
    assert r.lead is None and not r.emergency_brake
    assert r.tracks and r.tracks[0].is_ego


def test_adjacent_lane_is_not_in_path():
    trk = LeadTracker(cam=CAM)
    for i in range(10):
        r = trk.update([det(obj_box(15.0, y=-3.6)), det(obj_box(22.0, y=3.6))], i / 30.0, (1280, 720))
    assert r.lead is None
    assert all(not tr.in_path for tr in r.tracks)


def test_closest_in_path_vehicle_is_lead():
    trk = LeadTracker(cam=CAM)
    for i in range(6):
        r = trk.update([det(obj_box(35.0)), det(obj_box(18.0)), det(obj_box(10.0, y=-3.6))], i / 30.0, (1280, 720))
    assert r.lead is not None and r.lead.gap_m == pytest.approx(18.0, rel=0.15)
    assert r.dist_m == r.lead.gap_m and r.plan_fields()["lead_dist_m"] == r.lead.gap_m


def test_person_in_path_triggers_brake_and_hold():
    cfg = LeadTrackerConfig(aeb_hold_s=0.5)
    trk = LeadTracker(cfg, cam=CAM)
    person = det(obj_box(8.0, length=0.4, width=0.55, height=1.75), name="person", cls_id=0)
    for i in range(3):
        r = trk.update([person], i / 30.0, (1280, 720))
    assert r.emergency_brake and "person" in r.reason
    t_clear = 3 / 30.0
    r = trk.update([], t_clear + 0.2, (1280, 720))
    assert r.emergency_brake  # held
    r = trk.update([], t_clear + 0.8, (1280, 720))
    assert not r.emergency_brake


def test_person_on_sidewalk_does_not_brake():
    trk = LeadTracker(cam=CAM)
    person = det(obj_box(8.0, y=5.0, length=0.4, width=0.55, height=1.75), name="person", cls_id=0)
    for i in range(5):
        r = trk.update([person], i / 30.0, (1280, 720))
    assert not r.emergency_brake


def test_receding_lead_has_no_ttc():
    trk = LeadTracker(cam=CAM)
    for i in range(40):
        t = i / 30.0
        r = trk.update([det(obj_box(15.0 + 4.0 * t))], t, (1280, 720))
    assert r.lead is not None and r.lead.ttc_s is None and r.lead.closing_mps < 0


def test_iou_tracking_keeps_ids_and_tolerates_misses():
    trk = LeadTracker(cam=CAM)
    ids = set()
    for i in range(20):
        dets = [det(obj_box(20.0 - 0.1 * i))] if i % 5 != 3 else []  # occasional missed detection
        r = trk.update(dets, i / 30.0, (1280, 720))
        ids |= {tr.id for tr in r.tracks}
    assert ids == {1}
    # car <-> truck class flicker still counts as the same vehicle
    r = trk.update([det(obj_box(18.0), name="truck", cls_id=7, conf=0.4)], 21 / 30.0, (1280, 720))
    assert [tr.id for tr in r.tracks] == [1]


def test_accepts_detector_result_without_frame_size():
    trk = LeadTracker(cam=CAM)
    res = DetectorResult([det(obj_box(20.0))], t_capture_ns=123_000_000_000, frame_wh=(1920, 1080))
    r = trk.update(res)
    assert trk._geom_wh == (1920, 1080) and len(r.tracks) == 1


# ---------------------------------------------------------------- Core ML detector
MODEL = find_model()
needs_model = pytest.mark.skipif(MODEL is None, reason="no Core ML model in models/yolo (run tools/export_yolo_coreml.py first)")


@needs_model
def test_detector_contract_and_speed():
    d = ObjectDetector(str(MODEL))
    assert d.end2end or d.output_name == "raw"
    for wh in ((1280, 720), (1920, 1080)):
        rng = np.random.default_rng(0)
        img = rng.integers(0, 255, (wh[1], wh[0], 3), dtype=np.uint8)
        r = d.process(img, t_capture_ns=1)
        assert isinstance(r, DetectorResult) and r.frame_wh == wh
        for x in r.detections:
            assert x.name in d.cfg.classes
            assert 0 <= x.xyxy[0] <= x.xyxy[2] <= wh[0] and 0 <= x.xyxy[1] <= x.xyxy[3] <= wh[1]
    d.warmup(3)
    ts = []
    for _ in range(20):
        t0 = time.perf_counter()
        d.process(img)
        ts.append(time.perf_counter() - t0)
    assert np.median(ts) < 0.030  # measured about 1.6-2.0 ms on M4 Pro


@needs_model
def test_detector_class_filter_and_draw():
    d = ObjectDetector(str(MODEL), classes=("person",), conf=0.01)
    assert list(d.class_ids) == [0]
    img = np.zeros((720, 1280, 3), np.uint8)
    r = d.process(img)
    assert all(x.name == "person" for x in r.detections)
    out = ObjectDetector.draw(img.copy(), r)
    assert out.shape == img.shape


def test_detector_missing_model_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        ObjectDetector(str(tmp_path / "nope.mlpackage"))


def test_corridor_follows_curved_path():
    """Lead car on a right-hand bend: not visible in a straight corridor; once a path (or curvature) is given it must count as in-path."""
    k = -1.0 / 60.0  # right bend, radius 60 m
    gap = 22.0
    x_rear = EGO_FRONT + gap
    y_lead = 0.5 * k * (x_rear + 2.0) ** 2  # lead car center follows the bend
    box = obj_box(gap, y=y_lead)
    trk = LeadTracker(cam=CAM)
    for i in range(4):
        r = trk.update([det(box)], i / 30.0, (1280, 720))
    assert r.lead is None  # straight corridor: not in the path
    xs = np.linspace(0.0, 90.0, 40)
    path = np.stack([xs, 0.5 * k * xs * xs], axis=1)
    trk2 = LeadTracker(cam=CAM)
    for i in range(4):
        r2 = trk2.update([det(box)], i / 30.0, (1280, 720), path_xy=path)
    assert r2.lead is not None and r2.lead.gap_m == pytest.approx(gap, rel=0.15)
    trk3 = LeadTracker(cam=CAM)
    for i in range(4):
        r3 = trk3.update([det(box)], i / 30.0, (1280, 720), curvature=k)
    assert r3.lead is not None


def test_side_by_side_negative_gap_is_not_lead_and_no_aeb():
    """Car's rear is behind our front (gap < 0) = driving alongside: must not become the lead car or trigger emergency braking."""
    import numpy as np

    from opgta6.vision.camera_model import EgoCarBox
    from opgta6.vision.detector import Detection, LeadTracker, LeadTrackerConfig

    W, H = 1280, 720
    # a large car box with its bottom near the lower frame edge (projects near the ego car -> negative gap), no ego-box exclusion
    box = np.array([0.30 * W, 0.40 * H, 0.70 * W, 0.97 * H], np.float32)
    for side_gap in (-0.3, -1e9):  # second pass disables the new rule to confirm this box really produces gap < 0
        trk = LeadTracker(LeadTrackerConfig(min_hits=1, side_gap_m=side_gap), car=EgoCarBox(enabled=False))
        res = None
        for i in range(5):
            res = trk.update([Detection(2, "car", 0.9, box.copy())], t_s=i * 0.05, frame_wh=(W, H))
        gaps = [t.gap_m for t in res.tracks if t.gap_m is not None]
        if side_gap == -1e9:
            assert gaps and min(gaps) < -0.3, f"test box should project to a negative gap, got {gaps}"
            assert res.emergency_brake  # old rule: false trigger
        else:
            assert res.lead is None
            assert not res.emergency_brake


def test_the_larger_detector_comes_first(tmp_path):
    for stem in ("yolo26n_384x640", "other"):
        (tmp_path / f"{stem}.mlpackage").mkdir()
    assert find_model(tmp_path).stem == "yolo26n_384x640", "a folder from before v0.11.0 still works"
    (tmp_path / "yolo26m_544x960.mlpackage").mkdir()
    assert find_model(tmp_path).stem == "yolo26m_544x960"
    assert small_model(tmp_path).stem == "yolo26n_384x640"


def test_red_lamps_are_asked_of_the_small_model():
    """Up to 24 enlarged pieces per look: with the large model the emergency brake would see nothing for 0.4 s, and MIN_CONF is the small one's."""
    d = ObjectDetector.__new__(ObjectDetector)
    d.small = SimpleNamespace(detect_lights=lambda img, conf: [("small", conf)])
    assert d.detect_lights(None) == [("small", 0.05)]


@pytest.mark.parametrize("stem, gamma", [("yolo26m_544x960", 1.0), ("yolo26n_384x640", 0.6)])
def test_dark_pictures_are_brightened_for_the_small_model_only(stem, gamma):
    """2027-01-02, 1915 night pictures: brightened, the large model finds our own car in 80 % instead of 95 %."""
    assert night_gamma_for(Path(f"models/yolo/{stem}.mlpackage"), None) == gamma
    assert night_gamma_for(Path(f"models/yolo/{stem}.mlpackage"), 0.8) == 0.8
