"""ScreenRectifier 的合成測試：隨機姿態下的角點精度、相似度、反投影、鎖定與鏡頭移動偵測、
存讀檔、手動 4 點校正、標記轉向、亮度正規化、鏡頭畸變。"""

from __future__ import annotations

import json
from functools import lru_cache

import cv2
import numpy as np
import pytest

from opgta6.protocol import FMT_BGR24
from opgta6.types import Frame
from opgta6.vision.rectify import (
    ACQUIRING,
    LOCKED,
    SEARCHING,
    LensIntrinsics,
    RectifiedSource,
    RectifierConfig,
    ScreenRectifier,
    apply_homography,
    homography_from_4,
    quad_is_valid,
)
from test_rectify_synth import (
    CAM_SIZE,
    TVScene,
    camera_matrix,
    degrade,
    ground_truth_corners,
    make_game_image,
    make_view,
    ncc,
    plane_to_camera,
    render_camera_view,
)

GAME = make_game_image(seed=11)
SCENE = TVScene()
K_CAM = camera_matrix()


def cam_frame(img: np.ndarray, seq: int = 1, t: int = 123_456_789) -> Frame:
    return Frame(seq=seq, t_capture_ns=t, width=img.shape[1], height=img.shape[0], fmt=FMT_BGR24,
                 data=img, source="camera", frame_index=seq)


@lru_cache(maxsize=16)
def _clean(yaw: float, pitch: float = 2.0, roll: float = 1.5, fill: float = 0.66) -> tuple[np.ndarray, np.ndarray]:
    G = plane_to_camera(SCENE, K_CAM, yaw, pitch, roll, fill)
    return render_camera_view(SCENE, GAME, G), G


def noisy(yaw: float, rng: np.random.Generator, **kw) -> tuple[np.ndarray, np.ndarray]:
    clean, G = _clean(yaw)
    return degrade(clean, rng, **kw), G


def blurred(img: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    return cv2.GaussianBlur(img, (0, 0), sigma)


# ---------------------------------------------------------------------------
# 精度與相似度
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layout", ["corner", "side"])
@pytest.mark.parametrize("seed", range(5))
def test_recovers_picture_corners_random_poses(layout: str, seed: int) -> None:
    scene, game, _G, cam, gt = make_view(seed, layout)
    rect = ScreenRectifier(RectifierConfig(layout=layout, marker_size_mm=scene.marker_mm))
    res = rect.process(cam_frame(cam, seq=7, t=42))
    assert res.state == ACQUIRING and res.corners_cam is not None
    err = np.linalg.norm(res.corners_cam - gt, axis=1)
    assert err.max() < 2.0, err
    f = res.frame
    assert f is not None
    assert (f.width, f.height, f.fmt, f.source) == (1280, 720, FMT_BGR24, "camera-rectified")
    assert f.data.shape == (720, 1280, 3) and f.data.dtype == np.uint8
    assert f.t_capture_ns == 42 and f.seq == 7  # 保留原始擷取時間
    assert ncc(f.data, game) > 0.93
    assert ncc(f.data, blurred(game)) > 0.98


def test_lock_after_stable_frames_median_and_similarity() -> None:
    rng = np.random.default_rng(0)
    cfg = RectifierConfig(lock_frames=10, revalidate_every=5)
    rect = ScreenRectifier(cfg)
    states, detected = [], []
    for i in range(25):
        img, G = noisy(4.0, rng)
        res = rect.process(cam_frame(img, seq=i + 1))
        states.append(res.state)
        detected.append(res.detected)
    assert states[:9] == [ACQUIRING] * 9 and states[9] == LOCKED and all(s == LOCKED for s in states[9:])
    assert rect.lock_count == 1
    assert detected[9] is True  # 湊滿的那一張本身有偵測
    assert detected[10:] == [False, False, False, False, True] * 3  # 鎖定後每 5 張驗證一次
    gt = ground_truth_corners(SCENE, G)
    err = np.linalg.norm(rect.corners_cam - gt, axis=1)
    assert err.max() < 1.5, err
    H_locked = rect.homography
    res = rect.process(cam_frame(noisy(4.0, rng)[0]))
    assert np.array_equal(res.homography, H_locked)  # 鎖定後不再抖動
    assert res.reproj_err_px is not None and res.reproj_err_px < 0.5
    assert ncc(res.frame.data, GAME) > 0.95
    assert ncc(res.frame.data, blurred(GAME)) > 0.985


def test_screen_points_map_to_true_camera_points() -> None:
    """螢幕像素（= 遊戲像素）→ 鏡頭像素，跟合成真值比對；這就是疊圖要用的幾何。"""
    rng = np.random.default_rng(1)
    rect = ScreenRectifier(RectifierConfig(lock_frames=5))
    for _ in range(5):
        img, G = noisy(-6.0, rng)
        rect.process(img)
    assert rect.locked
    pts = rng.uniform([0, 0], [1279, 719], (200, 2))
    sx, sy = SCENE.pic_w_mm / 1280, SCENE.pic_h_mm / 720
    A = np.array([[sx, 0, 0.5 * sx], [0, sy, 0.5 * sy], [0, 0, 1.0]])
    truth = apply_homography(G @ A, pts)
    err = np.linalg.norm(rect.screen_to_camera(pts) - truth, axis=1)
    assert err.max() < 1.5, err.max()


# ---------------------------------------------------------------------------
# 反投影
# ---------------------------------------------------------------------------


def _locked_rectifier(intrinsics: LensIntrinsics | None = None) -> ScreenRectifier:
    rect = ScreenRectifier(RectifierConfig(lock_frames=3), intrinsics)
    rng = np.random.default_rng(5)
    for _ in range(3):
        rect.process(noisy(3.0, rng)[0])
    assert rect.locked
    return rect


@pytest.mark.parametrize("with_distortion", [False, True])
def test_inverse_mapping_round_trip(with_distortion: bool) -> None:
    intr = None
    if with_distortion:
        intr = LensIntrinsics(K_CAM, [-0.12, 0.05, 0.0005, -0.0003, -0.01], CAM_SIZE)
    rect = _locked_rectifier(intr)
    rng = np.random.default_rng(2)
    s = rng.uniform([-50, -50], [1330, 770], (500, 2))
    back = rect.camera_to_screen(rect.screen_to_camera(s))
    assert np.abs(back - s).max() < 1e-4
    c = rng.uniform([150, 100], [1100, 600], (500, 2))
    assert np.abs(rect.screen_to_camera(rect.camera_to_screen(c)) - c).max() < 1e-4
    # 正規化座標與形狀
    n = rng.uniform(0, 1, (10, 1, 2))
    out = rect.screen_to_camera(n, normalized=True)
    assert out.shape == (10, 1, 2)
    assert np.abs(rect.camera_to_screen(out, normalized=True) - n).max() < 1e-7
    assert rect.screen_to_camera([640.0, 360.0]).shape == (2,)
    # 畫面四角（邊緣）↔ corners_cam
    edges = np.array([[-0.5, -0.5], [1279.5, -0.5], [1279.5, 719.5], [-0.5, 719.5]])
    assert np.abs(rect.screen_to_camera(edges) - rect.corners_cam).max() < 1e-6
    assert np.abs(rect.screen_to_camera([[0, 0], [1, 1]], normalized=True) - rect.corners_cam[[0, 2]]).max() < 1e-6


def test_mapping_requires_homography() -> None:
    rect = ScreenRectifier()
    res = rect.process(np.full((720, 1280, 3), 30, np.uint8))
    assert res.frame is None and res.state == SEARCHING and res.markers == {}
    with pytest.raises(RuntimeError):
        rect.screen_to_camera([[0, 0]])
    with pytest.raises(RuntimeError):
        rect.camera_to_screen([[0, 0]])


# ---------------------------------------------------------------------------
# 鎖定、鏡頭移動、遮擋
# ---------------------------------------------------------------------------


def test_motion_detection_and_auto_relock() -> None:
    rng = np.random.default_rng(3)
    cfg = RectifierConfig(lock_frames=8, revalidate_every=4, motion_px=2.0, motion_confirm=2)
    rect = ScreenRectifier(cfg)
    for _ in range(12):
        res = rect.process(noisy(2.0, rng)[0])
    assert res.locked and not res.moved
    # 鏡頭被撞了一下：偏航 +1°（畫面平移約 19 px）
    moved_at = None
    for i in range(cfg.revalidate_every + cfg.motion_confirm + 1):
        img, G_b = noisy(3.0, rng)
        res = rect.process(img)
        if res.moved:
            moved_at = i
            break
    assert moved_at is not None, "沒有偵測到鏡頭移動"
    assert rect.motion_events == 1
    assert res.state == ACQUIRING  # 自動重新累積，同時已用本張的即時估計
    gt_b = ground_truth_corners(SCENE, G_b)
    assert np.linalg.norm(res.corners_cam - gt_b, axis=1).max() < 2.0
    for _ in range(cfg.lock_frames):
        res = rect.process(noisy(3.0, rng)[0])
    assert res.locked and not res.moved and rect.lock_count == 2
    assert np.linalg.norm(rect.corners_cam - gt_b, axis=1).max() < 1.5


def test_jitter_and_occlusion_keep_lock() -> None:
    rng = np.random.default_rng(4)
    cfg = RectifierConfig(lock_frames=6, revalidate_every=1)
    rect = ScreenRectifier(cfg)
    for _ in range(6):
        rect.process(noisy(-2.0, rng)[0])
    assert rect.locked
    H = rect.homography
    # 次像素抖動（0.02° ≈ 0.4 px）：不算移動
    for _ in range(6):
        res = rect.process(noisy(-2.02, rng)[0])
        assert res.locked and not res.moved
    # 手擋住一個標記：仍然鎖定
    clean, G = _clean(-2.0)
    tl_card = apply_homography(G, SCENE.card(0))
    for _ in range(4):
        img = degrade(clean, rng)
        cv2.fillConvexPoly(img, np.round(tl_card).astype(np.int32), (60, 50, 40))
        res = rect.process(img)
        assert res.locked and not res.moved and 0 not in res.markers and len(res.markers) == 3
    # 全部擋住（例如關燈）：維持鎖定、照常輸出
    dark = np.full((720, 1280, 3), 5, np.uint8)
    for _ in range(4):
        res = rect.process(dark)
        assert res.locked and res.frame is not None and res.markers == {}
    assert np.array_equal(rect.homography, H)
    assert rect.motion_events == 0


def test_without_auto_relock_motion_flag_persists_until_unlock() -> None:
    rng = np.random.default_rng(6)
    rect = ScreenRectifier(RectifierConfig(lock_frames=4, revalidate_every=1, auto_relock=False))
    for _ in range(4):
        rect.process(noisy(0.0, rng)[0])
    H = rect.homography
    for _ in range(4):
        res = rect.process(noisy(1.5, rng)[0])
    assert res.moved and res.locked and np.array_equal(res.homography, H)
    rect.unlock()
    assert rect.state == SEARCHING and not rect.moved
    for _ in range(4):
        res = rect.process(noisy(1.5, rng)[0])
    assert res.locked and not res.moved


def test_manual_lock_and_unlock_keep_output() -> None:
    rng = np.random.default_rng(7)
    rect = ScreenRectifier(RectifierConfig(lock_frames=50))
    for _ in range(3):
        rect.process(noisy(1.0, rng)[0])
    assert rect.state == ACQUIRING and 0 < rect.lock_progress < 1
    assert rect.lock() and rect.locked
    rect.unlock()
    assert rect.state == SEARCHING and rect.homography is not None  # 輸出不中斷
    rect.reset()
    assert rect.homography is None


# ---------------------------------------------------------------------------
# 存讀檔、手動校正、標記轉向
# ---------------------------------------------------------------------------


def test_save_load_roundtrip(tmp_path) -> None:
    rng = np.random.default_rng(8)
    rect = ScreenRectifier(RectifierConfig(lock_frames=5, blur_sigma=0.0))
    for _ in range(5):
        rect.process(noisy(5.0, rng)[0])
    assert rect.locked
    path = tmp_path / "calib" / "screen.json"
    rect.save(path)
    d = json.loads(path.read_text(encoding="utf-8"))
    assert d["kind"] == "opgta6.screen_calibration" and d["locked"] and d["camera_size"] == [1280, 720]
    assert set(d["reference_markers"]) == {"TL", "TR", "BR", "BL"}

    loaded = ScreenRectifier.load(path)
    assert loaded.locked and loaded.config.blur_sigma == 0.0
    assert np.allclose(loaded.homography, rect.homography)
    img = noisy(5.0, rng)[0]
    a, b = rect.process(img), loaded.process(img)
    assert np.array_equal(a.frame.data, b.frame.data)
    assert b.detected  # 讀檔後第一張就驗證
    assert ScreenRectifier.load(path, blur_sigma=0.8).config.blur_sigma == 0.8


def test_manual_corners_calibrate_marker_offsets(tmp_path) -> None:
    """標記實際離畫面角落 (25, 18) mm，設定卻用預設值：手動點四角後反推出正確偏移。"""
    scene = TVScene(offset_mm=(25.0, 18.0))
    rng = np.random.default_rng(9)
    K = camera_matrix()
    G = plane_to_camera(scene, K, 3.0, -2.0, 1.0, 0.6)
    cam = degrade(render_camera_view(scene, GAME, G), rng)
    gt = ground_truth_corners(scene, G)

    naive = ScreenRectifier()
    est = naive.estimate_corners(naive.detect_markers(cam))
    assert np.linalg.norm(est - gt, axis=1).max() > 5.0  # 偏移不對 → 角點差很多

    rect = ScreenRectifier()
    clicks = gt + rng.normal(0, 0.3, gt.shape)
    offsets = rect.set_manual_corners(clicks, image=cam)
    assert set(offsets) == {"TL", "TR", "BR", "BL"}
    for o in offsets.values():  # 點選雜訊 0.3 px ≈ 0.5 mm，加上 SUBPIX 角點偏差
        assert abs(o[0] - 25.0) < 2.0 and abs(o[1] - 18.0) < 2.0, offsets
    assert rect.locked and rect.mode == "markers"
    path = tmp_path / "screen.json"
    rect.save(path)

    # 換個姿態，只靠標記（用校正過的偏移）也能找回畫面四角
    G2 = plane_to_camera(scene, K, -5.0, 3.0, -2.0, 0.58)
    cam2 = degrade(render_camera_view(scene, GAME, G2), rng)
    fresh = ScreenRectifier.load(path)
    fresh.reset()
    res = fresh.process(cam2)
    assert np.linalg.norm(res.corners_cam - ground_truth_corners(scene, G2), axis=1).max() < 2.0


def test_manual_corners_without_markers() -> None:
    rect = ScreenRectifier()
    img = np.full((720, 1280, 3), 50, np.uint8)
    q = np.array([[200.0, 120.0], [1080.0, 110.0], [1060.0, 600.0], [210.0, 590.0]])
    assert rect.set_manual_corners(q, image=img) == {}
    assert rect.locked and rect.mode == "manual"
    res = rect.process(img)
    assert res.frame is not None and not res.detected  # 沒有參考標記就不偵測
    assert np.abs(rect.corners_cam - q).max() < 1e-9
    with pytest.raises(ValueError):
        rect.set_manual_corners(q[[1, 0, 2, 3]], image=img)  # 順序錯


def test_auto_orient_rotated_markers() -> None:
    scene = TVScene(rotations=(1, 0, 2, 3))  # TL 轉 90°、BR 轉 180°、BL 轉 270°
    rng = np.random.default_rng(10)
    G = plane_to_camera(scene, camera_matrix(), 4.0, 2.0, -2.0, 0.64)
    cam = degrade(render_camera_view(scene, GAME, G), rng)
    gt = ground_truth_corners(scene, G)
    res = ScreenRectifier().process(cam)
    assert np.linalg.norm(res.corners_cam - gt, axis=1).max() < 2.0
    wrong = ScreenRectifier(RectifierConfig(auto_orient=False)).process(cam)
    assert wrong.corners_cam is None or np.linalg.norm(wrong.corners_cam - gt, axis=1).max() > 10.0


# ---------------------------------------------------------------------------
# 前處理：亮度正規化、鏡頭畸變
# ---------------------------------------------------------------------------


def test_photometric_normalization_against_exposure_change() -> None:
    rng = np.random.default_rng(12)
    clean, _ = _clean(1.0)
    # 自動曝光把畫面壓暗、黑位抬高，白平衡偏藍
    dim = degrade(clean, rng, gain=0.55, offset=28.0, channel_gain=(1.12, 1.0, 0.9))
    plain = ScreenRectifier(RectifierConfig(lock_frames=1))
    norm = ScreenRectifier(RectifierConfig(lock_frames=1, photometric="percentile", photo_alpha=1.0))
    norm.set_photometric_reference(GAME)
    a, b = plain.process(dim), norm.process(dim)
    ref = blurred(GAME).astype(np.float64)
    err_plain = np.abs(a.frame.data.astype(np.float64) - ref)[8:-8, 8:-8].mean()
    err_norm = np.abs(b.frame.data.astype(np.float64) - ref)[8:-8, 8:-8].mean()
    assert err_norm < 0.5 * err_plain, (err_norm, err_plain)
    assert err_norm < 15.0
    assert b.photo_gain is not None and np.all(b.photo_gain > 1.3)


@lru_cache(maxsize=2)
def _distort_maps(k1: float, k2: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """原始（有畸變）像素 → 理想像素的 remap 表，用來把理想影像「加上」畸變。"""
    dist = np.array([k1, k2, 0.0, 0.0, 0.0])
    w, h = CAM_SIZE
    grid = np.stack(np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64)), -1)
    und = cv2.undistortPoints(grid.reshape(-1, 1, 2), K_CAM, dist, P=K_CAM,
                              criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-9))
    und = und.reshape(h, w, 2).astype(np.float32)
    return und[..., 0], und[..., 1], dist


def test_lens_undistortion_from_intrinsics(tmp_path) -> None:
    mx, my, dist = _distort_maps(-0.22, 0.06)
    rng = np.random.default_rng(13)
    clean, G = _clean(-4.0)
    cam = degrade(cv2.remap(clean, mx, my, cv2.INTER_LINEAR), rng)
    gt_ideal = ground_truth_corners(SCENE, G)
    n = np.column_stack([(gt_ideal - K_CAM[:2, 2]) / K_CAM[0, 0], np.ones(4)])
    gt_raw = cv2.projectPoints(n, np.zeros(3), np.zeros(3), K_CAM, dist)[0].reshape(4, 2)

    intr = LensIntrinsics(K_CAM, dist, CAM_SIZE, rms_px=0.2)
    intr.save(tmp_path / "lens.json")
    intr = LensIntrinsics.load(tmp_path / "lens.json")
    with_lens = ScreenRectifier(intrinsics=intr).process(cam)
    without = ScreenRectifier().process(cam)
    assert np.linalg.norm(with_lens.corners_cam - gt_raw, axis=1).max() < 2.0
    s_with, s_without = ncc(with_lens.frame.data, GAME), ncc(without.frame.data, GAME)
    assert s_with > 0.94 and s_with > s_without + 0.01, (s_with, s_without)


def test_intrinsics_for_size_and_fov() -> None:
    K = np.array([[1500.0, 0, 959.5], [0, 1500.0, 539.5], [0, 0, 1]])
    intr = LensIntrinsics(K, np.zeros(5), (1920, 1080))
    small = intr.for_size((1280, 720))
    assert np.allclose(small.K, [[1000, 0, 639.5], [0, 1000, 359.5], [0, 0, 1]])
    hf, vf = small.fov_deg
    assert abs(hf - 2 * np.degrees(np.arctan(640 / 1000))) < 1e-6 and 39 < vf < 40
    with pytest.raises(ValueError):
        intr.for_size((1280, 1024))


# ---------------------------------------------------------------------------
# 其他
# ---------------------------------------------------------------------------


class _ListSource:
    name = "camera"

    def __init__(self, frames: list[Frame]) -> None:
        self.frames = list(frames)
        self.started = self.stopped = False

    def start(self) -> None:
        self.started = True

    def read(self, timeout_s: float = 0.1) -> Frame | None:
        return self.frames.pop(0) if self.frames else None

    def stop(self) -> None:
        self.stopped = True


def test_rectified_source_wraps_frame_source() -> None:
    rng = np.random.default_rng(14)
    blank = cam_frame(np.full((720, 1280, 3), 30, np.uint8), seq=1)
    frames = [blank] + [cam_frame(noisy(2.0, rng)[0], seq=i + 2, t=1000 + i) for i in range(3)]
    src = RectifiedSource(_ListSource(frames))
    assert src.name == "camera-rectified"
    src.start()
    f = src.read(0.2)  # 第一張沒有標記會被略過
    assert f is not None and f.seq == 2 and f.t_capture_ns == 1000 and f.source == "camera-rectified"
    assert src.last_raw.seq == 2 and src.last_result.state == ACQUIRING
    assert src.read(0.0).seq == 3
    src.stop()
    assert src.source.stopped


def test_camera_size_change_resets_calibration() -> None:
    rect = _locked_rectifier()
    res = rect.process(np.zeros((360, 640, 3), np.uint8))
    assert res.state == SEARCHING and res.frame is None and res.note == "camera size changed"


def test_homography_helpers() -> None:
    src = np.array([[10.0, 20.0], [900.0, 15.0], [880.0, 700.0], [30.0, 650.0]])
    dst = np.array([[-0.5, -0.5], [1279.5, -0.5], [1279.5, 719.5], [-0.5, 719.5]])
    H = homography_from_4(src, dst)
    ref = cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32))
    assert np.allclose(H, ref / ref[2, 2], rtol=1e-4, atol=1e-6)
    assert np.abs(apply_homography(H, src) - dst).max() < 1e-8
    assert quad_is_valid(src) and not quad_is_valid(src[[0, 2, 1, 3]]) and not quad_is_valid(src[::-1])
    with pytest.raises(ValueError):
        RectifierConfig(layout="diagonal")
    with pytest.raises(ValueError):
        RectifierConfig(marker_ids=(0, 1, 1, 3))
