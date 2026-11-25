"""openpilot 模型前處理：warp / YUV420 6 通道排列，對照 openpilot / tinygrad 的參考程式路徑。

參考實作是 opgta6/models/op_vendor/warp.py（tinygrad examples/openpilot/compile_warp.py 逐行移植）
與 op_vendor/transformations/model.py（openpilot get_warp_matrix）。
"""

from __future__ import annotations

import numpy as np
import pytest

from opgta6.models.op_geometry import (
    LAYOUT_I420,
    LAYOUT_NV12,
    MODEL_H,
    MODEL_W,
    CameraModel,
    FramePacker,
    model_warp_matrices,
)
from opgta6.models.op_vendor.nv12_info import get_nv12_info
from opgta6.models.op_vendor.transformations.model import (
    MEDMODEL_CY,
    get_warp_matrix,
    medmodel_intrinsics,
    sbigmodel_intrinsics,
)
from opgta6.models.op_vendor.warp import NV12Frame, frames_to_tensor, make_frame_prepare, run_frames
from opgta6.protocol import FMT_BGR24, FMT_NV12
from opgta6.types import Frame, bgr_to_nv12

CAMS = [
    CameraModel.comma_ar0231(pitch_deg=1.2, yaw_deg=-0.8),  # modeld 編譯 warp 的兩種相機尺寸之一
    CameraModel.comma_os04c10(pitch_deg=-1.69, yaw_deg=-0.37),  # 另一種（CI 測試路段）
    CameraModel.from_hfov(1920, 1080, 70.0, pitch_deg=4.0, roll_deg=1.0),  # Remote Play 1080p
    CameraModel.from_hfov(1280, 720, 100.0, pitch_deg=-2.0, yaw_deg=3.0),  # 模擬器 720p、大 FOV
    CameraModel.from_hfov(1280, 720, 30.0, pitch_deg=8.0),  # 很窄：wide 視角大量超出畫面（邊緣夾住）
]


def _ref_new_img(cam: CameraModel, buf: np.ndarray, stride: int, y_height: int, uv_height: int) -> np.ndarray:
    nv12 = NV12Frame(cam.width, cam.height, stride, y_height, uv_height, buf.size)
    prep = make_frame_prepare(nv12, MODEL_W, MODEL_H)
    return run_frames(prep, np.stack([buf, buf]), model_warp_matrices(cam))


@pytest.mark.parametrize("cam", CAMS, ids=lambda c: f"{c.width}x{c.height}-{c.hfov_deg:.0f}deg")
def test_fast_pack_matches_tinygrad_reference_padded_nv12(cam: CameraModel) -> None:
    """openpilot VisionBuf 版面（stride 對齊 128、高度對齊 32/16）下，快速版與參考實作逐位元相同。"""
    stride, y_height, uv_height, size = get_nv12_info(cam.width, cam.height)
    buf = np.random.default_rng(cam.width).integers(0, 256, size, dtype=np.uint8)
    ref = _ref_new_img(cam, buf, stride, y_height, uv_height)
    fast = FramePacker(cam).pack_flat(buf, LAYOUT_NV12, cam.width, cam.height, stride=stride,
                                      uv_offset=stride * y_height)
    assert ref.shape == fast.shape == (2, 6, 128, 256)
    assert ref.dtype == fast.dtype == np.uint8
    np.testing.assert_array_equal(fast, ref)


@pytest.mark.parametrize("cam", CAMS[2:4], ids=lambda c: f"{c.width}x{c.height}")
def test_frame_nv12_path_matches_reference(cam: CameraModel) -> None:
    """opgta6 Frame（NV12，無 padding）走 pack()，與參考實作相同。"""
    w, h = cam.width, cam.height
    data = np.random.default_rng(1).integers(0, 256, (h * 3 // 2, w), dtype=np.uint8)
    fr = Frame(1, 0, w, h, FMT_NV12, data)
    ref = _ref_new_img(cam, data.reshape(-1), w, h, h // 2)
    out = FramePacker(cam).pack(fr)
    np.testing.assert_array_equal(out, ref)
    assert out.flags.c_contiguous


def test_bgr_i420_path_equals_nv12_path() -> None:
    """BGR 來源走 I420（不交錯 UV），結果必須與先轉 NV12 再 pack 完全相同。"""
    cam = CAMS[2]
    bgr = np.random.default_rng(2).integers(0, 256, (cam.height, cam.width, 3), dtype=np.uint8)
    pk = FramePacker(cam)
    a = pk.pack_bgr(bgr)
    b = pk.pack(Frame(0, 0, cam.width, cam.height, FMT_NV12, bgr_to_nv12(bgr)))
    c = pk.pack(Frame(0, 0, cam.width, cam.height, FMT_BGR24, bgr))
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(a, c)
    assert set(k[0] for k in pk._cache) == {LAYOUT_I420, LAYOUT_NV12}


def test_frames_to_tensor_channel_order() -> None:
    """compile_warp.frames_to_tensor：[Y 偶列偶行, Y 奇列偶行, Y 偶列奇行, Y 奇列奇行, U, V]。"""
    y = np.arange(256 * 512, dtype=np.int64).reshape(256, 512)
    u = 10**7 + np.arange(128 * 256).reshape(128, 256)
    v = 2 * 10**7 + np.arange(128 * 256).reshape(128, 256)
    yuv = np.concatenate([y.reshape(-1), u.reshape(-1), v.reshape(-1)]).reshape(384, 512)
    t = frames_to_tensor(yuv)
    assert t.shape == (6, 128, 256)
    np.testing.assert_array_equal(t[0], y[0::2, 0::2])
    np.testing.assert_array_equal(t[1], y[1::2, 0::2])
    np.testing.assert_array_equal(t[2], y[0::2, 1::2])
    np.testing.assert_array_equal(t[3], y[1::2, 1::2])
    np.testing.assert_array_equal(t[4], u)
    np.testing.assert_array_equal(t[5], v)


def test_identity_warp_layout() -> None:
    """來源相機剛好等於 medmodel 內參（512×256、f 910、cy 47.6）且 rpy = 0 → narrow 視角是恆等 warp。"""
    cam = CameraModel.from_intrinsics(512, 256, 910.0, 910.0, 256.0, MEDMODEL_CY)
    M = model_warp_matrices(cam)
    np.testing.assert_allclose(M[0], np.eye(3), atol=1e-6)
    rng = np.random.default_rng(3)
    nv12 = rng.integers(0, 256, (384, 512), dtype=np.uint8)
    out = FramePacker(cam).pack_nv12(nv12)
    y = nv12[:256]
    uv = nv12[256:]
    np.testing.assert_array_equal(out[0, 0], y[0::2, 0::2])
    np.testing.assert_array_equal(out[0, 1], y[1::2, 0::2])
    np.testing.assert_array_equal(out[0, 2], y[0::2, 1::2])
    np.testing.assert_array_equal(out[0, 3], y[1::2, 1::2])
    np.testing.assert_array_equal(out[0, 4], uv[:, 0::2])  # U
    np.testing.assert_array_equal(out[0, 5], uv[:, 1::2])  # V


def test_warp_matrices_are_openpilot_get_warp_matrix() -> None:
    cam = CAMS[2]
    M = model_warp_matrices(cam)
    np.testing.assert_allclose(M[0], get_warp_matrix(cam.rpy_rad, cam.K, False), rtol=1e-6)
    np.testing.assert_allclose(M[1], get_warp_matrix(cam.rpy_rad, cam.K, True), rtol=1e-6)
    # 模型影像中 calib 地平線中心（narrow: (256, 47.6)，wide: (256, 151.8)）對到來源的道路消失點
    vp = np.array(cam.vanishing_point())
    for v, K in ((0, medmodel_intrinsics), (1, sbigmodel_intrinsics)):
        p = M[v].astype(np.float64) @ np.array([K[0, 2], K[1, 2], 1.0])
        np.testing.assert_allclose(p[:2] / p[2], vp, atol=1e-2)


def test_resolution_change_uses_scaled_intrinsics() -> None:
    """cam 設 1920×1080，實際收到 1280×720（同一顆相機縮小）→ 等同用 cam.scaled() 的內參。"""
    cam = CameraModel.from_hfov(1920, 1080, 75.0, pitch_deg=3.0)
    img = np.random.default_rng(4).integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    a = FramePacker(cam).pack_bgr(img)
    b = FramePacker(cam.scaled(1280, 720)).pack_bgr(img)
    assert (a != b).mean() < 1e-3  # 只允許 float32 捨入邊界上的極少數像素不同


def test_coverage_reports_clamped_edges() -> None:
    """16:9、地平線在中心時：narrow 視角（±15.7°、+3°/−12.9°）要 HFOV ≥ ~44°，
    wide 視角（±29.4°、+18.4°/−12.9°）要 HFOV ≥ ~61°，否則邊緣像素被重複（coverage < 1）。"""
    def cover(hfov: float) -> tuple[float, float]:
        pk = FramePacker(CameraModel.from_hfov(1920, 1080, hfov))
        pk.index_map(LAYOUT_I420, 1920, 1080)
        return pk.coverage

    assert cover(90.0) == (1.0, 1.0)
    assert cover(62.0) == (1.0, 1.0)
    narrow, wide = cover(50.0)
    assert narrow == 1.0 and wide < 0.95
    narrow, wide = cover(30.0)
    assert narrow < 0.8 and wide < 0.4


def test_odd_size_bgr_is_cropped() -> None:
    cam = CameraModel.from_hfov(1281, 721, 70.0)
    out = FramePacker(cam).pack_bgr(np.zeros((721, 1281, 3), np.uint8))
    assert out.shape == (2, 6, 128, 256)


def test_cv2_bgr_to_yuv_is_bt601_limited_range() -> None:
    """BGR 來源用 cv2 I420（BT.601 limited）：與 comma 裝置 ISP 的 YUV 係數同一套
    （camerad ife.h 的 CSC 暫存器解出來 Y ≈ .258R+.508G+.102B+16、Cb ≈ -.148R-.289G+.4375B+128）。"""
    import cv2

    rgb = np.random.default_rng(5).integers(0, 256, (64, 3))
    row = np.repeat(rgb[:, ::-1], 2, axis=0)  # (128, 3) BGR，每個顏色佔 2 欄
    img = np.stack([row, row]).astype(np.uint8)  # (2, 128, 3)：每個 2×2 區塊同色，色度次取樣不影響
    i420 = cv2.cvtColor(img, cv2.COLOR_BGR2YUV_I420)  # (3, 128)：Y 兩列 + U 64 + V 64
    y = i420[0, 0::2].astype(np.float64)
    u = i420[2, :64].astype(np.float64)
    v = i420[2, 64:].astype(np.float64)
    r, g, b = (rgb[:, k].astype(np.float64) for k in range(3))
    assert np.abs(y - (16 + 0.257 * r + 0.504 * g + 0.098 * b)).max() <= 1.0
    assert np.abs(u - (128 - 0.148 * r - 0.291 * g + 0.439 * b)).max() <= 1.5
    assert np.abs(v - (128 + 0.439 * r - 0.368 * g - 0.071 * b)).max() <= 1.5
