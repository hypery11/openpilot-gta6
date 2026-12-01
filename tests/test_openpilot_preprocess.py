"""openpilot model preprocessing: warp / YUV420 6-channel layout, checked against the openpilot / tinygrad reference code paths.

The reference implementation is opgta6/models/op_vendor/warp.py (a line-by-line port of tinygrad examples/openpilot/compile_warp.py)
and op_vendor/transformations/model.py (openpilot get_warp_matrix).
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
    CameraModel.comma_ar0231(pitch_deg=1.2, yaw_deg=-0.8),  # one of the two camera sizes modeld compiles warps for
    CameraModel.comma_os04c10(pitch_deg=-1.69, yaw_deg=-0.37),  # the other one (CI test route)
    CameraModel.from_hfov(1920, 1080, 70.0, pitch_deg=4.0, roll_deg=1.0),  # Remote Play 1080p
    CameraModel.from_hfov(1280, 720, 100.0, pitch_deg=-2.0, yaw_deg=3.0),  # simulator 720p, wide FOV
    CameraModel.from_hfov(1280, 720, 30.0, pitch_deg=8.0),  # very narrow: the wide view extends far outside the frame (edges clamped)
]


def _ref_new_img(cam: CameraModel, buf: np.ndarray, stride: int, y_height: int, uv_height: int) -> np.ndarray:
    nv12 = NV12Frame(cam.width, cam.height, stride, y_height, uv_height, buf.size)
    prep = make_frame_prepare(nv12, MODEL_W, MODEL_H)
    return run_frames(prep, np.stack([buf, buf]), model_warp_matrices(cam))


@pytest.mark.parametrize("cam", CAMS, ids=lambda c: f"{c.width}x{c.height}-{c.hfov_deg:.0f}deg")
def test_fast_pack_matches_tinygrad_reference_padded_nv12(cam: CameraModel) -> None:
    """With the openpilot VisionBuf layout (stride aligned to 128, height aligned to 32/16), the fast path is bit-identical to the reference."""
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
    """An opgta6 Frame (NV12, no padding) goes through pack() and matches the reference."""
    w, h = cam.width, cam.height
    data = np.random.default_rng(1).integers(0, 256, (h * 3 // 2, w), dtype=np.uint8)
    fr = Frame(1, 0, w, h, FMT_NV12, data)
    ref = _ref_new_img(cam, data.reshape(-1), w, h, h // 2)
    out = FramePacker(cam).pack(fr)
    np.testing.assert_array_equal(out, ref)
    assert out.flags.c_contiguous


def test_bgr_i420_path_equals_nv12_path() -> None:
    """A BGR source goes through I420 (planar UV); the result must be identical to converting to NV12 first and then packing."""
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
    """compile_warp.frames_to_tensor: [Y even rows even cols, Y odd rows even cols, Y even rows odd cols, Y odd rows odd cols, U, V]."""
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
    """Source camera exactly equal to the medmodel intrinsics (512×256, f 910, cy 47.6) and rpy = 0 -> the narrow view is an identity warp."""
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
    # the calib horizon center in the model image (narrow: (256, 47.6), wide: (256, 151.8)) maps to the road vanishing point in the source
    vp = np.array(cam.vanishing_point())
    for v, K in ((0, medmodel_intrinsics), (1, sbigmodel_intrinsics)):
        p = M[v].astype(np.float64) @ np.array([K[0, 2], K[1, 2], 1.0])
        np.testing.assert_allclose(p[:2] / p[2], vp, atol=1e-2)


def test_resolution_change_uses_scaled_intrinsics() -> None:
    """cam set to 1920×1080 but 1280×720 received (same camera, downscaled) -> equivalent to using cam.scaled() intrinsics."""
    cam = CameraModel.from_hfov(1920, 1080, 75.0, pitch_deg=3.0)
    img = np.random.default_rng(4).integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    a = FramePacker(cam).pack_bgr(img)
    b = FramePacker(cam.scaled(1280, 720)).pack_bgr(img)
    assert (a != b).mean() < 1e-3  # only a very few pixels on float32 rounding boundaries may differ


def test_coverage_reports_clamped_edges() -> None:
    """16:9 with the horizon at center: the narrow view (±15.7°, +3°/-12.9°) needs HFOV >= ~44°,
    the wide view (±29.4°, +18.4°/-12.9°) needs HFOV >= ~61°; otherwise edge pixels are repeated (coverage < 1)."""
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
    """BGR sources use cv2 I420 (BT.601 limited): the same YUV coefficients as the comma device ISP
    (solving the CSC registers in camerad ife.h gives Y ≈ .258R+.508G+.102B+16, Cb ≈ -.148R-.289G+.4375B+128)."""
    import cv2

    rgb = np.random.default_rng(5).integers(0, 256, (64, 3))
    row = np.repeat(rgb[:, ::-1], 2, axis=0)  # (128, 3) BGR, each color takes 2 columns
    img = np.stack([row, row]).astype(np.uint8)  # (2, 128, 3): every 2×2 block is one color, so chroma subsampling has no effect
    i420 = cv2.cvtColor(img, cv2.COLOR_BGR2YUV_I420)  # (3, 128): two Y rows + U 64 + V 64
    y = i420[0, 0::2].astype(np.float64)
    u = i420[2, :64].astype(np.float64)
    v = i420[2, 64:].astype(np.float64)
    r, g, b = (rgb[:, k].astype(np.float64) for k in range(3))
    assert np.abs(y - (16 + 0.257 * r + 0.504 * g + 0.098 * b)).max() <= 1.0
    assert np.abs(u - (128 - 0.148 * r - 0.291 * g + 0.439 * b)).max() <= 1.5
    assert np.abs(v - (128 + 0.439 * r - 0.368 * g - 0.071 * b)).max() <= 1.5
