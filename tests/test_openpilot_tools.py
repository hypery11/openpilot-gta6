"""openpilot integration helpers: ONNX metadata parsing, safe deserialization of output_slices, overlay drawing, LFS pointer check, 20 Hz resampling."""

from __future__ import annotations

import base64
import importlib.util
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

from opgta6.models.op_backends import decode_output_slices, read_onnx_metadata
from opgta6.models.op_draw import draw_model_inputs, draw_overlay
from opgta6.models.op_geometry import CameraModel
from opgta6.models.op_testing import SUPERCOMBO_SLICES, FakeSupercomboRunner
from opgta6.models.op_vendor.constants import Plan
from opgta6.models.openpilot import WARMUP_STEPS, OpenpilotDriver

ROOT = Path(__file__).resolve().parents[1]


def _load_tool(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _ld(field: int, payload: bytes) -> bytes:
    assert len(payload) < 128
    return bytes([(field << 3) | 2, len(payload)]) + payload


def test_read_onnx_metadata_minimal_protobuf(tmp_path: Path) -> None:
    entry = _ld(1, b"output_slices") + _ld(2, b"abc")
    model = bytes([0x08, 10]) + _ld(7, b"\x0a\x03xyz") + _ld(14, entry) + _ld(14, _ld(1, b"k") + _ld(2, b"v"))
    p = tmp_path / "m.onnx"
    p.write_bytes(model)
    assert read_onnx_metadata(p) == {"output_slices": "abc", "k": "v"}


def test_output_slices_unpickler_only_allows_slice() -> None:
    ok = {"output_slices": base64.b64encode(pickle.dumps(SUPERCOMBO_SLICES)).decode()}
    assert decode_output_slices(ok) == SUPERCOMBO_SLICES
    bad = {"output_slices": base64.b64encode(pickle.dumps({"x": Path("/tmp")})).decode()}
    with pytest.raises(pickle.UnpicklingError):
        decode_output_slices(bad)


def _result():
    fake = FakeSupercomboRunner()
    xs = np.linspace(0, 120, 33)
    fake.mu("plan")[:, Plan.POSITION] = np.stack([xs, 0.002 * xs**2, np.zeros(33)], 1)
    fake.mu("plan")[:, Plan.ACCELERATION] = [0.8, 0, 0]
    ll = fake.mu("lane_lines")
    ll[:, :, 0] = np.array([-5.4, -1.8, 1.8, 5.4])[:, None] + 0.002 * xs**2
    ll[:, :, 1] = 1.22
    fake.raw("lane_lines_prob")[:] = 5.0
    re = fake.mu("road_edges")
    re[0, :, 0], re[1, :, 0], re[:, :, 1] = -7.0, 7.0, 1.22
    fake.mu("lead")[0] = [30.0, 0.0, 10.0, 0.0]
    fake.raw("lead_prob")[:] = [5.0, -5, -5]
    fake.mu("pose")[0] = 15.0
    cam = CameraModel.from_hfov(1920, 1080, 70.0, height_m=1.22)
    drv = OpenpilotDriver(None, cam, runner=fake)
    img = np.zeros((1080, 1920, 3), np.uint8)
    for i in range(WARMUP_STEPS + 1):
        res = drv.step(img, t_ns=(i + 1) * 50_000_000)
    return drv, res


@pytest.mark.parametrize("size", [(1920, 1080), (1280, 720), (640, 360), (1344, 760)])
def test_draw_overlay_any_resolution(size: tuple[int, int]) -> None:
    drv, res = _result()
    w, h = size
    img = np.full((h, w, 3), 60, np.uint8)
    out = drv.draw(img, res, show_views=True, show_horizon=True, hud_extra=["test"])
    assert out is img and out.shape == (h, w, 3) and out.dtype == np.uint8
    # the path is near the bottom-center of the frame (road surface)
    lower = img[h // 2 :, w // 4 : 3 * w // 4].astype(int)
    assert np.abs(lower - 60).sum() > 0
    # the stock style can be drawn too
    draw_overlay(np.full((h, w, 3), 60, np.uint8), res, drv.cam, path_style="stock")


def test_draw_model_inputs_shape() -> None:
    drv, _ = _result()
    vis = draw_model_inputs(drv.packer.pack(np.zeros((1080, 1920, 3), np.uint8)))
    assert vis.shape == (512, 512, 3)


def test_lfs_pointer_parse() -> None:
    fetch = _load_tool("fetch_openpilot_model")
    oid = fetch.PINNED_OID
    ptr = f"version https://git-lfs.github.com/spec/v1\noid sha256:{oid}\nsize {fetch.PINNED_SIZE}\n".encode()
    assert fetch.parse_pointer(ptr) == (oid, fetch.PINNED_SIZE)
    assert fetch.parse_pointer(b"not a pointer") is None
    assert fetch.object_url(oid) == f"https://huggingface.co/buckets/commaai/openpilot-lfs/resolve/sha256/{oid}"


@pytest.mark.parametrize("fps,expect_every", [(20.0, 1), (60.0, 3), (40.0, 2)])
def test_resample_20hz_regular(fps: float, expect_every: int) -> None:
    overlay = _load_tool("op_overlay")
    src = [(i / fps, i) for i in range(int(fps * 3))]
    out = [f for _, f in overlay.resample_20hz(iter(src))]
    assert out == list(range(0, len(src), expect_every))


def test_resample_20hz_30fps_keeps_20_per_second() -> None:
    overlay = _load_tool("op_overlay")
    src = [(i / 30.0, i) for i in range(90)]
    times = [t for t, _ in overlay.resample_20hz(iter(src))]
    assert len(times) == 60
    gaps = np.diff(times)
    assert gaps.min() > 0.03 and gaps.max() < 0.07
