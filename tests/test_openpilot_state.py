"""Recurrent state: state_* is fed back from next_state_* every step; reset, automatic reset, warm-up; desire / traffic / action_t inputs.

The first half uses a fake backend (no model file needed); the second half uses the real driving_supercombo.onnx (skipped if not downloaded) to verify the FIFO semantics inside the ONNX.
"""

from __future__ import annotations

import numpy as np
import pytest

from opgta6.models.op_geometry import CameraModel
from opgta6.models.op_testing import FakeSupercomboRunner
from opgta6.models.openpilot import DEFAULT_MODEL_PATH, WARMUP_STEPS, OpenpilotDriver

DT_NS = 50_000_000
CAM = CameraModel.from_hfov(640, 360, 70.0)


def frames(n: int, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 256, (360, 640, 3), dtype=np.uint8) for _ in range(n)]


def fake_driver(**kw) -> tuple[OpenpilotDriver, FakeSupercomboRunner]:
    fake = FakeSupercomboRunner()
    return OpenpilotDriver(None, CAM, runner=fake, **kw), fake


# --------------------------------------------------------------------- fake backend
def test_state_outputs_are_fed_back_next_step() -> None:
    drv, fake = fake_driver()
    assert set(drv.state_pairs) == {"state_img_q", "state_desire_q", "state_feat_q"}
    for i, f in enumerate(frames(4)):
        drv.step(f, t_ns=(i + 1) * DT_NS)
    for k in range(1, 4):
        for name, nxt in drv.state_pairs.items():
            np.testing.assert_array_equal(fake.calls[k][name], fake.results[k - 1][nxt])
    # the state is all zeros on the first step
    for name in drv.state_pairs:
        assert not fake.calls[0][name].any()


def test_inputs_shapes_dtypes_and_new_img_is_packed_frame() -> None:
    drv, fake = fake_driver()
    f = frames(1)[0]
    drv.step(f, t_ns=DT_NS)
    feeds = fake.calls[0]
    for name, (shape, dtype) in fake.input_specs.items():
        assert feeds[name].shape == shape and feeds[name].dtype == dtype, name
    np.testing.assert_array_equal(feeds["new_img"], drv.packer.pack(f))


def test_reset_clears_everything() -> None:
    drv, fake = fake_driver()
    fake.raw("action")[1] = 1.0
    for i, f in enumerate(frames(WARMUP_STEPS + 2)):
        drv.step(f, v_ego=10.0, t_ns=(i + 1) * DT_NS)
    assert drv.state["state_img_q"].any() and drv.prev_action.desiredAcceleration != 0.0
    drv.reset()
    assert all(not v.any() for v in drv.state.values())
    assert drv.step_count == 0 and drv.prev_action.desiredAcceleration == 0.0
    assert not drv.publish_state.disengage_buffer.any()


def test_warmup_flags() -> None:
    drv, _ = fake_driver()
    res = [drv.step(f, t_ns=(i + 1) * DT_NS) for i, f in enumerate(frames(WARMUP_STEPS + 2))]
    assert [r.warming_up for r in res] == [True] * WARMUP_STEPS + [False, False]
    assert [r.valid for r in res] == [False] * WARMUP_STEPS + [True, True]
    assert [r.step for r in res] == list(range(WARMUP_STEPS + 2))


@pytest.mark.parametrize("next_t", [10 * DT_NS + 2_000_000_000, 5 * DT_NS])  # 2 s gap / time going backwards
def test_auto_reset_on_gap_or_time_reversal(next_t: int) -> None:
    drv, fake = fake_driver(reset_gap_s=1.0)
    fs = frames(10)
    for i in range(10):
        drv.step(fs[i], t_ns=(i + 1) * DT_NS)
    r = drv.step(fs[0], t_ns=next_t)
    assert r.step == 0 and r.warming_up and r.dt_s is None
    assert not fake.calls[-1]["state_img_q"].any()  # the model receives the zeroed state


def test_dt_reported() -> None:
    drv, _ = fake_driver()
    fs = frames(2)
    drv.step(fs[0], t_ns=DT_NS)
    r = drv.step(fs[1], t_ns=DT_NS + 66_000_000)
    assert r.dt_s == pytest.approx(0.066)


def test_desire_is_rising_edge_pulse() -> None:
    drv, fake = fake_driver()
    fs = frames(6)
    drv.step(fs[0], t_ns=DT_NS)  # none -> all zeros
    drv.desire = 3  # laneChangeLeft
    drv.step(fs[1], t_ns=2 * DT_NS)
    drv.step(fs[2], t_ns=3 * DT_NS)  # a sustained request is still sent only once, on the rising edge
    drv.desire = 0
    drv.step(fs[3], t_ns=4 * DT_NS)
    drv.desire = 3
    drv.step(fs[4], t_ns=5 * DT_NS)
    d = [c["desire"] for c in fake.calls]
    assert not d[0].any()
    np.testing.assert_array_equal(d[1], np.eye(8, dtype=np.float32)[3])
    assert not d[2].any() and not d[3].any()
    np.testing.assert_array_equal(d[4], np.eye(8, dtype=np.float32)[3])


def test_traffic_convention_and_action_t() -> None:
    drv, fake = fake_driver(latency_s=0.2)
    drv.step(frames(1)[0], t_ns=DT_NS)
    np.testing.assert_array_equal(fake.calls[0]["traffic_convention"], [[1.0, 0.0]])  # right-hand traffic (left-hand-drive car)
    # modeld：lat = delay + DT_MDL/2；long = delay + LONG_SMOOTH_SECONDS(0.3) + DT_MDL/2
    np.testing.assert_allclose(fake.calls[0]["action_t"], [[0.225, 0.525]], rtol=1e-6)
    drv2, fake2 = fake_driver(right_hand_traffic=False, latency_s=0.3, long_latency_s=0.5)
    drv2.step(frames(1)[0], t_ns=DT_NS)
    np.testing.assert_array_equal(fake2.calls[0]["traffic_convention"], [[0.0, 1.0]])
    np.testing.assert_allclose(fake2.calls[0]["action_t"], [[0.325, 0.825]], rtol=1e-6)


# --------------------------------------------------------------------- real model
needs_model = pytest.mark.skipif(not DEFAULT_MODEL_PATH.is_file(),
                                 reason="no model file (uv run tools/fetch_openpilot_model.py)")


@pytest.fixture(scope="module")
def real_driver() -> OpenpilotDriver:
    pytest.importorskip("onnxruntime")
    return OpenpilotDriver(DEFAULT_MODEL_PATH, CAM, "ort-cpu")


@needs_model
def test_real_model_io_contract(real_driver: OpenpilotDriver) -> None:
    specs = real_driver.input_specs
    assert specs["new_img"] == ((2, 6, 128, 256), np.dtype(np.uint8))
    assert specs["state_img_q"] == ((2, 5, 6, 128, 256), np.dtype(np.uint8))
    assert specs["state_desire_q"] == ((132, 1, 8), np.dtype(np.float32))
    assert specs["state_feat_q"] == ((128, 1, 512), np.dtype(np.float32))
    assert real_driver.state_pairs == {"state_img_q": "next_state_img_q", "state_desire_q": "next_state_desire_q",
                                       "state_feat_q": "next_state_feat_q"}
    assert real_driver.output_slices["action"] == slice(2062, 2066)


@needs_model
def test_real_model_fifo_semantics(real_driver: OpenpilotDriver) -> None:
    """Real ONNX: the image queue is a 5-slot FIFO (newest last); the desire / feature queues shift left by one each step."""
    drv = real_driver
    drv.reset()
    fs = frames(7, seed=1)
    packed = [drv.packer.pack(f) for f in fs]
    prev_feat = None
    for i, f in enumerate(fs):
        res = drv.step(f, t_ns=(i + 1) * DT_NS)
        q = drv.state["state_img_q"]
        assert q.shape == (2, 5, 6, 128, 256) and q.dtype == np.uint8
        for k in range(5):  # q[:, 4] is this step, q[:, 3] the previous one, ...; missing entries are zero-filled
            j = i - (4 - k)
            if j >= 0:
                np.testing.assert_array_equal(q[:, k], packed[j])
            else:
                assert not q[:, k].any()
        feat = drv.state["state_feat_q"]
        if prev_feat is not None:
            np.testing.assert_array_equal(feat[:-1], prev_feat[1:])
        assert np.abs(feat[-1]).sum() > 0
        prev_feat = feat.copy()
        assert not drv.state["state_desire_q"].any()  # desire = none
        assert np.isfinite(res.plan_xyz).all() and np.isfinite(res.desired_curvature)
    assert res.valid and not res.warming_up


@needs_model
def test_real_model_state_matters(real_driver: OpenpilotDriver) -> None:
    """Same frame, different history -> different output (confirms the state really reaches the model)."""
    drv = real_driver
    fs = frames(6, seed=2)
    drv.reset()
    for i in range(5):
        drv.step(fs[i], t_ns=(i + 1) * DT_NS)
    a = drv.step(fs[5], t_ns=6 * DT_NS)
    drv.reset()
    for i in range(5):
        drv.step(fs[0], t_ns=(i + 1) * DT_NS)
    b = drv.step(fs[5], t_ns=6 * DT_NS)
    assert not np.allclose(a.plan_xyz, b.plan_xyz)
