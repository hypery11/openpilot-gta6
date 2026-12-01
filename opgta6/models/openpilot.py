"""Run openpilot's current on-device driving model (driving_supercombo.onnx) on any picture.

    from opgta6.models.openpilot import OpenpilotDriver, CameraModel
    cam = CameraModel.from_hfov(1920, 1080, hfov_deg=70, height_m=1.3, pitch_deg=2)
    drv = OpenpilotDriver("models/openpilot/driving_supercombo.onnx", cam, backend="ort-cpu")
    res = drv.step(frame)            # one frame every 50 ms (20 Hz)
    drv.draw(img_bgr, res)           # comma-style overlay (any resolution)

What matches openpilot modeld (b1a6620)
---------------------------------------
- Both views are cropped from the same frame (what modeld does without a wide camera): narrow = medmodel (f 910,
  about 31 deg HFOV), wide = sbigmodel (f 455, about 59 deg HFOV); the warp and the YUV420 6-channel layout are
  bit-identical to tinygrad compile_warp.py (op_geometry.FramePacker).
- Recurrent state: every model input with a matching next_* output (state_img_q, state_desire_q,
  state_feat_q) is fed back each step; reset() zeroes them (as after modeld warmup).
  The image queue is a 5-slot FIFO and the model takes [t-4, t] (0.2 s apart at 20 Hz) -- these are the "two stacked frames",
  so it must be called at 20 Hz, otherwise the model's sense of speed scales accordingly.
- desire is sent as a pulse on the rising edge only; default none (all 0). traffic_convention defaults to right-hand traffic [1, 0].
- action_t = [lat_delay + DT_MDL + DT_MDL/2, long_delay + 0.3 + DT_MDL + DT_MDL/2] (modeld's formula);
  here lat_delay + DT_MDL are combined into latency_s, "total delay from capture to game response".
- desired_curvature = action[0] / max(2.5, v)^2, desired_accel with 0.3 s first-order smoothing, should_stop,
  hold the previous curvature at low speed (< 0.3 m/s) (get_action_from_model); confidence green/yellow/red and
  hardBrakePredicted as in fill_model_msg.

Coordinate convention conversion (openpilot calib: x forward y right z down -> project ego: x forward y left z up, origin on the road below the camera)
---------------------------------------------------------------------------------------------------------------------------------------------------
- Curvature, lateral acceleration, yaw and yaw rate: openpilot is positive for right turns -> here positive for left turns (negated).
  Basis: controlsd's curvature = -VM.calc_curvature(steeringAngleDeg) (steering angle positive left),
  paramsd's road yaw rate = -angular_velocity.z; in measured rlogs desiredCurvature vs steering angle correlates at -0.91.
- Position: y -> -y; z -> height_m - z (lane lines and road edges are on the road, z~0). The path (plan) is the camera's trajectory,
  converted to the trajectory of the road point below the camera: z -> -z (flat road z~0).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .op_backends import BACKENDS, ModelRunner, decode_output_slices, make_runner
from .op_geometry import (
    HEIGHT_INIT_M,
    CameraModel,
    FramePacker,
    VirtualHood,
    calib_to_ego,
    project_ego,
)
from .op_vendor.constants import Meta, ModelConstants, Plan
from .op_vendor.drive_helpers import DT_MDL
from .op_vendor.modeld_helpers import (
    LONG_SMOOTH_SECONDS,
    Action,
    PublishState,
    get_action_from_model,
    update_meta,
)
from .op_vendor.parse_model_outputs import Parser
from .op_vendor.transformations.orientation import euler_from_rot, rot_from_euler

__all__ = [
    "BACKENDS",
    "CameraModel",
    "DEFAULT_MODEL_PATH",
    "DESIRES",
    "OPLead",
    "OPResult",
    "OpenpilotDriver",
    "confidence_from_score",
    "make_camera",
]

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = ROOT / "models" / "openpilot" / "driving_supercombo.onnx"

# Order of Desire in log.capnp
DESIRES = ("none", "turnLeft", "turnRight", "laneChangeLeft", "laneChangeRight", "keepLeft", "keepRight")

T_IDXS = np.array(ModelConstants.T_IDXS, dtype=np.float32)
X_IDXS = np.array(ModelConstants.X_IDXS, dtype=np.float32)
LEAD_T_IDXS = np.array(ModelConstants.LEAD_T_IDXS, dtype=np.float32)

# Image queue has 5 slots and the model takes [t-4, t]: after reset the first 4 steps have no real t-4 frame
WARMUP_STEPS = 4

# calibrationd's "straight and fast enough" condition (used to estimate pitch / yaw residuals)
CALIB_MIN_SPEED = 15 * 0.44704  # 15 mph
CALIB_MAX_YAW_RATE = math.radians(2.0)
CALIB_MAX_VEL_ANGLE_STD = math.radians(0.25)


@dataclass
class OPLead:
    """One lead-car hypothesis (modelV2.leadsV3[i]), converted to ego coordinates (y positive left)."""

    prob: float  # probability that this hypothesis holds
    prob_time_s: float  # 0 / 2 / 4: hypothesis "a car ahead in t seconds"
    t: np.ndarray  # (6,) seconds, LEAD_T_IDXS
    x: np.ndarray  # (6,) distance ahead, m (camera at origin)
    y: np.ndarray  # (6,) lateral, m, positive left
    v: np.ndarray  # (6,) lead speed m/s (absolute, not relative)
    a: np.ndarray  # (6,) lead acceleration m/s^2
    x_std: np.ndarray
    y_std: np.ndarray
    v_std: np.ndarray
    a_std: np.ndarray


@dataclass
class OPResult:
    """Result of one inference step; geometry is in project ego coordinates (x forward, y left, z up, origin on the road below the camera)."""

    t_capture_ns: int
    frame_seq: int
    step: int  # step number since reset() (from 0)
    valid: bool  # all outputs finite and warmed up (downstream should only use valid results)
    warming_up: bool  # the first WARMUP_STEPS (4) steps have no real t-4 frame yet; outputs are untrustworthy
    # ---- control (positive for left turns) ----
    desired_curvature: float  # 1/m
    desired_accel: float  # m/s^2 (after openpilot's 0.3 s smoothing)
    should_stop: bool
    desired_lat_accel: float  # action[0]: desired lateral acceleration m/s^2, positive left
    desired_curvature_raw: float  # without the low-speed hold
    desired_accel_raw: float  # unsmoothed
    v_ego: float  # speed used to convert to curvature, m/s
    v_ego_source: str  # "given" | "pose" | "plan"
    action_t: tuple[float, float]  # (lat, long) seconds actually fed to the model
    # ---- path (33 points, T_IDXS = 10*(i/32)^2 seconds) ----
    plan_t: np.ndarray  # (33,)
    plan_xyz: np.ndarray  # (33, 3) m
    plan_xyz_std: np.ndarray  # (33, 3)
    plan_v: np.ndarray  # (33, 3) m/s
    plan_a: np.ndarray  # (33, 3) m/s²
    plan_yaw: np.ndarray  # (33,) rad, positive left
    plan_yaw_rate: np.ndarray  # (33,) rad/s, positive left
    # ---- lane lines and road edges (X_IDXS = 192*(i/32)^2 meters) ----
    lane_lines: np.ndarray  # (4, 33, 2) [x, y]; 0 leftmost -> 3 rightmost (1, 2 are the ego lane's left and right lines)
    lane_lines_z: np.ndarray  # (4, 33)
    lane_line_probs: np.ndarray  # (4,)
    lane_line_stds: np.ndarray  # (4,) std of y near the car
    road_edges: np.ndarray  # (2, 33, 2) [x, y]; 0 left, 1 right
    road_edges_z: np.ndarray  # (2, 33)
    road_edge_stds: np.ndarray  # (2,)
    # ---- lead cars ----
    leads: list[OPLead]
    # ---- ego motion (visual odometry, cameraOdometry) ----
    pose_v: np.ndarray  # (3,) m/s: x forward, y left, z up
    pose_w: np.ndarray  # (3,) rad/s: roll, pitch, yaw rate (yaw positive left)
    pose_v_std: np.ndarray
    pose_w_std: np.ndarray
    model_height_m: float  # camera height above ground estimated by the model (road_transform z; used by calibrationd)
    # ---- confidence / uncertainty ----
    confidence: float  # 0..1, monotonic map of openpilot's confidence score: green >= 0.7 > yellow >= 0.3 > red (0 while warming up)
    confidence_class: str  # "green" | "yellow" | "red" (openpilot modelV2.confidence)
    confidence_score: float  # raw openpilot score, higher = more uncertain (< 0.01165 green, < 0.06157 yellow)
    engaged_prob: float
    disengage_probs: np.ndarray  # (5,) probability of any takeover (gas/brake/steering) within 2/4/6/8/10 s
    hard_brake_predicted: bool
    desire_state: np.ndarray  # (8,)
    calib_obs_rpy_deg: np.ndarray | None  # when straight and fast enough, suggested rpyCalib from pose (degrees)
    # ---- time ----
    preprocess_ms: float
    inference_ms: float
    total_ms: float
    dt_s: float | None  # time since the previous step (t_ns)
    raw: dict[str, np.ndarray] | None = field(default=None, repr=False)  # with keep_raw=True: parsed results in openpilot conventions

    @property
    def plan_xy(self) -> np.ndarray:
        """[x, y] of the (33, 2) path (ego, y positive left)."""
        return self.plan_xyz[:, :2]

    @property
    def lead(self) -> OPLead | None:
        """Lead car at t=0 (only counts if probability > 0.5)."""
        ld = self.leads[0] if self.leads else None
        return ld if ld is not None and ld.prob > 0.5 else None

    @property
    def lane_center_y(self) -> float | None:
        """Lateral position of the ego lane center at x~0 (positive left); only when both lines have probability > 0.3."""
        if self.lane_line_probs[1] > 0.3 and self.lane_line_probs[2] > 0.3:
            return float(0.5 * (self.lane_lines[1, 0, 1] + self.lane_lines[2, 0, 1]))
        return None

    def to_plan(self) -> Any:
        """Convert to opgta6.plan.Plan (for perception fusion)."""
        from ..plan import Plan

        lead = self.lead
        ttc = None
        if lead is not None:
            closing = self.v_ego - float(lead.v[0])
            ttc = float(lead.x[0]) / closing if closing > 0.1 else None
        idx = int(np.searchsorted(self.plan_t, 1.0))  # heading 1 second ahead
        return Plan(
            t_capture_ns=self.t_capture_ns,
            valid=self.valid,
            curvature=self.desired_curvature,
            path_xy=self.plan_xyz[:, :2].copy(),
            lateral_offset_m=self.lane_center_y,
            heading_err_rad=float(self.plan_yaw[idx]),
            v_est=float(self.pose_v[0]),
            lead_dist_m=float(lead.x[0]) if lead is not None else None,
            lead_ttc_s=ttc,
            emergency_brake=self.hard_brake_predicted,
            stop_request=self.should_stop,
            confidence=self.confidence if self.valid else 0.0,
            sources=["openpilot"],
            debug={"desired_accel": self.desired_accel, "confidence_class": self.confidence_class,
                   "inference_ms": self.inference_ms},
        )


def _flip_lr(a: np.ndarray) -> np.ndarray:
    """openpilot (x, y right, z down) vectors -> ego (x, y left, z up): diag(1, -1, -1) (180 deg about the x axis)."""
    out = np.array(a, dtype=np.float64, copy=True)
    out[..., 1] *= -1
    out[..., 2] *= -1
    return out


class OpenpilotDriver:
    """Standalone runner for the openpilot driving model (no openpilot install needed)."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        cam: CameraModel | None = None,
        backend: str = "ort-cpu",
        *,
        latency_s: float = 0.2,
        long_latency_s: float | None = None,
        right_hand_traffic: bool = True,
        v_ego_source: str = "pose",
        reset_gap_s: float = 1.0,
        keep_raw: bool = False,
        backend_options: dict[str, Any] | None = None,
        runner: ModelRunner | None = None,
        vhood: VirtualHood | None = None,
    ) -> None:
        """
        model_path: driving_supercombo.onnx (default models/openpilot/, download with tools/fetch_openpilot_model.py).
        cam: source camera; None uses a 1920x1080, 70 deg HFOV default.
        backend: "ort-cpu" | "ort-coreml" | "tinygrad" (see op_backends.py).
        latency_s: total delay from frame capture to the game's steering response (s) -> action_t[0] = latency_s + DT_MDL/2.
            On real openpilot cars about 0.15-0.65 s (lagd's range); the model was only trained around there.
        long_latency_s: total longitudinal (gas / brake) delay, defaults to latency_s -> action_t[1] = long + 0.3 + DT_MDL/2.
        v_ego_source: which model estimate converts to curvature when v_ego isn't given: "pose" (visual odometry) or "plan" (path speed at t=0).
        reset_gap_s: if the time since the previous step exceeds this (or time goes backward), reset() automatically.
        runner: pass an already built inference backend (a fake backend for tests, or one session shared by several drivers).
        """
        self.model_path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
        self.cam = cam if cam is not None else CameraModel.from_hfov(1920, 1080, 70.0)
        if v_ego_source not in ("pose", "plan"):
            raise ValueError("v_ego_source must be 'pose' or 'plan'")
        self.backend = backend
        if runner is None:
            if not self.model_path.is_file():
                raise FileNotFoundError(f"{self.model_path} does not exist; run uv run tools/fetch_openpilot_model.py first")
            opts = dict(backend_options or {})
            if backend == "ort-coreml" and "coreml_cache_dir" not in opts:
                # Compiled CoreML model cache (first run 7-13 s -> 0.2 s afterwards); the directory includes the model sha256, so a new model never uses a stale cache
                opts["coreml_cache_dir"] = self.model_path.parent / "coreml_cache" / model_sha256(self.model_path)[:16]
            runner = make_runner(self.model_path, backend, **opts)
        self.runner = runner
        self.output_slices = decode_output_slices(self.runner.metadata)
        self.model_info = self._model_info()
        self.input_specs = self.runner.input_specs
        out_names = set(self.runner.output_names)
        self.state_pairs = {n: f"next_{n}" for n in self.input_specs if f"next_{n}" in out_names}
        missing = {"new_img", "desire", "traffic_convention", "action_t"} - set(self.input_specs)
        if missing:
            raise RuntimeError(f"model inputs don't match (missing {missing}); this version supports the openpilot b1a6620 supercombo")
        self.parser = Parser()
        self.vhood = vhood  # chase camera -> virtual hood camera (op_geometry.VirtualHood); output coordinate origin moves to the virtual camera
        self.packer = FramePacker(self.cam, vhood)
        self.right_hand_traffic = right_hand_traffic
        self.v_ego_source = v_ego_source
        self.reset_gap_s = reset_gap_s
        self.keep_raw = keep_raw
        self.desire = 0  # index into DESIRES; 0 = none
        self.set_latency(latency_s, long_latency_s)
        self.reset()

    # ------------------------------------------------------------------
    def _model_info(self) -> dict[str, Any]:
        info: dict[str, Any] = {"path": str(self.model_path), "backend": self.runner.name,
                                "checkpoint": self.runner.metadata.get("model_checkpoint", "")}
        side = self.model_path.with_suffix(".json")
        if side.is_file():
            try:
                info.update(json.loads(side.read_text()))
            except (OSError, ValueError):
                pass
        return info

    def set_latency(self, latency_s: float, long_latency_s: float | None = None) -> None:
        """modeld: lat_action_t = lat_delay + frame_delay + action_delay; frame_delay = DT_MDL,
        action_delay = DT_MDL/2. Here latency_s = lat_delay + frame_delay (capture -> response)."""
        long_latency_s = latency_s if long_latency_s is None else long_latency_s
        self.latency_s, self.long_latency_s = float(latency_s), float(long_latency_s)
        lat_t = self.latency_s + DT_MDL / 2
        long_t = self.long_latency_s + LONG_SMOOTH_SECONDS + DT_MDL / 2
        self.action_t = np.array([[lat_t, long_t]], dtype=np.float32)

    def set_camera(self, cam: CameraModel) -> None:
        """Change the camera geometry (e.g. while tuning FOV / pitch); the recurrent state is kept."""
        self.cam = cam
        self.packer = FramePacker(cam, self.vhood)

    def warmup(self, steps: int = 3) -> float:
        """Run a few steps on an all-black picture, then reset() (tinygrad compiles / captures the JIT on the first two steps, CoreML compiles on the first).

        Returns the seconds spent. Call before the real-time loop starts so the first frames don't stall.
        """
        t0 = time.perf_counter()
        black = np.zeros((self.cam.height // 2 * 2, self.cam.width // 2 * 2, 3), np.uint8)
        for i in range(steps):
            self.step(black, t_ns=(i + 1) * int(DT_MDL * 1e9))
        self.reset()
        return time.perf_counter() - t0

    def reset(self) -> None:
        """Clear the recurrent state (image / desire / feature queues), the previous action and the confidence buffer."""
        self.state = {n: np.zeros(self.input_specs[n][0], self.input_specs[n][1]) for n in self.state_pairs}
        self.prev_desire = np.zeros(ModelConstants.DESIRE_LEN, dtype=np.float32)
        self.prev_action = Action()
        self.publish_state = PublishState()
        self.step_count = 0
        self._last_t_ns: int | None = None

    # ------------------------------------------------------------------
    def _inputs(self, new_img: np.ndarray) -> dict[str, np.ndarray]:
        desire_pulse = np.zeros(ModelConstants.DESIRE_LEN, dtype=np.float32)
        if 0 <= self.desire < ModelConstants.DESIRE_LEN:
            desire_pulse[self.desire] = 1
        # modeld: the model decides when an action ends; desire is pulsed only on the rising edge; none (index 0) is always 0
        desire_pulse[0] = 0
        desire = np.where(desire_pulse - self.prev_desire > 0.99, desire_pulse, 0).astype(np.float32)
        self.prev_desire[:] = desire_pulse
        traffic = np.zeros((1, 2), dtype=np.float32)
        traffic[0, 0 if self.right_hand_traffic else 1] = 1.0  # modeld: traffic_convention[int(is_rhd)] = 1
        feeds = {"new_img": new_img, "desire": desire.reshape(self.input_specs["desire"][0]),
                 "traffic_convention": traffic, "action_t": self.action_t}
        feeds.update(self.state)
        return feeds

    def step(self, frame: Any, v_ego: float | None = None, t_ns: int | None = None) -> OPResult:
        """Run one step (call at 20 Hz). frame: opgta6.types.Frame (NV12/BGR24) or a BGR ndarray.

        v_ego: known speed m/s (None if the game doesn't provide it; the model's own estimate is used instead).
        t_ns: this frame's timestamp (default frame.t_capture_ns), used to detect dropped frames / time going backward.
        """
        t0 = time.perf_counter()
        if t_ns is None:
            t_ns = int(getattr(frame, "t_capture_ns", 0) or time.monotonic_ns())
        dt_s = None
        if self._last_t_ns is not None:
            dt_s = (t_ns - self._last_t_ns) * 1e-9
            if dt_s <= 0 or dt_s > self.reset_gap_s:
                self.reset()
                dt_s = None
        self._last_t_ns = t_ns

        new_img = self.packer.pack(frame)
        t1 = time.perf_counter()
        outs = self.runner.run(self._inputs(new_img))
        t2 = time.perf_counter()
        for name, next_name in self.state_pairs.items():
            self.state[name] = outs[next_name]

        flat = np.array(outs["outputs"][0], dtype=np.float32)  # new array: the parser's softmax rewrites it in place
        raw_copy = flat.copy() if self.keep_raw else None
        net = self.parser.parse_outputs({k: flat[np.newaxis, s] for k, s in self.output_slices.items()})
        res = self._make_result(net, frame, t_ns, v_ego, dt_s)
        res.preprocess_ms = (t1 - t0) * 1e3
        res.inference_ms = (t2 - t1) * 1e3
        res.total_ms = (time.perf_counter() - t0) * 1e3
        if self.keep_raw:
            net["raw_pred"] = raw_copy
            res.raw = net
        self.step_count += 1
        return res

    process = step  # ARCHITECTURE.md: perception modules all provide process()

    # ------------------------------------------------------------------
    def _make_result(self, net: dict[str, np.ndarray], frame: Any, t_ns: int, v_ego: float | None,
                     dt_s: float | None) -> OPResult:
        h = self.vhood.virt_height_m if self.vhood is not None else self.cam.height_m
        plan = net["plan"][0]  # (33, 15) openpilot calib
        plan_std = net["plan_stds"][0]
        pose, pose_std = net["pose"][0], net["pose_stds"][0]

        v_pose = float(pose[0])
        v_plan = float(plan[0, Plan.VELOCITY][0])
        if v_ego is not None:
            v_used, v_src = max(float(v_ego), 0.0), "given"
        else:
            v_used = max(v_pose if self.v_ego_source == "pose" else v_plan, 0.0)
            v_src = self.v_ego_source

        warming = self.step_count < WARMUP_STEPS
        lat_t, long_t = (float(x) for x in self.action_t[0])
        action = get_action_from_model(net, self.prev_action, lat_t, long_t, v_used)
        a_lat_op = float(net["action"][0, 0])
        accel_raw = float(net["action"][0, 1])
        curv_raw_op = a_lat_op / max(2.5, v_used) ** 2

        if warming:
            # During the first 4 steps t-4 in the image queue is still 0 and the outputs (especially the self-estimated speed) are garbage:
            # keep them out of the 0.3 s acceleration smoothing and the confidence buffer (openpilot has real vehicle speed, so it doesn't need this)
            hard_brake, conf, score = False, "red", float("nan")
        else:
            self.prev_action = action
            hard_brake, conf, score = update_meta(net, self.publish_state, self.step_count - WARMUP_STEPS)

        # Lane lines / road edges: (n, 33, [y, z]) at X_IDXS
        ll = net["lane_lines"][0]
        re = net["road_edges"][0]
        ll_xyz = calib_to_ego(np.stack([np.broadcast_to(X_IDXS, ll.shape[:2]), ll[..., 0], ll[..., 1]], -1), h)
        re_xyz = calib_to_ego(np.stack([np.broadcast_to(X_IDXS, re.shape[:2]), re[..., 0], re[..., 1]], -1), h)

        leads = []
        for i in range(net["lead"].shape[1]):
            ld, sd = net["lead"][0, i], net["lead_stds"][0, i]  # (6, 4) x, y, v, a
            leads.append(OPLead(
                prob=float(net["lead_prob"][0, i]), prob_time_s=float(ModelConstants.LEAD_T_OFFSETS[i]),
                t=LEAD_T_IDXS.copy(), x=ld[:, 0].astype(np.float64), y=-ld[:, 1].astype(np.float64),
                v=ld[:, 2].astype(np.float64), a=ld[:, 3].astype(np.float64),
                x_std=sd[:, 0].astype(np.float64), y_std=sd[:, 1].astype(np.float64),
                v_std=sd[:, 2].astype(np.float64), a_std=sd[:, 3].astype(np.float64),
            ))

        meta = net["meta"][0]
        any_dis = 1 - ((1 - meta[Meta.BRAKE_DISENGAGE]) * (1 - meta[Meta.GAS_DISENGAGE]) * (1 - meta[Meta.STEER_OVERRIDE]))

        calib_obs = None if warming else self._calib_observation(pose, pose_std)
        finite = bool(np.isfinite(plan).all() and np.isfinite(net["action"]).all())
        plan_xyz = _flip_lr(plan[:, Plan.POSITION])  # camera trajectory; once converted to road points z needs no extra height

        return OPResult(
            t_capture_ns=int(t_ns),
            frame_seq=int(getattr(frame, "seq", self.step_count)),
            step=self.step_count,
            valid=finite and not warming,
            warming_up=warming,
            desired_curvature=-action.desiredCurvature,
            desired_accel=action.desiredAcceleration,
            should_stop=action.shouldStop,
            desired_lat_accel=-a_lat_op,
            desired_curvature_raw=-curv_raw_op,
            desired_accel_raw=accel_raw,
            v_ego=v_used,
            v_ego_source=v_src,
            action_t=(lat_t, long_t),
            plan_t=T_IDXS.copy(),
            plan_xyz=plan_xyz,
            plan_xyz_std=plan_std[:, Plan.POSITION].astype(np.float64),
            plan_v=_flip_lr(plan[:, Plan.VELOCITY]),
            plan_a=_flip_lr(plan[:, Plan.ACCELERATION]),
            plan_yaw=-plan[:, Plan.T_FROM_CURRENT_EULER][:, 2].astype(np.float64),
            plan_yaw_rate=-plan[:, Plan.ORIENTATION_RATE][:, 2].astype(np.float64),
            lane_lines=ll_xyz[..., :2],
            lane_lines_z=ll_xyz[..., 2],
            lane_line_probs=net["lane_lines_prob"][0, 1::2].astype(np.float64),
            lane_line_stds=net["lane_lines_stds"][0, :, 0, 0].astype(np.float64),
            road_edges=re_xyz[..., :2],
            road_edges_z=re_xyz[..., 2],
            road_edge_stds=net["road_edges_stds"][0, :, 0, 0].astype(np.float64),
            leads=leads,
            pose_v=_flip_lr(pose[:3]),
            pose_w=_flip_lr(pose[3:]),
            pose_v_std=pose_std[:3].astype(np.float64),
            pose_w_std=pose_std[3:].astype(np.float64),
            model_height_m=float(net["road_transform"][0, 2]),
            confidence=0.0 if warming else confidence_from_score(score),
            confidence_class=conf,
            confidence_score=score,
            engaged_prob=float(meta[Meta.ENGAGED][0]),
            disengage_probs=np.asarray(any_dis, dtype=np.float64),
            hard_brake_predicted=hard_brake,
            desire_state=net["desire_state"][0].astype(np.float64),
            calib_obs_rpy_deg=calib_obs,
            preprocess_ms=0.0,
            inference_ms=0.0,
            total_ms=0.0,
            dt_s=dt_s,
        )

    def _calib_observation(self, pose: np.ndarray, pose_std: np.ndarray) -> np.ndarray | None:
        """calibrationd.handle_cam_odom: when straight and fast enough, derive a new rpyCalib (degrees) from the camera's direction of motion."""
        trans, rot = pose[:3], pose[3:]
        if not (trans[0] > CALIB_MIN_SPEED and abs(rot[2]) < CALIB_MAX_YAW_RATE):
            return None
        if math.atan2(float(pose_std[1]), float(trans[0])) >= CALIB_MAX_VEL_ANGLE_STD:
            return None
        observed = np.array([0.0, -math.atan2(trans[2], trans[0]), math.atan2(trans[1], trans[0])])
        new_rpy = euler_from_rot(rot_from_euler(self.cam.rpy_rad).dot(rot_from_euler(observed)))
        return np.degrees(new_rpy)

    # ------------------------------------------------------------------
    def project_to_image(self, points_xyz: np.ndarray, width: int | None = None, height: int | None = None) -> np.ndarray:
        """Project ego points (..., 3) -> source image pixels (..., 2) (output resolution selectable); NaN behind the camera."""
        cam = self.cam if width is None or height is None else self.cam.scaled(width, height)
        return project_ego(cam, points_xyz)

    def draw(self, img_bgr: np.ndarray, result: OPResult, **kw: Any) -> np.ndarray:
        """comma-style overlay (drawn in place on img_bgr and returned); any resolution works. See op_draw.draw_overlay."""
        from .op_draw import draw_overlay

        return draw_overlay(img_bgr, result, self.cam, **kw)


def model_sha256(path: Path) -> str:
    """Model file sha256: the .json sidecar written by the fetch tool wins (if the size matches); otherwise computed (70 MB takes about 0.1 s)."""
    side = path.with_suffix(".json")
    try:
        meta = json.loads(side.read_text())
        if meta.get("size") == path.stat().st_size and len(meta.get("sha256", "")) == 64:
            return str(meta["sha256"])
    except (OSError, ValueError):
        pass
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_camera(
    width: int,
    height: int,
    hfov_deg: float = 70.0,
    height_m: float = HEIGHT_INIT_M,
    pitch_deg: float = 0.0,
    yaw_deg: float = 0.0,
    roll_deg: float = 0.0,
    **kw: Any,
) -> CameraModel:
    """Convenience: resolution + horizontal FOV + mounting height / angles -> CameraModel (square pixels, principal point at the center).

    pitch_deg + = looking down, yaw_deg + = camera turned left; see the notes at the top of op_geometry.
    """
    return CameraModel.from_hfov(width, height, hfov_deg, height_m=height_m, pitch_deg=pitch_deg,
                                 yaw_deg=yaw_deg, roll_deg=roll_deg, **kw)


def confidence_from_score(score: float) -> float:
    """openpilot confidence score (a combination of disengage probabilities, lower is better) -> 0..1.

    Piecewise linear and monotonic: 0 -> 1.0, RYG_GREEN(0.01165) -> 0.7, RYG_YELLOW(0.06157) -> 0.3, >= 0.25 -> 0.
    Note this score is the probability that "the model predicts a human takeover (gas / brake / steering)", which is often red even while a human is driving;
    it is not a reliable "picture outside the training distribution" detector.
    """
    if not math.isfinite(score):
        return 0.0
    return float(np.interp(score, [0.0, ModelConstants.RYG_GREEN, ModelConstants.RYG_YELLOW, 0.25], [1.0, 0.7, 0.3, 0.0]))
