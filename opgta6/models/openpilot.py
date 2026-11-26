"""openpilot 目前的裝置端駕駛模型（driving_supercombo.onnx）在任意畫面上執行。

    from c4g.models.openpilot import OpenpilotDriver, CameraModel
    cam = CameraModel.from_hfov(1920, 1080, hfov_deg=70, height_m=1.3, pitch_deg=2)
    drv = OpenpilotDriver("models/openpilot/driving_supercombo.onnx", cam, backend="ort-cpu")
    res = drv.step(frame)            # 每 50 ms（20 Hz）一張
    drv.draw(img_bgr, res)           # comma 風格疊圖（任何解析度）

與 openpilot modeld（b1a6620）一致的地方
----------------------------------------
- 兩個視角都從同一張影格裁切（沒有廣角鏡頭時 modeld 的作法）：narrow = medmodel（f 910，
  約 31° HFOV）、wide = sbigmodel（f 455，約 59° HFOV），warp 與 YUV420 6 通道排列與
  tinygrad compile_warp.py 逐位元相同（op_geometry.FramePacker）。
- 遞迴狀態：模型的輸入中凡是有對應 next_* 輸出的（state_img_q、state_desire_q、
  state_feat_q）每步回填；reset() 歸零（同 modeld warmup 之後）。
  影像佇列是 5 格 FIFO，模型取 [t-4, t] 兩張（20 Hz 下相隔 0.2 s）——這就是「兩張疊圖」，
  所以呼叫頻率一定要是 20 Hz，否則模型對速度的感知會跟著縮放。
- desire 只在上升緣送一次脈衝；預設 none（全 0）。traffic_convention 預設右駕道路 [1, 0]。
- action_t = [lat_delay + DT_MDL + DT_MDL/2, long_delay + 0.3 + DT_MDL + DT_MDL/2]（modeld 的公式），
  這裡把 lat_delay + DT_MDL 合成「從擷取到遊戲反應的總延遲」latency_s。
- desired_curvature = action[0] / max(2.5, v)²、desired_accel 0.3 s 一階平滑、should_stop、
  低速（< 0.3 m/s）保持上一筆曲率（get_action_from_model）；信心 green/yellow/red 與
  hardBrakePredicted 同 fill_model_msg。

座標慣例轉換（openpilot calib：x 前 y 右 z 下 → 專案 ego：x 前 y 左 z 上，原點在相機正下方路面）
------------------------------------------------------------------------------------------
- 曲率、側向加速度、偏航角與偏航率：openpilot 右轉為正 → 這裡左轉為正（取負號）。
  依據：controlsd 的 curvature = -VM.calc_curvature(steeringAngleDeg)（方向盤角左正），
  paramsd 的道路偏航率 = -angular_velocity.z；實測 rlog 中 desiredCurvature 與方向盤角相關 -0.91。
- 位置：y → -y；z → height_m - z（車道線、路緣在路面上，z≈0）。路徑（plan）是相機的軌跡，
  換成相機正下方路面點的軌跡：z → -z（平路 z≈0）。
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

# log.capnp Desire 的順序
DESIRES = ("none", "turnLeft", "turnRight", "laneChangeLeft", "laneChangeRight", "keepLeft", "keepRight")

T_IDXS = np.array(ModelConstants.T_IDXS, dtype=np.float32)
X_IDXS = np.array(ModelConstants.X_IDXS, dtype=np.float32)
LEAD_T_IDXS = np.array(ModelConstants.LEAD_T_IDXS, dtype=np.float32)

# 影像佇列 5 格、模型取 [t-4, t]：reset 後前 4 步沒有真正的 t-4 影格
WARMUP_STEPS = 4

# calibrationd 的「直線且夠快」條件（用來估計 pitch / yaw 殘差）
CALIB_MIN_SPEED = 15 * 0.44704  # 15 mph
CALIB_MAX_YAW_RATE = math.radians(2.0)
CALIB_MAX_VEL_ANGLE_STD = math.radians(0.25)


@dataclass
class OPLead:
    """一個前車假設（modelV2.leadsV3[i]），已轉成 ego 座標（y 左正）。"""

    prob: float  # 這個假設成立的機率
    prob_time_s: float  # 0 / 2 / 4：「t 秒後前方有車」的假設
    t: np.ndarray  # (6,) 秒，LEAD_T_IDXS
    x: np.ndarray  # (6,) 前方距離 m（相機為原點）
    y: np.ndarray  # (6,) 橫向 m，左正
    v: np.ndarray  # (6,) 前車速度 m/s（絕對速度，不是相對速度）
    a: np.ndarray  # (6,) 前車加速度 m/s²
    x_std: np.ndarray
    y_std: np.ndarray
    v_std: np.ndarray
    a_std: np.ndarray


@dataclass
class OPResult:
    """一步推論的結果；幾何量都在專案 ego 座標（x 前、y 左、z 上，原點在相機正下方路面）。"""

    t_capture_ns: int
    frame_seq: int
    step: int  # reset() 後第幾步（從 0 開始）
    valid: bool  # 輸出都是有限值且已暖機（下游只該用 valid 的結果）
    warming_up: bool  # 前 WARMUP_STEPS（4）步還沒有真正的 t-4 影格，輸出不可信
    # ---- 控制（左轉為正）----
    desired_curvature: float  # 1/m
    desired_accel: float  # m/s²（openpilot 0.3 s 平滑後）
    should_stop: bool
    desired_lat_accel: float  # action[0]：期望側向加速度 m/s²，左正
    desired_curvature_raw: float  # 未經低速保持
    desired_accel_raw: float  # 未平滑
    v_ego: float  # 換算曲率用的車速 m/s
    v_ego_source: str  # "given" | "pose" | "plan"
    action_t: tuple[float, float]  # 實際送進模型的 (lat, long) 秒
    # ---- 路徑（33 點，T_IDXS = 10·(i/32)² 秒）----
    plan_t: np.ndarray  # (33,)
    plan_xyz: np.ndarray  # (33, 3) m
    plan_xyz_std: np.ndarray  # (33, 3)
    plan_v: np.ndarray  # (33, 3) m/s
    plan_a: np.ndarray  # (33, 3) m/s²
    plan_yaw: np.ndarray  # (33,) rad，左正
    plan_yaw_rate: np.ndarray  # (33,) rad/s，左正
    # ---- 車道線與路緣（X_IDXS = 192·(i/32)² 公尺）----
    lane_lines: np.ndarray  # (4, 33, 2) [x, y]；0 最左 → 3 最右（1、2 是自車道左右線）
    lane_lines_z: np.ndarray  # (4, 33)
    lane_line_probs: np.ndarray  # (4,)
    lane_line_stds: np.ndarray  # (4,) 近處 y 的標準差
    road_edges: np.ndarray  # (2, 33, 2) [x, y]；0 左、1 右
    road_edges_z: np.ndarray  # (2, 33)
    road_edge_stds: np.ndarray  # (2,)
    # ---- 前車 ----
    leads: list[OPLead]
    # ---- 自車運動（視覺里程計，cameraOdometry）----
    pose_v: np.ndarray  # (3,) m/s：x 前、y 左、z 上
    pose_w: np.ndarray  # (3,) rad/s：滾轉、俯仰、偏航率（偏航左正）
    pose_v_std: np.ndarray
    pose_w_std: np.ndarray
    model_height_m: float  # 模型估的相機離地高度（road_transform z；calibrationd 用它）
    # ---- 信心 / 不確定度 ----
    confidence: float  # 0..1，由 openpilot 信心分數單調換算：green ≥ 0.7 > yellow ≥ 0.3 > red（暖機中 0）
    confidence_class: str  # "green" | "yellow" | "red"（openpilot modelV2.confidence）
    confidence_score: float  # openpilot 原始分數，越大越不確定（< 0.01165 green，< 0.06157 yellow）
    engaged_prob: float
    disengage_probs: np.ndarray  # (5,) 2/4/6/8/10 s 內任何接管（油門/煞車/方向盤）的機率
    hard_brake_predicted: bool
    desire_state: np.ndarray  # (8,)
    calib_obs_rpy_deg: np.ndarray | None  # 直線且夠快時，依位姿算出的建議 rpyCalib（度）
    # ---- 時間 ----
    preprocess_ms: float
    inference_ms: float
    total_ms: float
    dt_s: float | None  # 與上一步的時間差（t_ns）
    raw: dict[str, np.ndarray] | None = field(default=None, repr=False)  # keep_raw=True 時：openpilot 慣例的解析結果

    @property
    def plan_xy(self) -> np.ndarray:
        """(33, 2) 路徑的 [x, y]（ego，y 左正）。"""
        return self.plan_xyz[:, :2]

    @property
    def lead(self) -> OPLead | None:
        """t=0 的前車（機率 > 0.5 才算）。"""
        ld = self.leads[0] if self.leads else None
        return ld if ld is not None and ld.prob > 0.5 else None

    @property
    def lane_center_y(self) -> float | None:
        """自車道中心在 x≈0 的橫向位置（左正）；兩條線機率都 > 0.3 才算。"""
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
        idx = int(np.searchsorted(self.plan_t, 1.0))  # 1 秒後的航向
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
    """openpilot (x, y右, z下) 的向量 → ego (x, y左, z上)：diag(1, -1, -1)（繞 x 軸 180°）。"""
    out = np.array(a, dtype=np.float64, copy=True)
    out[..., 1] *= -1
    out[..., 2] *= -1
    return out


class OpenpilotDriver:
    """openpilot 駕駛模型的單機執行器（不需要 openpilot 本體）。"""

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
        model_path：driving_supercombo.onnx（預設 models/openpilot/，用 tools/fetch_openpilot_model.py 下載）。
        cam：來源相機；None 時用 1920×1080、HFOV 70° 的預設。
        backend："ort-cpu" | "ort-coreml" | "tinygrad"（見 op_backends.py）。
        latency_s：從畫面擷取到遊戲反應方向的總延遲（秒）→ action_t[0] = latency_s + DT_MDL/2。
            openpilot 實車約 0.15–0.65 s（lagd 的範圍），模型只在這附近訓練過。
        long_latency_s：縱向（油門 / 煞車）總延遲，預設同 latency_s → action_t[1] = long + 0.3 + DT_MDL/2。
        v_ego_source：沒給 v_ego 時用哪個模型估計值換算曲率："pose"（視覺里程計）或 "plan"（路徑 t=0 速度）。
        reset_gap_s：與上一步的時間差超過這個值（或時間倒退）就自動 reset()。
        runner：直接給一個已建立的推論後端（測試用假後端、或多個 driver 共用一個 session）。
        """
        self.model_path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
        self.cam = cam if cam is not None else CameraModel.from_hfov(1920, 1080, 70.0)
        if v_ego_source not in ("pose", "plan"):
            raise ValueError("v_ego_source 只能是 'pose' 或 'plan'")
        self.backend = backend
        if runner is None:
            if not self.model_path.is_file():
                raise FileNotFoundError(f"{self.model_path} 不存在；先跑 uv run tools/fetch_openpilot_model.py")
            opts = dict(backend_options or {})
            if backend == "ort-coreml" and "coreml_cache_dir" not in opts:
                # 編譯好的 CoreML 模型快取（第一次 7–13 s → 之後 0.2 s）；目錄帶模型 sha256，換模型不會用到舊快取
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
            raise RuntimeError(f"模型輸入不符（缺 {missing}）；這個版本支援 openpilot b1a6620 的 supercombo")
        self.parser = Parser()
        self.vhood = vhood  # 追尾鏡頭 → 虛擬車頭鏡頭（op_geometry.VirtualHood）；輸出座標原點改在虛擬鏡頭
        self.packer = FramePacker(self.cam, vhood)
        self.right_hand_traffic = right_hand_traffic
        self.v_ego_source = v_ego_source
        self.reset_gap_s = reset_gap_s
        self.keep_raw = keep_raw
        self.desire = 0  # DESIRES 的索引；0 = none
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
        """modeld：lat_action_t = lat_delay + frame_delay + action_delay；frame_delay = DT_MDL、
        action_delay = DT_MDL/2。這裡 latency_s = lat_delay + frame_delay（擷取 → 反應）。"""
        long_latency_s = latency_s if long_latency_s is None else long_latency_s
        self.latency_s, self.long_latency_s = float(latency_s), float(long_latency_s)
        lat_t = self.latency_s + DT_MDL / 2
        long_t = self.long_latency_s + LONG_SMOOTH_SECONDS + DT_MDL / 2
        self.action_t = np.array([[lat_t, long_t]], dtype=np.float32)

    def set_camera(self, cam: CameraModel) -> None:
        """換相機幾何（例如調 FOV / pitch 時）；不清除遞迴狀態。"""
        self.cam = cam
        self.packer = FramePacker(cam, self.vhood)

    def warmup(self, steps: int = 3) -> float:
        """先用全黑畫面跑幾步再 reset()（tinygrad 第一、二步要編譯 / 擷取 JIT，CoreML 第一步要編譯）。

        回傳花費秒數。即時迴圈開始前呼叫，避免頭幾張影格卡住。
        """
        t0 = time.perf_counter()
        black = np.zeros((self.cam.height // 2 * 2, self.cam.width // 2 * 2, 3), np.uint8)
        for i in range(steps):
            self.step(black, t_ns=(i + 1) * int(DT_MDL * 1e9))
        self.reset()
        return time.perf_counter() - t0

    def reset(self) -> None:
        """清空遞迴狀態（影像 / desire / 特徵佇列）、上一筆 action 與信心緩衝。"""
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
        # modeld：模型自己決定動作何時結束，desire 只在上升緣送脈衝；none（索引 0）永遠是 0
        desire_pulse[0] = 0
        desire = np.where(desire_pulse - self.prev_desire > 0.99, desire_pulse, 0).astype(np.float32)
        self.prev_desire[:] = desire_pulse
        traffic = np.zeros((1, 2), dtype=np.float32)
        traffic[0, 0 if self.right_hand_traffic else 1] = 1.0  # modeld：traffic_convention[int(is_rhd)] = 1
        feeds = {"new_img": new_img, "desire": desire.reshape(self.input_specs["desire"][0]),
                 "traffic_convention": traffic, "action_t": self.action_t}
        feeds.update(self.state)
        return feeds

    def step(self, frame: Any, v_ego: float | None = None, t_ns: int | None = None) -> OPResult:
        """跑一步（應以 20 Hz 呼叫）。frame：c4g.types.Frame（NV12/BGR24）或 BGR ndarray。

        v_ego：已知車速 m/s（遊戲沒有就給 None，改用模型自己的估計）。
        t_ns：這張影格的時間戳（預設 frame.t_capture_ns），用來偵測掉格 / 時間倒退。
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

        flat = np.array(outs["outputs"][0], dtype=np.float32)  # 新陣列：parser 的 softmax 會原地改寫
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

    process = step  # ARCHITECTURE.md：感知模組統一提供 process()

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
            # 前 4 步影像佇列裡的 t-4 還是 0，輸出（尤其自估車速）是垃圾：
            # 不讓它進 0.3 s 加速度平滑與信心緩衝（openpilot 有真車速所以不需要這一步）
            hard_brake, conf, score = False, "red", float("nan")
        else:
            self.prev_action = action
            hard_brake, conf, score = update_meta(net, self.publish_state, self.step_count - WARMUP_STEPS)

        # 車道線 / 路緣：(n, 33, [y, z]) at X_IDXS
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
        plan_xyz = _flip_lr(plan[:, Plan.POSITION])  # 相機軌跡；換成路面點後 z 不需再加高度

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
        """calibrationd.handle_cam_odom：直線且夠快時，由相機移動方向推出新的 rpyCalib（度）。"""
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
        """ego 座標點 (..., 3) → 來源影像像素 (..., 2)（可指定輸出解析度）；相機後方為 NaN。"""
        cam = self.cam if width is None or height is None else self.cam.scaled(width, height)
        return project_ego(cam, points_xyz)

    def draw(self, img_bgr: np.ndarray, result: OPResult, **kw: Any) -> np.ndarray:
        """comma 風格疊圖（就地畫在 img_bgr 上並回傳）；任何解析度都可以。見 op_draw.draw_overlay。"""
        from .op_draw import draw_overlay

        return draw_overlay(img_bgr, result, self.cam, **kw)


def model_sha256(path: Path) -> str:
    """模型檔 sha256：fetch 工具寫的 .json 旁注（大小相符時）優先，否則現算（70 MB 約 0.1 s）。"""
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
    """方便函式：解析度 + 水平 FOV + 安裝高度 / 角度 → CameraModel（方形像素、主點在中心）。

    pitch_deg + = 往下看（俯角）、yaw_deg + = 鏡頭往左；見 op_geometry 開頭的說明。
    """
    return CameraModel.from_hfov(width, height, hfov_deg, height_m=height_m, pitch_deg=pitch_deg,
                                 yaw_deg=yaw_deg, roll_deg=roll_deg, **kw)


def confidence_from_score(score: float) -> float:
    """openpilot 信心分數（disengage 機率組合，越小越好）→ 0..1。

    分段線性、單調：0 → 1.0、RYG_GREEN(0.01165) → 0.7、RYG_YELLOW(0.06157) → 0.3、≥ 0.25 → 0。
    注意這個分數是「模型預測人會接管（油門 / 煞車 / 方向盤）」的機率，人在開的時候本來就常是紅色；
    它不是可靠的「畫面超出訓練分布」偵測器。
    """
    if not math.isfinite(score):
        return 0.0
    return float(np.interp(score, [0.0, ModelConstants.RYG_GREEN, ModelConstants.RYG_YELLOW, 0.25], [1.0, 0.7, 0.3, 0.0]))
