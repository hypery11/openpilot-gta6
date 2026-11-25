#!/usr/bin/env python3
"""GTA6 ⇄ openpilot 轉接器（在 openpilot 的 venv 裡跑；openpilot 先用 opbridge/launch_op.sh 啟動）。

照 openpilot/tools/sim/bridge/common.py 的結構，只把「模擬器」換成 GTA6：
  攝影機執行緒 20 Hz：rpbridge 共享記憶體（或錄影）→ 1928×1208 NV12 → VisionIPC；同一張畫面跑光流 → 車速、偏航率
  車輛執行緒 100 Hz：openpilot 的 SimulatedCar（Civic 2022 CAN、pandaStates）
  主迴圈 100 Hz：openpilot 的 SimulatedSensors（IMU、GPS、駕駛監控）、自動接合、巡航速度、
                 carControl.actuators（curvature、accel）→ 左搖桿與 R2／L2（--drive 才送）
用法（opbridge/run.sh 會設好 venv 與 PYTHONPATH）：
  opbridge/run.sh --replay logs/drive_xxx     開環：錄影 → openpilot，只記錄輸出
  opbridge/run.sh --live                      開環：即時畫面，不送手把
  opbridge/run.sh --live --drive              閉環：openpilot 開車
"""

from __future__ import annotations

import argparse
import json
import math
import queue
from collections import deque
import signal
import sys
import threading
import time
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from opendbc.car.honda.interface import CarInterface  # noqa: E402
from opendbc.car.honda.values import CruiseButtons  # noqa: E402
from opendbc.car.vehicle_model import VehicleModel  # noqa: E402
from openpilot.cereal import messaging  # noqa: E402
from openpilot.common.realtime import Ratekeeper  # noqa: E402
from openpilot.common.transformations.orientation import rot_from_euler  # noqa: E402
from openpilot.tools.sim.bridge.common import rk_loop  # noqa: E402
from openpilot.tools.sim.lib.common import SimulatorState, vec3  # noqa: E402
from openpilot.tools.sim.lib.simulated_car import SimulatedCar  # noqa: E402
from openpilot.tools.sim.lib.simulated_sensors import SimulatedSensors  # noqa: E402

from opgta6.app.config import load_config  # noqa: E402
from opgta6.control.recovery import StuckRecovery  # noqa: E402
from opgta6.protocol import Pad  # noqa: E402
from opgta6.vision.camera_model import CameraModel  # noqa: E402
from opgta6.vision.flow import FlowSpeedEstimator  # noqa: E402
from opbridge.actuators import ActuatorConfig, ActuatorMapper, SpeedTracker, yaw_to_steering_deg  # noqa: E402
from opbridge import profiles  # noqa: E402
from opbridge.aeb import Aeb, ParkedObstacleHandoff  # noqa: E402
from opbridge.autopitch import AutoPitch  # noqa: E402
from opbridge.egocar import EgoCarFinder  # noqa: E402
from opbridge.engage import BUTTONS as ARM_BUTTONS, EngageSwitch  # noqa: E402
from opbridge.hud import ADVISOR_PORT, HudSender, ViewSender  # noqa: E402
from opbridge.leadveto import LeadVeto, write_veto  # noqa: E402
from opbridge.routeodo import SpeedScaleCalibrator, load_scale  # noqa: E402
from opbridge.settings import DEFAULT_FILES, Settings, SettingsError  # noqa: E402
from opbridge.turnassist import (KeepAssist, RouteFollower, TurnAssist, corner_ahead,  # noqa: E402
                                 )
from opbridge.frames import ChaseCam, FramePacker, VirtualCamera  # noqa: E402
from opbridge.steerid import GainAdapter, SteerId  # noqa: E402
from opbridge.wrongway import WrongWay, left_line_is_yellow  # noqa: E402
from opbridge.state import (MotionEstimator, SpeedCrossCheck, gyro_from_camodo, imu_sensor_vectors,  # noqa: E402
                            rot_pitch)
from opbridge.cli import build_parser  # noqa: E402
from opbridge.cruise import CruiseSetter  # noqa: E402
from opbridge.sources import LiveFrames, ReplayFrames  # noqa: E402
from opbridge.loop.calib import CalibMixin  # noqa: E402
from opbridge.loop.camera import CameraMixin  # noqa: E402
from opbridge.loop.drive import DriveMixin  # noqa: E402
from opbridge.loop.gates import GatesMixin  # noqa: E402
from opbridge.loop.nav import NavMixin  # noqa: E402
from opbridge.loop.recorder import RecorderMixin  # noqa: E402
from opbridge.loop.stuck import StuckMixin  # noqa: E402
from opbridge.loop.vision import VisionMixin  # noqa: E402


# --------------------------------------------------------------------------- 畫面來源


# --------------------------------------------------------------------------- 巡航速度按鈕


# --------------------------------------------------------------------------- 轉接器本體
class GTA6Bridge(CameraMixin, VisionMixin, NavMixin, CalibMixin, GatesMixin, StuckMixin,
                 DriveMixin, RecorderMixin):
    def __init__(self, args: argparse.Namespace, settings: Settings | None = None) -> None:
        # 所有元件的參數（configs/opbridge*.toml、--set；熱重載見 opbridge/settings.py）
        self.settings = S = settings if settings is not None else Settings()
        self.sup = S["supervisor"]  # 決策時機（opbridge/supervisor.py；可熱重載）
        self.args = args
        self.exit = threading.Event()
        self.lock = threading.Lock()
        # profile：openpilot 在跑哪一個（launch_op.sh 寫的狀態檔），run.py 必須用同一個（相機幾何、校正俯角一致）
        st = profiles.running()
        if st is None:
            raise SystemExit("[opbridge] openpilot is not running: start it with OPGTA6_PROFILE=<profile> opbridge/launch_op.sh "
                             f"(profiles: {', '.join(profiles.PROFILES)})")
        name = args.profile or st["profile"]
        if name != st["profile"]:
            raise SystemExit(f"[opbridge] openpilot runs profile '{st['profile']}' but this run wants '{name}': "
                             f"restart openpilot with OPGTA6_PROFILE={name} opbridge/launch_op.sh")
        self.profile = profiles.get(name)
        args.profile = name
        args.op_model = st.get("model", "small")  # launch_op.sh 的 OPGTA6_MODEL（記在 args.json，A/B 用）
        print(f"[opbridge] openpilot driving model: {args.op_model}", flush=True)
        op_env = self.profile.op_env()
        if st.get("env") != op_env:
            raise SystemExit(f"[opbridge] openpilot was started with {st.get('env')} but profile '{name}' now gives {op_env}: "
                             "restart openpilot (opbridge/launch_op.sh) after changing configs/profiles")
        if args.pitch_deg is None:
            args.pitch_deg = float(op_env["OPGTA6_PITCH_DEG"])
        if self.profile.sim:
            args.shm = args.shm or profiles.SIM_SHM
            args.cmd_port = args.cmd_port or profiles.SIM_CMD_PORT
            args.gt_port = args.gt_port or profiles.SIM_GT_PORT
        elif args.shm or args.gt_port:
            raise SystemExit(f"[opbridge] --shm/--gt-port are for simulator profiles; '{name}' is a live profile")
        self.pitch = math.radians(args.pitch_deg)
        if not np.allclose(rot_from_euler([0.0, self.pitch, 0.0]), rot_pitch(self.pitch)):
            raise SystemExit("[opbridge] rotation convention mismatch with openpilot (rot_from_euler)")

        cfg = load_config([ROOT / c for c in (args.config or list(self.profile.configs))])
        pc = cfg.perception
        global EGO_X_M
        EGO_X_M = self.profile.ego_x_m()  # 車身中心在模型座標的 x：追尾鏡頭 +9.6（GTA）、虛擬相機 −1.0
        if args.src_pitch is None and self.profile.vcam is not None:
            args.src_pitch = self.profile.src_pitch_deg  # profile 的起始俯角（gta-vcam：6.5°）
        if args.src_pitch is not None:  # 追尾鏡頭的起始俯角（虛擬相機＋光流測速）；之後仍由線上校正修
            pc.cam_pitch_deg = float(args.src_pitch)
        self.cam = CameraModel(width=1920, height=1080, hfov_deg=pc.cam_hfov_deg, cam_height_m=pc.cam_height_m,
                               pitch_deg=pc.cam_pitch_deg, x_m=pc.cam_x_m)
        self.flow = FlowSpeedEstimator(cam=self.cam)
        # 車速變化率上限 5 m/s²（openpilot 最多要 −3.5～+2）：光流跳一下就會變成假的大加速度，
        # 被 excessiveActuation（> 4 或 < −7 m/s² 持續 0.25 s）抓到會鎖死整個 session
        self.motion = MotionEstimator(median_n=pc.speed_median_n, max_accel=min(5.0, pc.speed_max_accel))
        self.motion_wall_t = 0.0
        self.speed_scale = pc.speed_scale
        # 車速比例線上校正：小地圖的導航剩餘距離當里程表（opbridge/routeodo.py）；上一趟學到的值當起點
        self.odo_q: queue.Queue | None = None
        self.calib: SpeedScaleCalibrator | None = None
        if args.speed_calib == "on" and not args.replay and self.profile.vcam is not None:
            self.speed_scale = load_scale(pc.speed_scale, self.profile.name)
            self.calib = SpeedScaleCalibrator(self.speed_scale, S["route_calib"])
            print(f"[opbridge] speed scale {self.speed_scale:.3f} (learning from the GPS route distance)", flush=True)
        # 導航轉彎（opbridge/turnassist.py）：讀遊戲 GPS 的轉彎指示 → 減速 → 打方向燈 → openpilot 的轉彎意圖
        self.turn = TurnAssist(S["turn"]) if args.turn_assist == "on" else None
        self.keep = KeepAssist(S["keep"]) if args.turn_assist == "on" else None  # 「靠左／靠右行駛」→ openpilot 換車道
        self.turn_instr: tuple | None = None  # (時間, TurnInstr | None)
        self.route_cue: tuple | None = None  # (時間, 小地圖導航線 {dir, to, off} | None)
        self.route_xy: tuple | None = None  # (時間, 導航線「車頭座標」(N, 2) 公尺 | None)：循線（pure pursuit）用
        # 小地圖跟著鏡頭轉、不是跟著車頭（轉彎時鏡頭落後 15–20°）→ 用小地圖上玩家箭頭的角度把路線轉回車頭座標
        self.arrow: tuple | None = None  # (時間, 箭頭角 度 | None)：車頭相對鏡頭，右正
        self.arrow_deg = 0.0  # 最近一次讀到的箭頭角（偶爾讀不到時沿用）
        self.arrow_pending: float | None = None  # 跳太多的讀數：等下一筆確認
        self.cam_bad_since: float | None = None
        self.line_samples: deque = deque(maxlen=40)  # (時間, 導航線在車旁的橫向位置 m)：openpilot 保持車道時量
        self.line_y = 0.0  # 循線用：導航線相對自己車道的橫向位置（開始循線時凍結）
        self.lane_hold = False
        self.odo_n = 0
        self.follow_lost_t: float | None = None
        self.aeb_block_t: float | None = None
        self.parked_ho = ParkedObstacleHandoff()  # 被停著的障礙物擋住太久 → 交給循線（opbridge/aeb.py）
        self.traffic_t = -1e9  # 最後一次在追尾鏡頭裡看到近處有別的車（K 字迴轉前要確認旁邊沒車）
        self.engaged_t = -1e9  # 最後一次 openpilot 在開（last_active_t 開跑時就設成現在，不能拿來判斷）
        self.fwd_until = -1e9  # 路線在車後、但在車流裡：到這個時間之前往前直走，不掉頭
        self.cam_reset_t = -1e9
        # 假前車過濾（opbridge/leadveto.py + patches/0007）：YOLO 沒確認的接縫區前車 → openpilot 忽略
        self.lead_veto = LeadVeto(S["lead_veto"]) if args.lead_veto == "on" else None
        self.veto_x = 0.0
        self.veto_write_t = -1e9
        self.stop_until = -1e9  # 開著時因為看不到車道／鏡頭跑掉而解除：這之前煞停（不讓車滑行）
        self.stop_steer = 0.0  # 煞停時的方向（解除前最後的方向，慢慢回正）
        self.path_curv = 0.0  # 目前的路徑曲率（1/m，右正）：AEB 走廊沿著它彎
        self.op_was_active = False
        self.on_foot = False
        self.bike_t = -1e9  # 最後一次看到玩家騎在機車／腳踏車上
        self.foot_since: float | None = None
        self.veh_since: float | None = None  # 步行中連續看到自己的車從什麼時候開始
        self.last_active_t = time.monotonic()  # 最後一次接合（--exit-on-foot-s 用）
        self.exit_code = 0  # 3 = --exit-on-foot-s 提早結束；5 = --exit-on-wanted-s（被通緝）
        self.wanted_check_t = -1e9
        self.wanted_since: float | None = None  # HUD 上有通緝星星／紅色圖示從何時開始
        self.crawl_wait: float | None = None
        self.nav_minimap = None
        self.nav_route = None
        if self.turn is not None:
            from opgta6.vision.minimap import MinimapConfig, MinimapRoute  # noqa: PLC0415

            self.nav_minimap = MinimapConfig.load(ROOT / "configs/minimap_gta6.json")
            self.nav_route = MinimapRoute(self.nav_minimap)
        if self.calib is not None or self.turn is not None:
            self.odo_q = queue.Queue(maxsize=1)  # 導航 OCR 執行緒（2 Hz）
        self.mapper = ActuatorMapper(ActuatorConfig(lateral=cfg.lateral, stick_max=cfg.lateral.stick_max,
                                                    pedals=S["pedals"]))
        S.pin("pedals.throttle_max", args.throttle_max, "--throttle-max / [run] throttle_max")
        self.mapper.cfg.lat_min_speed = args.lat_min_speed
        # 轉接層自己循導航線開（路口轉彎、轉完到看得到車道之前、停在看不到車道的路口）
        # 搖桿曲線用循線自己的低速實測曲線（車道維持的 steer_curve 是高速量的，低速時會轉過頭、左右擺）
        self.follower = RouteFollower(S["follow"])
        # 這台車的轉向延遲、增益（循線時線上辨識 → 循線的延遲補償與滿舵曲率；換車時重來）
        self.steer_id = SteerId(S["steer_id"])
        self.steer_id_reset = False  # 視覺執行緒發現換了車 → 控制迴圈重置
        # openpilot 接合時的轉向增益線上校正（分車速段；換車時重來）
        self.gain_adapt = GainAdapter(S["gain_adapt"]) if args.lat_gain_adapt == "on" else None
        self.gain_adapt_said: list[float] | None = None
        self.gain_adapt_reset = False
        self.steer_id_said: tuple[float, float] | None = None
        stc = S["speed"]
        if args.speed_gains:  # A/B：--speed-gains KP KI BAND（也可以用 --set speed.kp=…）
            for k, v in zip(("kp", "ki", "ref_band"), args.speed_gains):
                S.pin(f"speed.{k}", v, "--speed-gains")
        self.speed_tracker = SpeedTracker(stc, throttle_max=args.throttle_max)
        self.v_tgt = 0.0
        # 卡住脫困（目標第二部分）：openpilot 要加速但車不動 → 解除 openpilot → 按住 R3 倒車（反打）→ 往前繞 → 重新接合
        # opgta6 設定檔的 [recovery]（configs/default.toml）是這一段的基準，再疊上 configs/opbridge*.toml
        S.rebase("recovery", cfg.recovery, "opgta6 configs [recovery]")
        if not args.recovery:
            S.pin("recovery.enabled", False, "--no-recovery")
        self.recovery = StuckRecovery(S["recovery"])
        self.rec_phase = ""
        self.gave_up_until = 0.0
        self.v_abs = 0.0

        mask = tuple(args.mask) if args.mask else None
        self.chase = ChaseCam(hfov_deg=pc.cam_hfov_deg, height_m=pc.cam_height_m, pitch_deg=pc.cam_pitch_deg, x_m=pc.cam_x_m)
        self.ego_finder: EgoCarFinder | None = None
        self.ego_hold_until = 0.0
        # 車子自己的 AEB：原始追尾畫面上的 YOLO（約 10 Hz）找前方路徑上的車／人，太近就收油／煞車（opbridge/aeb.py）
        self.aeb = Aeb(S["aeb"]) if args.aeb == "on" else None
        self.hud = HudSender()  # tools/rp_view.py 把 openpilot 的視野與狀態畫回遊戲畫面
        self.hud_advisor = HudSender(ADVISOR_PORT)  # 同一包給外接的顧問程式（選用；同一埠只有一個接收者收得到）
        self.view_tx = ViewSender()  # 以及 openpilot 實際看到的畫面（虛擬相機）縮圖
        self.driving = False  # 現在是不是 opbridge 在踩踏板（用來限制車速估計，見 state.accel_bounds）
        self.vis_q: queue.Queue | None = None  # YOLO 執行緒的輸入（AEB 與自車遮擋共用同一次偵測）
        self.vis_n = 0
        self.vis_failed = False
        self.vis_dets: tuple | None = None  # (時間, [(類別, 信心, 框)], 自己的車框)
        self.bb_dets: tuple | None = None  # (時間, [(類別, 信心, 像素框)], 自車框)：虛擬相機的車輛直立平面用
        if self.profile.vcam is not None:
            if mask:
                raise SystemExit("[opbridge] --mask does not apply to virtual-camera profiles (the ego car is already removed)")
            chase = ChaseCam(hfov_deg=pc.cam_hfov_deg, height_m=pc.cam_height_m, pitch_deg=pc.cam_pitch_deg, x_m=pc.cam_x_m)
            boxes = {"profile": self.profile.ego_boxes, "gta": VirtualCamera.EGO_BOXES, "sim": profiles.SIM_BOXES}[args.ego_boxes]
            vspec = self.profile.vcam
            if args.vcam_height is not None:  # 只換高度：openpilot 的校正（俯角 0、相機位置）不變，不用重啟
                import dataclasses

                vspec = dataclasses.replace(vspec, height_m=args.vcam_height)
            self.packer = VirtualCamera(chase, vspec, ego_boxes=boxes, temporal=not args.no_temporal,
                                        ego_rect=tuple(args.ego_rect) if args.ego_rect else None)
            print(f"[opbridge] profile {name}: virtual camera {vspec} from {chase}; "
                  f"model-input fill {100 * self.packer.fill_frac_model:.0f}%", flush=True)
            # 自車遮擋：每台車在追尾鏡頭裡大小不同 → 往前開時用 YOLO 量自己的車框（背景執行緒），量到就換掉預設盒子
            if args.ego_mask == "auto" and not args.ego_rect:
                self.ego_finder = EgoCarFinder(S["ego_finder"])
                print("[opbridge] ego-car mask: profile boxes until the car is measured (YOLO, while driving forward)",
                      flush=True)
        else:
            self.packer = FramePacker(mask=mask)
            print(f"[opbridge] profile {name}: camera frames as-is", flush=True)
        if self.aeb is not None or self.ego_finder is not None:
            self.vis_q = queue.Queue(maxsize=1)
        # 逆向偵測（黃線在車子右邊 = 開在對向車道）：在 YOLO 執行緒裡每 2 次跑一次（約 5 Hz、6–8 ms）
        self.wrongway = WrongWay(cfg=S["wrong_way"]) if (self.vis_q is not None and args.wrong_way == "on"
                                       and self.profile.vcam is not None) else None
        self.ww_lines: list = []
        self.ww_t = -1e9
        self.ww_on_since: float | None = None  # 逆向判斷成立（過了所有門檻）從何時開始
        self.ww_n = 0
        self.ww_latched = False  # 逆向 → 轉接層沿「黃線往右平移半個車道」開回去，回到正確那側才交還
        self.ww_uturn_said = False  # 已經印過「逆向但路線在後方 → 迴轉」
        self.lane_seen_t = -1e9  # openpilot 最後一次看得到車道線（逆向判斷只在有標線的路上當真）
        self.route_seen_t = -1e9  # 最後一次讀到小地圖導航線（路口等待用）
        self.ww_stuck_t: float | None = None  # 逆向救援中、車子停著不動從什麼時候開始
        self.aeb_brake_t = -1e9  # AEB 最後一次在煞車
        self.rear_aborts_seen = 0  # 已經印過的「後方有障礙、不倒車」次數
        self.noengage_ok_t = -1e9  # 「不能接合、該交給循線」最後一次成立的時間
        self.behind_since: float | None = None  # 循線時路線一直在車後（要迴轉）從何時開始
        self.kturn_ts: list[float] = []  # 最近的 K 字迴轉時間
        self.look_back_t: float | None = None  # 脫困時鏡頭確認轉到車後的時間（小地圖箭頭 > 120°）
        # 路線探測（_route_probe）：看不到導航線時按住 R3 往後看找路線
        self.probe_phase = ""
        self.probe_t = 0.0
        self.probe_last_t = -1e9
        self.probe_starts: list[float] = []
        self.dest_seen_t = -1e9  # 最後一次讀到小地圖上的剩餘距離（= 有設目的地）
        self.real_route_t = -1e9  # 最後一次從小地圖讀到真正的路線（不含往目的地圖釘的短路徑）
        self.t_run0 = time.monotonic()
        self.odo_k = 0
        self.noengage_t: float | None = None  # 停著、因為看不到車道不能接合從什麼時候開始
        self.gate_block_why = ""
        self.gate_block_since = time.monotonic()
        self.ww_mute_until = -1e9  # 救援放棄後暫停逆向判斷到這個時間
        self.stall_t: float | None = None  # openpilot 接合中、停在看不到車道的地方從什麼時候開始
        if self.aeb is not None:
            print("[opbridge] AEB on: YOLO on the chase camera brakes for vehicles/pedestrians in the path", flush=True)
        if args.replay:
            rp = Path(args.replay)
            if not rp.is_absolute() and not rp.exists():
                rp = ROOT / rp
            self.frames = ReplayFrames(rp, args.start_s)
        else:
            self.frames = LiveFrames(args.shm)

        CP = CarInterface.get_non_essential_params("HONDA_CIVIC_2022")
        self.vm = VehicleModel(CP)

        # 上一趟留下的 excessiveActuation 警示會讓 hardwared 不上路（carState 永遠收不到、一直 not ready）。
        # 等同在 openpilot UI 上按「確認」；本趟若再觸發，selfdrived 照樣會解除（安全檢查本身不動）。
        from openpilot.common.params import Params

        pr = Params()
        ea = pr.get("Offroad_ExcessiveActuation")
        if ea is not None:
            extra = ea.get("extra") if isinstance(ea, dict) else ea
            print(f"[opbridge] WARNING: acknowledging latched excessive-actuation alert from last drive ({extra})", flush=True)
            pr.remove("Offroad_ExcessiveActuation")

        self.state = SimulatorState()
        self.car = SimulatedCar()
        self.sensors = SimulatedSensors(dual_camera=False)
        # 新的 VisionIPC 伺服器：要求 openpilot 重跑一次上路流程（hardwared 的 OnroadCycleRequested，下線 1 s），
        # 否則上一次留下的 modeld 還連著已關閉的伺服器、收不到畫面（連續重播 A/B 時實測）
        pr.put_bool("OnroadCycleRequested", True)
        self.sm = messaging.SubMaster(["carState", "modelV2", "radarState", "longitudinalPlan", "onroadEvents",
                                       "controlsState", "lateralDelay", "extrinsicsCalibration", "cameraOdometry"])
        self.co_rot: np.ndarray | None = None  # 模型相機里程計角速度（calib），回送成陀螺儀
        self.co_v: float | None = None  # 模型相機里程計前進速度（m/s）
        self.co_v_t = 0.0
        self.speed_xc = SpeedCrossCheck()
        self.co_t = 0.0
        self.yaw_src = "flow"
        self.vc_vy: tuple[float, float] | None = None  # 虛擬相機補洞用：(車速, 偏航率 左正)
        # 虛擬相機線上俯角校正（模型路面坡度，opbridge/autopitch.py）：只在人在車上、鏡頭在車後時取樣；重新上車就重設
        self.ap = AutoPitch(self.packer.src_pitch_deg, S["autopitch"]) if self.profile.vcam is not None else None
        self.ap_reset_why: str | None = None  # 視覺執行緒要求重設（重新上車）；主迴圈套用（表的重建在主迴圈）
        self.ego_seen_t = -1e9  # YOLO 最後一次在追尾鏡頭正中央看到自己的車
        self.ap_skip_until = 0.0
        self.vyaw = 0.0  # 虛擬相機偏航補償（度，右正）：車頭相對追尾鏡頭（小地圖箭頭，每兩張讀一次、平滑）
        self.ap_res, self.ap_res_t = 0.0, -1e9
        self.flow_pitch_pending: float | None = None
        self.vc_last_t: float | None = None
        self.gate_ok_since: float | None = None
        self.lost_lane_since: float | None = None
        self.lost_lane_latched = False
        # 沒有標線（看不到車道線也看不到路緣）：照 comma／特斯拉的做法繼續跟著模型的路徑開，只是限速（--lost-lane-action limit）
        self.unmarked = False
        self.gas_override = False  # 駕駛只踩油門：rpbridge 疊加在我們的指令上（方向盤仍由 openpilot 控制）
        self.human_torque = 0.0  # 駕駛接手打方向時回報給 openpilot 的扭力（steeringPressed）
        # 路口／路的盡頭：沒有車道線、也沒有導航路線時被模型煞停 → 停住等駕駛（或設 GPS 路線），不自己再往前開。
        # 2026-11-20：T 字路口模型煞到 8 km/h 後放鬆，巡航把車拉過路口撞進對面的樹籬（openpilot 本身沒有導航也不會轉）
        self.e2e_brake_t = -1e9  # 模型最後一次刻意煞車（desiredAcceleration ≤ −0.6）
        self.junction_hold = False
        self.junction_clear_t: float | None = None
        self.obstacle_t = -1e9  # 最近一次前方有車（radar 前車 < 25 m 或 AEB 障礙 < 15 m）：路口停車防護排除排隊／煞停在車後
        self.cruise = CruiseSetter(args.cruise_kph)

        self.sender = None
        if args.drive:
            from opgta6.ipc.udp import CommandSender

            self.sender = CommandSender(port=args.cmd_port, claim="opbridge") if args.cmd_port else CommandSender(claim="opbridge")
        # 「接合開關」（opbridge/engage.py）：--arm gesture 時平常待命，實體手把的 Create 鍵按兩下才開啟
        self.arm_sw: EngageSwitch | None = None
        self.telem = None
        if self.sender is not None:
            # 實體手把狀態（rpbridge 遙測）：接合手勢、以及把駕駛的油門回報給 openpilot（gasPressed）。
            # 2026-11-20：自動模式沒有收遙測，使用者接手全油門時 openpilot 不知道 → excessiveActuation 鎖到重開
            from opgta6.ipc.udp import TelemetryReceiver

            self.telem = TelemetryReceiver(takeover=True).start()
        if args.arm == "gesture" and self.sender is not None:
            S.pin("engage.arm_button", ARM_BUTTONS[args.arm_button], "--arm-button")
            self.arm_sw = EngageSwitch(S["engage"])
            print(f"[opbridge] openpilot standby: double-press {args.arm_button.upper()} on the controller to engage; "
                  "brake / steer or double-press again to disengage; gas alone speeds up (openpilot keeps steering)",
                  flush=True)
        self.guard = ""  # 非空 = 為什麼現在不能開（英文，給 HUD／狀態列）
        self.stats = {"frames": 0, "cam_miss": 0, "letterbox": 0, "flow_ms": 0.0}
        self.frame_id = 0
        self.out = (0.0, 0.0, 0.0)
        self.rec_q: queue.Queue | None = queue.Queue(maxsize=60) if args.record != "off" else None
        # 接手閘門：模型要看得到前方車道（或路緣）且方向和車頭差 < gate_lane_deg；小地圖有路線時也要對齊
        self.engage_block = ""
        self.route_deg: float | None = None
        self.route_t = 0.0
        self.lane_deg: float | None = None
        self.lane_src = "none"
        self.minimap_cfg = None
        if args.engage_gate != "off":
            try:
                sys.path.insert(0, str(ROOT / "tools"))
                from align_camera import route_angle_deg  # noqa: PLC0415
                from opgta6.vision.minimap import MinimapConfig  # noqa: PLC0415

                mp = ROOT / "configs/minimap_gta6.json"
                self.minimap_cfg = MinimapConfig.load(mp) if mp.exists() else None
                self._route_angle = route_angle_deg
            except Exception as e:  # noqa: BLE001
                print(f"[opbridge] minimap route gate unavailable: {e}", flush=True)
        self.rec_thread: threading.Thread | None = None

        ts = time.strftime("%Y%m%d_%H%M%S")
        self.log_dir = ROOT / "logs" / f"opbridge_{ts}"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log = open(self.log_dir / "run.jsonl", "w")  # noqa: SIM115
        # 錄影時也存 HUD 包（模型路徑／車道線／前車／狀態，10 Hz、約 100 MB/h）：tools/make_clip.py 照原樣畫回畫面
        self.hud_log = open(self.log_dir / "hud.jsonl", "w") if args.record != "off" else None  # noqa: SIM115
        (self.log_dir / "args.json").write_text(json.dumps(vars(args), indent=2, default=str))
        # 每個元件實際用的參數＋來源（重現用）；執行中的熱重載另記在 config_changes.jsonl
        (self.log_dir / "config.json").write_text(json.dumps(S.dump(), indent=1, ensure_ascii=False, default=str))


    # ---------------------------------------------------------------- 主迴圈
    def run(self) -> None:
        threads = [
            threading.Thread(target=rk_loop, args=(partial(self.car.update, self.state), 100, self.exit), daemon=True),
            threading.Thread(target=self.camera_loop, daemon=True),
        ]
        if self.rec_q is not None:
            self.rec_thread = threading.Thread(target=self.record_loop, daemon=True)
            self.rec_thread.start()
        if self.args.gt_port:
            threading.Thread(target=self.gt_loop, daemon=True).start()
        if self.vis_q is not None:
            threading.Thread(target=self.vision_loop, daemon=True).start()
        if self.odo_q is not None:
            threading.Thread(target=self.odo_loop, daemon=True).start()
        for t in threads:
            t.start()
        rk = Ratekeeper(100, None)
        toggle = False
        engaged_once = False
        last_print = 0.0
        t_start = time.monotonic()
        while not self.exit.is_set():
            now = time.monotonic()
            st = self.state
            st.cruise_button = 0
            with self.lock:
                m = self.motion.m
                v, a, yaw, h, x, y_ = m.v, m.a, m.yaw_rate, m.heading, m.x, m.y
                fresh = m.valid and (now - self.motion_wall_t) < 1.5  # 光流偶爾失效幾張：沿用上一個值，別馬上解除
            co = self.sm["cameraOdometry"]
            if self.sm.updated["cameraOdometry"] and len(co.rot) == 3:
                self.co_rot, self.co_t = np.array(list(co.rot), dtype=float), now
                if len(co.trans) == 3:
                    self.co_v, self.co_v_t = float(co.trans[0]), now
                    self._autopitch(co, v, yaw, now)
            if fresh:
                if self.co_rot is not None and now - self.co_t < 0.3:
                    gyr_co, yaw = gyro_from_camodo(self.co_rot, self.pitch)  # 偏航率以 openpilot 自己的視覺為準
                    self.yaw_src = "camodo"
                else:
                    gyr_co = None
                    self.yaw_src = "flow"
                st.velocity = vec3(v * math.cos(h), v * math.sin(h), 0.0)
                self.vc_vy = (v, yaw)
                acc, gyr = imu_sensor_vectors(a, v, yaw, self.pitch)
                if gyr_co is not None:
                    gyr = gyr_co
                st.imu.accelerometer = vec3(*acc)
                st.imu.gyroscope = vec3(*gyr)
                st.imu.bearing = float(math.degrees(h) % 360.0)
                st.gps.from_xy([x, y_])
                st.steering_angle = yaw_to_steering_deg(self.vm, yaw, v)
                st.valid = True

            self.sensors.update(st, None)
            self.car.sm.update(0)
            self.sm.update(0)
            sd = self.car.sm["selfdriveState"]
            # ACC_STATUS（原廠 ACC 狀態）：openpilot 縱向（pcmCruise = False）時原廠 ACC 必須是關的，
            # 否則 selfdrived 6 秒後報 cruiseMismatch（官方模擬器預設走原廠縱向，所以直接用 active）
            st.is_engaged = bool(sd.active and self.car.sm["carParams"].pcmCruise)

            tel = self.telem.latest()[0] if self.telem is not None else None
            self.gas_override = tel is not None and tel.gas_override
            # 告訴 openpilot 駕駛在踩油門（carState.gasPressed）：它會暫停縱向控制（不跟駕駛搶、不煞車），
            # 也不會把駕駛猛踩的加速當成「excessiveActuation」整個鎖死（2026-11-20：全油門 > 4 m/s² → 鎖到重開）。
            # 只踩油門（疊加）、或整個接手（rpbridge 正輸出實體手把）都算
            human_drive = tel is not None and tel.override
            st.user_gas = (tel.human.r2 / 255.0) if (tel is not None and (self.gas_override or human_drive)
                                                     and tel.human.r2 > 30) else 0.0
            # 駕駛整個接手、在打方向 → 方向盤扭力感測器（steeringPressed）：openpilot 不會把駕駛急轉的側向加速度
            # 當成自己的「excessiveActuation」鎖死（2026-11-20：lateral 版本，同樣鎖到重開）
            self.human_torque = (3000.0 if tel.human.lx > 0 else -3000.0) if (
                human_drive and abs(tel.human.lx) > 8192) else 0.0
            if self.arm_sw is not None:
                ev = self.arm_sw.update(now, tel.human if tel is not None else None, self.gas_override)
                if ev:
                    print(f"[opbridge] openpilot: {self.arm_sw.last_event}", flush=True)
                    if ev == "engage" and self.junction_hold:
                        self.junction_hold = False  # 駕駛按兩下＝「我看過了，走」
                        print("[opbridge] junction hold cleared by the driver", flush=True)
                if not self.arm_sw.armed:
                    # 關閉：立刻停掉所有會自己送指令的動作（脫困、駕駛接手轉彎）
                    if self.recovery.active:
                        self.recovery.reset()
                        self.rec_phase = ""
                    if self.turn is not None and self.turn.phase:
                        self.turn.cancel(now)
            if self.turn is not None:
                ti = self.turn_instr
                instr = ti[1] if ti is not None and now - ti[0] < 1.5 else None
                ok = bool(sd.active) and not self.recovery.active
                ph0 = self.turn.phase
                ds = list(self.sm["modelV2"].meta.desireState)
                desire_p = None
                if len(ds) > 2 and self.turn.side in ("left", "right"):
                    desire_p = float(ds[1] if self.turn.side == "left" else ds[2])  # Desire.turnLeft = 1、turnRight = 2
                rc = self.route_cue
                route_dir = rc[1]["dir"] if rc is not None and rc[1] is not None and now - rc[0] < 1.0 else None
                if self.turn.manual and "brg" in self.follower.info:
                    route_dir = self.follower.info["brg"]  # 循線中：目標點的方位（車頭座標）判斷轉完了沒
                # 車頭航向 = 鏡頭航向（cameraOdometry／光流量到的都是鏡頭）− 小地圖箭頭角（車頭在鏡頭右邊為正）
                heading_car = self.motion.m.heading - math.radians(self.arrow_deg)
                lane_ok = (self.lane_src != "none" and self.lane_deg is not None and abs(self.lane_deg) < 15.0
                           and not self._cam_misaligned(now, 10.0)  # 鏡頭朝後時模型看到的「車道」是後面的路
                           and not self.ww_latched)  # 逆向：那是對向車道
                # 小地圖導航線上「往指示方向」的轉角在多遠：真正什麼時候開始轉看這個（GTA 的距離只確認是這個路口）
                rx = self.route_xy
                side = self.turn.side or (instr.side if instr is not None else None)
                corner_m = (corner_ahead(rx[1], side) if rx is not None and rx[1] is not None and now - rx[0] < 1.0
                            else None)
                # openpilot 正在停（紅燈、停止線、前車）→ 轉彎先等（循線不看紅綠燈）
                a_plan = float(self.sm["longitudinalPlan"].aTarget)
                op_stopping = bool(sd.active) and (a_plan < -0.5 or (
                    v < 1.0 and (bool(self.sm["modelV2"].action.shouldStop) or a_plan <= 0.05)))
                ev0 = self.turn.last_event
                self.turn.update(now, instr, heading_car, v, ok, desire_p, route_dir, lane_ok, corner_m, op_stopping)
                if self.turn.phase == ph0 and self.turn.last_event != ev0 and self.turn.last_event:
                    print(f"[opbridge] GPS turn: {self.turn.last_event}", flush=True)
                if self.turn.phase != ph0:
                    if self.turn.manual and ph0 not in ("manual", "exit"):
                        self._start_follow(now)
                    if ph0 == "exit" and self.turn.phase == "cooldown" and "lane found" in self.turn.last_event:
                        self.lost_lane_latched = False  # 循線開到看得到車道：openpilot 直接接手，不用先停下來
                    if self.turn.last_event:
                        print(f"[opbridge] GPS turn: {self.turn.last_event}", flush=True)
                k0, ke0 = self.keep.phase, self.keep.last_event
                lc = {"preLaneChange": 1, "laneChangeStarting": 2, "laneChangeFinishing": 3}.get(
                    str(self.sm["modelV2"].meta.laneChangeState), 0)
                left_yellow = now - self.ww_t < 1.0 and left_line_is_yellow(self.ww_lines)
                self.keep.update(now, instr, v, ok and not self.turn.active,
                                 self._outer_gap(instr.side if instr is not None else None), lc, left_yellow)
                if self.keep.last_event != ke0 or (self.keep.phase != k0 and self.keep.phase == "signal"):
                    print(f"[opbridge] GPS keep: {self.keep.last_event}", flush=True)
                blink = self.turn.blinker or self.keep.blinker
                st.left_blinker = blink == "left"
                st.right_blinker = blink == "right"
                st.user_torque = self.human_torque or self.keep.torque(now)  # 換車道的「駕駛輕推方向盤」
                self.cruise.target = self.turn.cruise_kph or self.args.cruise_kph
            else:
                st.user_torque = self.human_torque
            if self.sm.updated["modelV2"]:
                self._update_lane()
                if self.lead_veto is not None and self.aeb is not None and not self.vis_failed:
                    md = self.sm["modelV2"]
                    ld = md.leadsV3[0] if len(md.leadsV3) else None
                    lead = None if ld is None else (float(ld.x[0]), float(ld.y[0]), float(ld.v[0]), float(ld.prob))
                    o = self.aeb.obs
                    vx = self.lead_veto.update(now, lead, float(self.sm["carState"].vEgo) if self.sm.alive["carState"] else v,
                                               self.aeb.obs_t, None if o is None else o.gap_m)
                    if vx > 0 and self.veto_x == 0:
                        print(f"[opbridge] lead at {lead[0]:.1f} m not confirmed by YOLO (virtual-camera seam) -> "
                              "openpilot ignores it", flush=True)
                    self.veto_x = vx
            if self.veto_x > 0 and now - self.veto_write_t >= 0.08:
                try:
                    write_veto(self.veto_x)
                    self.veto_write_t = now
                except OSError:
                    pass
            # openpilot 穩穩保持車道（接合、看得到對齊的車道）：這時量「導航線在車旁哪裡」= 導航線相對車道的位置
            self.lane_hold = (bool(sd.active) and v > 3.0 and self.lane_src != "none" and self.lane_deg is not None
                              and abs(self.lane_deg) < 8.0)
            turning = self.turn is not None and self.turn.active  # 路口沒有車道線：轉彎中不因此解除
            if sd.active and v > 2.0 and self.lane_src == "none" and not turning:
                self.lost_lane_since = self.lost_lane_since or now
            elif self.lane_src != "none" or not sd.active:
                self.lost_lane_since = None
            lost_lane = (self.args.lost_lane_s > 0 and self.lost_lane_since is not None
                         and now - self.lost_lane_since > self.args.lost_lane_s)
            rxv = self.route_xy
            route_seen = rxv is not None and rxv[1] is not None and now - rxv[0] < 2.0
            # 看得到 GPS 路線 → 照舊「解除 → 轉接層沿導航線開到看得到車道」（2026-11-20：從路外出發，限速續開會沿著草地
            # 開上山坡；沿導航線則自己回到正確方向的車道、交給 openpilot）。沒有路線才限速沿模型路徑開
            if self.args.lost_lane_action == "limit" and not route_seen:
                # openpilot 不需要車道線（端到端的路徑）：以前這裡會解除，結果在沒標線的工業區、住宅區
                # 62% 的時間卡在「Lost lane」不能開（2026-11-20 實測）。改成限速繼續開；AEB、卡住脫困照樣有效
                if lost_lane and not self.unmarked:
                    self.unmarked = True
                    print(f"[opbridge] no lane or road edge for {self.args.lost_lane_s:.1f} s -> unmarked road: "
                          f"keep following the model path, max {self.args.unmarked_kph:.0f} km/h", flush=True)
                elif self.unmarked and (self.lane_src != "none" or not sd.active):
                    self.unmarked = False
                    if sd.active:
                        print("[opbridge] lane markings again: speed limit lifted", flush=True)
                lost_lane = False
            if lost_lane and not self.lost_lane_latched:
                self.lost_lane_latched = True
                if sd.active and v > 1.0:
                    self.stop_until = now + self.sup.brake_hold_s
                    self.stop_steer = float(self.out[0])
                print("[opbridge] no lane or road edge for %.1f s -> disengage (out of ODD: junction / road end)"
                      % self.args.lost_lane_s, flush=True)
            # openpilot 開著、被 AEB 擋在原地、又看不到車道（路邊草地、停車場，不是在車道上排隊）→ 停著的障礙物：
            # 交給循線（它會倒車繞開）。在車道上塞車時不會這樣（看得到車道）
            if self.aeb is not None and self.aeb.mode == "brake":
                self.aeb_brake_t = now
            # 被停著的障礙物擋住（AEB 頂著）太久 → 交給循線倒車繞過去；規則與實測紀錄見 ParkedObstacleHandoff
            held_before = self.parked_ho.held(now)
            ho_reason = self.parked_ho.update(now, bool(sd.active), v, self.aeb is not None and self.aeb.mode == "brake",
                                              self.lane_src != "none", can_fire=not self.lost_lane_latched)
            # openpilot 開著、在看不到車道的地方被模型自己煞停（土坡、路口、路的盡頭）、有導航：交給循線開過去
            # （2026-11-20 第十三輪：夜裡土坡上停住，路線就在旁邊，卻一直等）。在車道上排隊不會這樣（看得到車道／有前車）
            stalled = (bool(sd.active) and v < 0.3 and self.lane_src == "none" and not self.parked_ho.holding
                       and now - self.route_seen_t < 15.0 and now - self.obstacle_t > 3.0)
            self.stall_t = (self.stall_t or now) if stalled else None
            if self.stall_t is not None and now - self.stall_t > self.sup.stall_to_route_s and not self.lost_lane_latched:
                self.lost_lane_latched = True
                self.stall_t = None
                print("[opbridge] stopped with no lane in sight for 6 s (GPS route available) -> route following takes over",
                      flush=True)
            if ho_reason is not None:
                # 25 s：路口等紅燈（前車停著、路口沒有車道線）不會觸發；在車道上排隊不會整整 60 s 不動
                self.lost_lane_latched = True  # 循線那邊不用再等 15 s 才繞（已經等了）：parked_ho.keep_route
                print(f"[opbridge] blocked by a parked obstacle for {held_before:.0f} s ({ho_reason}) "
                      f"-> route following takes over", flush=True)
            ww = self.wrongway
            # 「真的有車道線」：兩側線機率都 ≥ 0.3。接合閘門的門檻（0.1）在土路上也會偶爾過（0.11–0.21），
            # 拿它當標準的話土路照巡航 50 km/h 開（2026-11-20 第二十二輪）
            mdl = self.sm["modelV2"]
            if len(mdl.laneLineProbs) == 4 and min(mdl.laneLineProbs[1], mdl.laneLineProbs[2]) >= 0.3:
                self.lane_seen_t = now
            # 只在有車道線的路上（最近 3 s openpilot 看得到車道線）才當真：土路、樹林裡被照亮的樹葉、樹幹會被當成黃線
            # （2026-11-20 第六輪：土路上誤判逆向 → 往右開進樹林）
            # 例外：黃線本身是很明確的長直線（≥ 6 m、點多、殘差 ≤ 0.12 m）時，openpilot 看不到車道也相信它
            # （2026-11-21 使用者的輔助駕駛：開到雙黃線左邊，車道機率 0.05–0.14，逆向判斷被靜音，跟迎面的廂型車僵持好幾分鐘）
            # 只限緊鄰右側（≤ 3.5 m：逆向時中線就在隔壁）——更遠的長黃線（4.7–5.3 m，別條路、路緣）在錄影裡偶爾出現過，
            # 那種情況仍要 openpilot 看得到車道才算
            strong_right = (now - self.ww_t < 1.0
                            and any(q.strong and -3.5 <= q.y_m < -ww.cfg.side_m for q in self.ww_lines)
                            if ww is not None else False)
            ww_on = (ww is not None and ww.active and now - self.ww_t < 1.0
                     and (now - self.lane_seen_t < 3.0 or strong_right) and now >= self.ww_mute_until)
            self.ww_on_since = (self.ww_on_since or now) if ww_on else None
            # 停著也鎖定（持續 3 s）：被迎面的車擋住、停在對向車道時以前永遠不會觸發
            if ww_on and sd.active and not self.ww_latched and (v > 1.0 or now - self.ww_on_since >= 3.0):
                # 開在對向車道（2026-11-20：匝道出口、車道合併處 openpilot 看不到車道，越過雙黃線一路逆向）：
                # openpilot 不知道「靠右」→ 解除，轉接層沿黃線右邊半個車道開回去
                self.ww_latched = True
                self.lost_lane_latched = True
                if not route_seen:
                    self.stop_until = now + self.sup.brake_hold_s  # 沒有導航路線就不會循線：先煞停，不讓車在對向車道滑行
                print("[opbridge] wrong side of the road -> disengage; moving back to the right of the yellow line",
                      flush=True)
            if self.ww_latched and (ww is None or not ww.active):
                self.ww_latched = False
                self.ww_uturn_said = False
                print("[opbridge] back on the right side of the road", flush=True)
            # 開回右邊開不動（被護欄擋住）15 s → 放棄、30 s 內不再判斷：可能是誤判，不能一直往牆上推
            # （2026-11-20 夜裡橋上的誤判：救援往右打滿方向、頂著護欄 20 s）。被對向車暫時擋住（AEB）不算：
            # 真的逆向時太早放棄，openpilot 會在對向車道接著開
            aeb_blocking = now - self.aeb_brake_t < 2.0
            self.ww_stuck_t = (self.ww_stuck_t or now) if (self.ww_latched and v < 1.0 and not aeb_blocking) else None
            if self.ww_stuck_t is not None and now - self.ww_stuck_t > self.sup.wrong_way_stuck_s:
                self.ww_latched = False
                self.ww_stuck_t = None
                self.ww_mute_until = now + self.sup.wrong_way_mute_s
                print(f"[opbridge] wrong-side recovery is not getting anywhere for {self.sup.wrong_way_stuck_s:g} s "
                      f"-> giving up (wrong-way check muted for {self.sup.wrong_way_mute_s:g} s)", flush=True)
            lane_block = self.engage_block in ("No lane ahead", "Waiting for a stable lane") or \
                self.engage_block.startswith("Not aligned with lane") or self.engage_block.startswith("Route is")
            # 剛因為「被停著的東西擋住」交給循線：30 s 內不要因為看得到車道就交回 openpilot（車道上的違停車：一交回去
            # openpilot 又頂著它停、AEB 又煞，再等 60 s → 無限循環）；讓循線先倒車繞過去
            if (self.lost_lane_latched and not sd.active and self.lane_src != "none" and v < 1.0
                    and not self.ww_latched and not self.engage_block and not self.parked_ho.keep_route(now)):
                # 停下來、又看得到車道、接手閘門也放行了 → 可以重新接手。閘門還擋著時不清：車道太弱、路線偏離是要靠循線開過去的
                # 情況（2026-11-21 第五十三輪 Route is X deg off、第六十八輪貨箱擋住畫面 No lane ahead：交給循線、下一張就被這裡
                # 清掉，停在原地好幾分鐘）；鏡頭剛被 R3 重設（Camera not behind the car）只是一下子（第七十一輪：清掉之後又要
                # 重新等 8 s 才循線）
                self.lost_lane_latched = False
            # 停在看不到車道的地方（路口中間、停車場出口）：openpilot 不能接手 → 轉接層循導航線慢慢開到看得到車道
            # 開著開著看不到車道（路口、沒標線的路）：不要放手讓車滑行（實測 26 km/h 滑進草地撞牆）→ 立刻改循線；
            # 讀不到路線就在 _drive 裡煞停
            # 停著、openpilot 因為看不到車道一直不能接合（停車場、農場、路外）、有導航：交給循線開到路上
            # （2026-11-20 第十七輪：倒車脫困後停在農場空地，openpilot「等穩定的車道」、循線沒啟動 → 兩邊都不動）
            # 只有「看不到車道」類的原因才交給循線：鏡頭不在車後（R3 會先重設）、俯角還在校正時，循線算的方向也不可靠
            # （2026-11-20 第十九輪：鏡頭偏 30° 時交給循線 → 開進廢車場）
            # 「路線偏離 X°」也算：看得到一點車道、但跟導航方向差很多（停在岔路口、土路邊）→ 照導航開才對
            # （2026-11-21 第四十九輪：理由在「沒有車道」和「路線偏 40°」之間來回跳，8 s 計時一直被歸零，停了 2 分鐘）
            # 「有路線」= 1.5 s 內看過：小地圖路線偶爾一張有一張沒有（2026-11-21 第四十六輪：每隔一張就斷，
            # 8 s 的計時每次都被歸零，停在原地 70 s）
            route_ok = now - self.route_seen_t < 1.5
            noeng = (not sd.active and lane_block and not self.guard and v < 1.0 and not self.on_foot
                     and not self.recovery.active and route_ok)
            # 條件短暫不成立（< 2 s：理由切換、路線一張沒讀到）不重新計時
            if noeng:
                self.noengage_t = self.noengage_t or now
                self.noengage_ok_t = now
            elif self.noengage_t is not None and now - self.noengage_ok_t > 2.0:
                self.noengage_t = None
            if self.noengage_t is not None and now - self.noengage_t > self.sup.noengage_to_route_s and not self.lost_lane_latched:
                self.lost_lane_latched = True
                self.noengage_t = None
                print(f"[opbridge] cannot engage for 8 s ({self.engage_block}) and a GPS route is visible "
                      "-> route following", flush=True)
            if (self.lost_lane_latched and self.turn is not None and not self.turn.phase and not sd.active
                    and not self.on_foot
                    and self.args.engage and self.sender is not None and (self.arm_sw is None or self.arm_sw.armed)
                    and not self.recovery.active and now >= self.gave_up_until
                    and now - self.route_seen_t < 1.5):
                self.crawl_wait = self.crawl_wait or now
                if now - self.crawl_wait > (0.3 if v > 1.0 else 2.0):
                    self.crawl_wait = None
                    if self.turn.start_crawl(now, "no lane here: following the GPS route until openpilot sees one"):
                        print(f"[opbridge] GPS route: {self.turn.last_event}", flush=True)
                        self._start_follow(now)
            else:
                self.crawl_wait = None
            # 監督：畫面斷了、過場動畫、看不到車道太久 → 不准開
            self._junction_hold(now, v, sd)
            if self.ww_latched:
                self.guard = "Wrong side of the road: moving back right"
            elif self.lost_lane_latched:
                self.guard = "Lost lane (out of ODD)"
            elif self.junction_hold:
                self.guard = "Junction: take over or set a GPS route"
            elif not fresh:
                self.guard = "No video / speed estimate"
            elif self.stats["letterbox"] >= 3:
                self.guard = "Cutscene (letterbox)"
            else:
                self.guard = ""
            if now < self.gave_up_until and not self.guard:
                self.guard = "Stuck: recovery gave up"
            if self.vis_failed and self.aeb is not None and not self.guard:
                self.guard = "AEB unavailable (YOLO failed)"
            # 開著的時候鏡頭被甩到側面（> 35° 持續 1 s；轉彎時鏡頭落後只有 15–20°）：openpilot 看到的不是前方 → 解除
            bad = self._cam_misaligned(now, self.sup.cam_reset_deg_driving)
            self.cam_bad_since = (self.cam_bad_since or now) if bad else None
            if self.cam_bad_since is not None and now - self.cam_bad_since > 1.0 and not self.guard:
                self.guard = "Camera not behind the car"
                if sd.active and v > 1.0:
                    self.stop_until = now + self.sup.brake_hold_s
            if self.on_foot:
                self.guard = "On foot (not in a vehicle)"
                if self.turn is not None and self.turn.phase:
                    self.turn.cancel(now, "player is on foot")
                if self.recovery.active:
                    self.recovery.reset()
            if self.turn is not None and self.turn.manual:
                # openpilot 解除；轉接層循導航線開，轉完（看得到車道）再交回
                self.guard = "GPS turn: driver is turning" if self.turn.phase == "manual" else "Following the GPS route to a lane"
            if self.arm_sw is not None and not self.arm_sw.armed:
                self.guard = f"Disengaged: double-press {self.args.arm_button.upper()} to engage"
            self.engage_block = "" if sd.active else self._engage_block_stable(now)
            want = (self.args.engage and not self.guard and (now - t_start) > self.args.engage_delay_s
                    and not self.recovery.active and (sd.active or not self.engage_block))
            if want and not sd.active and sd.engageable:
                st.cruise_button = CruiseButtons.DECEL_SET if toggle else CruiseButtons.MAIN
                toggle = not toggle
            elif not want and sd.active:
                st.cruise_button = CruiseButtons.CANCEL
            elif sd.active:
                engaged_once = True
                b = self.cruise.button(True, float(self.sm["carState"].vCruise))
                if b:
                    st.cruise_button = b

            # openpilot 自己退出（excessiveActuation、commIssue… 鎖住不能再接合）而我們還想開：車子會一路滑行
            # （2026-11-20：50 km/h 的彎路上鎖住，車子沒人控制滑了 15 s、又偏到對向車道）→ 沿著最後的方向煞停
            if self.op_was_active and not sd.active and want and v > 1.0 and not self.on_foot:
                self.stop_until = max(self.stop_until, now + self.sup.op_fault_brake_s)
                self.stop_steer = float(self.out[0])
                ev = [str(e.name) for e in self.sm["onroadEvents"]][:3]
                print(f"[opbridge] openpilot dropped out while driving {ev} -> braking to a stop", flush=True)
            self.op_was_active = bool(sd.active)
            self._drive(sd.active and fresh and not self.guard, v, now, fresh)
            if rk.frame % 5 == 0:
                self._log(now - t_start, sd, v, a, yaw)
            if rk.frame % 10 == 5:
                self._hud(sd, v, yaw)
            if rk.frame % 100 == 50:  # 設定檔熱重載（opbridge/settings.py）：每秒看一次修改時間
                msgs = self.settings.poll(now)
                if msgs:
                    with open(self.log_dir / "config_changes.jsonl", "a") as fh:
                        fh.write(json.dumps({"t": round(now - t_start, 3), "changes": msgs}, ensure_ascii=False) + "\n")
            if now - last_print >= 1.0:
                last_print = now
                self._print(now - t_start, sd, v, yaw, engaged_once)
            if self.args.duration_s and now - t_start > self.args.duration_s:
                break
            if sd.active:
                self.last_active_t = now
                self.engaged_t = now
            if self.args.exit_on_wanted_s > 0 and self.wanted_since is not None \
                    and time.monotonic() - self.wanted_since > self.args.exit_on_wanted_s:
                # 被通緝：openpilot 開得慢、路口會停，警察幾分鐘內就追上逮捕、在別處重生（2026-11-21 第七十五輪：
                # 破窗偷的車開出去 25 s 就被通緝、50 s 落網）→ 停下這一輪，交給外層先甩掉警察
                print(f"[opbridge] wanted by the police for {self.args.exit_on_wanted_s:.0f} s -> ending the run "
                      "(--exit-on-wanted-s, exit code 5)", flush=True)
                self.exit_code = 5
                break
            # 步行要連續一陣子（≥ 10 s）才算：判定一閃就結束的話，前面很久沒接合（停車場裡循線）時會立刻結束
            if (self.args.exit_on_foot_s > 0 and self.on_foot and self.foot_since is not None
                    and time.monotonic() - self.foot_since > min(10.0, self.args.exit_on_foot_s)
                    and now - self.last_active_t > self.args.exit_on_foot_s):
                # 自動測試用：主角下車（被拖下車、車被搶回去、死亡重生）就沒得測了，提早結束這一輪
                print(f"[opbridge] on foot, not engaged for {self.args.exit_on_foot_s:.0f} s -> ending the run "
                      "(--exit-on-foot-s)", flush=True)
                self.exit_code = 3
                break
            rk.keep_time()
        self.shutdown()


    def shutdown(self) -> None:
        try:
            self._park()
        except Exception:  # noqa: BLE001  停不下來也要照常結束
            pass
        self.exit.set()
        if self.sender is not None:
            for _ in range(3):
                self.sender.send(Pad(), 0)
                time.sleep(0.01)
        self.log.close()
        if self.hud_log is not None:
            self.hud_log.close()
        if self.rec_q is not None:
            self.rec_q.put(None)
            if self.rec_thread is not None:
                self.rec_thread.join(timeout=10)
            print(f"[opbridge] recording: {self.log_dir / 'frames.mp4'} (dropped {self.stats.get('rec_drop', 0)})")
        if self.args.replay:
            # 開環回放：錄影裡的車不聽 openpilot 的指令，excessiveActuation 一定會亂觸發並寫入持久警示，
            # 擋住下一次上路（hardwared 的 no_excessive_actuation）。回放結束就確認掉（= UI 上按確認）。
            from openpilot.common.params import Params

            pr = Params()
            if pr.get("Offroad_ExcessiveActuation") is not None:
                pr.remove("Offroad_ExcessiveActuation")
                print("[opbridge] replay: cleared latched Offroad_ExcessiveActuation (open loop cannot satisfy it)")
        print(f"[opbridge] log: {self.log_dir}")


def main() -> None:
    ap = build_parser(__doc__)
    # 設定檔先讀：[run] 段是這些旗標的預設值（命令列照樣蓋過）；設定錯了在這裡就停，不要開到一半才發現
    pre, _ = ap.parse_known_args()
    try:
        settings = Settings(files=[*DEFAULT_FILES, *pre.settings], sets=pre.set_,
                            run_keys={x.dest for x in ap._actions if x.dest not in ("help", "settings", "set_")})
    except SettingsError as e:
        sys.exit(f"[opbridge] settings: {e}")
    ap.set_defaults(**settings.run)
    args = ap.parse_args()

    br = GTA6Bridge(args, settings)
    signal.signal(signal.SIGINT, lambda *_: br.exit.set())
    signal.signal(signal.SIGTERM, lambda *_: br.exit.set())
    br.run()
    sys.exit(br.exit_code)


if __name__ == "__main__":
    main()
