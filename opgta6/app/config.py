"""設定檔：TOML → dataclass（巢狀）。未知欄位會警告但不中斷。"""

from __future__ import annotations

import dataclasses
import difflib
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..control.lateral import LateralConfig
from ..control.longitudinal import LongitudinalConfig
from ..control.recovery import RecoveryConfig
from ..control.state import SafetyConfig
from ..control.vehicle import GainTable
from ..protocol import CMD_PORT, SHM_DEFAULT_NAME, TELEM_PORT

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class BridgeConfig:
    shm: str = SHM_DEFAULT_NAME
    cmd_port: int = CMD_PORT
    telem_port: int = TELEM_PORT
    host: str = "127.0.0.1"


@dataclass
class SourceConfig:
    kind: str = "remoteplay"  # remoteplay | sim | camera | video
    camera: str = "0"  # 鏡頭索引或名稱
    camera_width: int = 1280
    camera_height: int = 720
    camera_fps: int = 30
    rectify_config: str = "configs/screen_calib.json"  # tools/camera_preview.py 存的檔
    video: str = ""
    video_loop: bool = True


@dataclass
class PerceptionConfig:
    lateral_source: str = "auto"  # auto | openpilot | lanes | minimap
    openpilot: bool = True
    openpilot_shadow: bool = True  # True：只顯示、不掌舵（通過一致性檢查才可切換）
    openpilot_model: str = "models/openpilot/driving_supercombo.onnx"
    openpilot_backend: str = "ort-coreml"  # CPU＋GPU（Neural Engine 版結果錯誤，別用）
    minimap: bool = True
    minimap_config: str = "configs/minimap.json"
    minimap_max_start_deg: float = 65.0  # 小地圖路線前 8 m 方位角超過此值 → 鏡頭沒在車後，不拿來掌舵
    turn_speed_mps: float = 3.0  # 路線在側面／後面（轉向）或離車子太遠（接近）時的車速上限
    turn_max_s: float = 15.0  # 轉向／接近最多幾秒（逾時 → 感知無效、平緩停車）
    turn_max_heading_deg: float = 75.0  # 轉向時的航向誤差上限（路線在正後方時往該側打滿）
    turnaround_min_deg: float = 120.0  # 路線方位角超過這個值、而且停著 → 直接倒車掉頭（三點掉頭）
    turn_max_start_speed: float = 2.0  # 轉向／接近只在車速低於此值時開始（行駛中不突然轉彎）
    # 自車在畫面上的範圍（正規化 x0, y0, x1, y1）：追尾鏡頭下自車固定在下方中央，偵測框與它重疊就不當成前車。
    # 空 = 用相機模型＋模擬器車身尺寸推算（GTA6 的皮卡比較大，推算框不住 → 自己被當成前車、誤觸發緊急煞車）
    ego_box_norm: list = field(default_factory=list)
    ego_front_m: float = 2.3  # 自車中心到前保險桿（前車距離 = 地面接觸點 − 這個值）
    openpilot_lane_on: float = 0.3  # 自車道兩條線機率都超過此值 → 改用 openpilot 掌舵（非影子模式時）
    openpilot_lane_off: float = 0.2  # 已經用 openpilot 時，低於此值才退回其它來源（遲滯，避免來回切換）
    openpilot_virtual_hood: bool = False  # 追尾鏡頭 → 用路面單應性重投影成車頭行車記錄器視角再給 openpilot
    openpilot_virt_x_m: float = 0.5  # 虛擬鏡頭在車身座標的 x（車身中心往前；擋風玻璃附近）
    openpilot_use_stop: bool = True  # 用 openpilot 的「該停車」輸出；追尾鏡頭下它會把自己的車當成停著的前車 → GTA6 關掉
    speed_median_n: int = 5  # 車速：最近幾次量測取中位數（20 Hz → 0.25 s）去掉單發離群值
    openpilot_lowconf_lane: float = 0.0  # openpilot 掌舵、自車道兩線機率低於此值 → 車速上限 openpilot_lowconf_speed（0 = 不限）
    openpilot_lowconf_speed: float = 6.0
    openpilot_hold_fallback: bool = False  # lateral_source=openpilot 時看不到車道線 → 維持車頭方向直走（路口直走），而不是跟著無車道線路徑
    openpilot_hold_speed: float = 5.0  # 直走時的車速上限
    openpilot_hold_max_s: float = 20.0  # 直走的保險時限（主要用距離限制）
    openpilot_hold_max_m: float = 40.0  # 連續直走超過這個距離還看不到車道線 → 感知無效（平緩停車）
    speed_max_accel: float = 8.0  # 車速估計每秒最多變化幾 m/s（限制離群跳動）
    lanes: bool = True
    detector: bool = True
    detector_model: str = "models/yolo/yolo.mlpackage"
    flow: bool = True
    # 遊戲鏡頭模型（追尾鏡頭；解鎖後依實際畫面調整）。慣例同 opgta6/vision/camera_model.py
    cam_hfov_deg: float = 70.0
    cam_height_m: float = 2.2
    cam_pitch_deg: float = 8.0  # 俯角，向下為正
    cam_x_m: float = -6.0  # 相機在車後 6 m
    speed_source: str = "auto"  # auto（光流優先，其次 openpilot）| openpilot | flow
    route_offset_m: float = 0.0  # 小地圖 GPS 線相對「自車道中心」的橫向偏移（左正）；車道線可用時會自動學習
    lanes_on_conf: float = 0.5  # 切到車道線的信心門檻（遲滯）
    lanes_off_conf: float = 0.3  # 離開車道線的信心門檻
    speed_scale: float = 1.0  # 視覺測速的尺度校正（真實車速 / 估計車速）
    rate_hz: float = 20.0


@dataclass
class UIConfig:
    window: bool = True
    web_port: int = 8080  # 0 = 關閉；鏡頭模式時用手機/另一台電腦看畫面
    web_fps: float = 12.0
    dark_window: bool = False  # 鏡頭模式：MacBook 螢幕全黑避免反光
    scale: float = 0.75  # 視窗縮放


@dataclass
class RecordConfig:
    dir: str = "logs"
    video: bool = True
    fourcc: str = "avc1"


@dataclass
class AppConfig:
    bridge: BridgeConfig = field(default_factory=BridgeConfig)
    source: SourceConfig = field(default_factory=SourceConfig)
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)
    lateral: LateralConfig = field(default_factory=LateralConfig)
    longitudinal: LongitudinalConfig = field(default_factory=LongitudinalConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    recovery: RecoveryConfig = field(default_factory=RecoveryConfig)  # 卡住 → 按住 R3 倒車脫困
    ui: UIConfig = field(default_factory=UIConfig)
    record: RecordConfig = field(default_factory=RecordConfig)
    control_rate_hz: float = 60.0
    v_assumed: float = 10.0  # 沒有車速估計時，橫向增益用的假設車速
    gains_file: str = "configs/gains.json"  # sysid 產生的 G(v) 查表（存在才載入）
    idle_wake_s: float = 5.0  # --auto-engage 時感知連續無效這麼久（例如遊戲閒置電影視角藏起 HUD）→ 輕推左搖桿叫醒；0 = 關閉
    # 鏡頭重置：按住 R3（往後看）約 0.3 s 以上再放開 → GTA 的追尾鏡頭回到車正後方（實測 0.15 s 太短沒反應）。
    # 啟用時、小地圖顯示鏡頭沒對正時、低速感知失效時自動做；需要 rpbridge --allow-buttons 開放 R3（0x0800）
    camera_reset_r3: bool = True
    camera_reset_hold_s: float = 0.4
    camera_reset_settle_s: float = 0.6  # 放開後等鏡頭轉回來、畫面穩定（期間維持方向盤、不給油）
    camera_reset_min_interval_s: float = 3.0
    camera_reset_max_speed: float = 3.0  # 只有低速（m/s）時才因為鏡頭沒對正／感知失效而自動重置


def _apply(obj: Any, data: dict[str, Any], path: str = "") -> None:
    fields = {f.name: f for f in dataclasses.fields(obj)}
    for k, v in data.items():
        if k not in fields:
            # 打錯字以前只印一行就繼續用預設值（設定安靜地沒作用）→ 直接報錯，附最接近的名稱
            near = difflib.get_close_matches(k, list(fields), n=1, cutoff=0.6)
            raise ValueError(f"[config] unknown key {path}{k}" + (f" (did you mean '{path}{near[0]}'?)" if near else ""))
        cur = getattr(obj, k)
        if isinstance(cur, GainTable) and isinstance(v, dict):
            setattr(obj, k, GainTable(v=list(v["v"]), g=list(v["g"])))
        elif dataclasses.is_dataclass(cur) and isinstance(v, dict):
            _apply(cur, v, f"{path}{k}.")
        elif isinstance(cur, bool):
            setattr(obj, k, bool(v))
        elif isinstance(cur, (int, float, str)):
            setattr(obj, k, type(cur)(v))  # 例如 TOML 寫 14 給 float 欄位
        else:
            setattr(obj, k, v)


def load_config(path: str | Path | list | tuple | None = None, overrides: dict[str, Any] | None = None) -> AppConfig:
    """先載入 configs/default.toml，再依序疊上 path（一個或多個，例如 local.toml、gta6_highway.toml），最後是命令列覆寫。"""
    cfg = AppConfig()
    files = [ROOT / "configs" / "default.toml"]
    paths = [] if not path else ([path] if isinstance(path, (str, Path)) else list(path))
    for one in paths:
        p = resolve(one)
        if not p.exists():
            raise FileNotFoundError(p)
        if p.resolve() != files[0].resolve():
            files.append(p)
    for p in files:
        if p.exists():
            with open(p, "rb") as f:
                _apply(cfg, tomllib.load(f))
    if overrides:
        _apply(cfg, overrides)
    gf = resolve(cfg.gains_file)
    if gf.exists():
        cfg.lateral.gains = GainTable.load(gf)
        print(f"[config] 載入 G(v) 查表 {gf}", file=sys.stderr)
    return cfg


def resolve(p: str | Path) -> Path:
    """相對路徑以專案根目錄為基準。"""
    p = Path(p).expanduser()
    return p if p.is_absolute() else ROOT / p
