"""Config files: TOML -> nested dataclasses. Unknown fields warn but do not abort."""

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
    camera: str = "0"  # camera index or name
    camera_width: int = 1280
    camera_height: int = 720
    camera_fps: int = 30
    rectify_config: str = "configs/screen_calib.json"  # file saved by tools/camera_preview.py
    video: str = ""
    video_loop: bool = True


@dataclass
class PerceptionConfig:
    lateral_source: str = "auto"  # auto | openpilot | lanes | minimap
    openpilot: bool = True
    openpilot_shadow: bool = True  # True: display only, no steering (switch only after passing the consistency check)
    openpilot_model: str = "models/openpilot/driving_supercombo.onnx"
    openpilot_backend: str = "ort-coreml"  # CPU + GPU (the Neural Engine build gives wrong results; don't use it)
    minimap: bool = True
    minimap_config: str = "configs/minimap.json"
    minimap_max_start_deg: float = 65.0  # minimap route bearing over the first 8 m above this -> camera not behind the car, don't steer from it
    turn_speed_mps: float = 3.0  # speed cap while the route is beside/behind the car (turning) or too far from it (approach)
    turn_max_s: float = 15.0  # max seconds of turning/approach (timeout -> perception invalid, gentle stop)
    turn_max_heading_deg: float = 75.0  # heading-error cap while turning (route directly behind -> full lock toward that side)
    turnaround_min_deg: float = 120.0  # route bearing above this while stopped -> reverse and turn around directly (three-point turn)
    turn_max_start_speed: float = 2.0  # turning/approach only starts below this speed (no sudden turns while driving)
    # Ego car's area on screen (normalized x0, y0, x1, y1): with the chase camera the ego car sits fixed at bottom center; detections overlapping it are not lead cars.
    # Empty = derive from camera model + simulator body size (GTA6's pickup is larger and the derived box misses it -> ego car taken as lead car, false emergency braking)
    ego_box_norm: list = field(default_factory=list)
    ego_front_m: float = 2.3  # ego center to front bumper (lead distance = ground contact point - this value)
    openpilot_lane_on: float = 0.3  # both ego lane line probabilities above this -> steer with openpilot (when not in shadow mode)
    openpilot_lane_off: float = 0.2  # once on openpilot, fall back to other sources only below this (hysteresis, avoids flip-flopping)
    openpilot_virtual_hood: bool = False  # chase camera -> reproject via road homography into a hood dashcam view before feeding openpilot
    openpilot_virt_x_m: float = 0.5  # virtual camera x in body frame (forward of body center; near the windshield)
    openpilot_use_stop: bool = True  # use openpilot's "should stop" output; with the chase camera it sees the ego car as a stopped lead -> off for GTA6
    speed_median_n: int = 5  # speed: median of the last N measurements (20 Hz -> 0.25 s) to drop single outliers
    openpilot_lowconf_lane: float = 0.0  # openpilot steering with both ego lane line probabilities below this -> speed cap openpilot_lowconf_speed (0 = no cap)
    openpilot_lowconf_speed: float = 6.0
    openpilot_hold_fallback: bool = False  # lateral_source=openpilot with no lane lines visible -> hold heading straight (go straight through junctions) instead of following the laneless path
    openpilot_hold_speed: float = 5.0  # speed cap while holding straight
    openpilot_hold_max_s: float = 20.0  # safety time limit for holding straight (mainly limited by distance)
    openpilot_hold_max_m: float = 40.0  # held straight for more than this distance and still no lane lines -> perception invalid (gentle stop)
    speed_max_accel: float = 8.0  # max change of the speed estimate per second, m/s (limits outlier jumps)
    lanes: bool = True
    detector: bool = True
    detector_model: str = "models/yolo/yolo.mlpackage"
    flow: bool = True
    # Game camera model (chase camera; tune to the real picture once unlocked). Conventions as in opgta6/vision/camera_model.py
    cam_hfov_deg: float = 70.0
    cam_height_m: float = 2.2
    cam_pitch_deg: float = 8.0  # pitch, positive down
    cam_x_m: float = -6.0  # camera 6 m behind the car
    speed_source: str = "auto"  # auto (optical flow first, then openpilot) | openpilot | flow
    route_offset_m: float = 0.0  # lateral offset of the minimap GPS line from the ego lane center (left positive); learned automatically when lane lines are available
    lanes_on_conf: float = 0.5  # confidence threshold to switch to lane lines (hysteresis)
    lanes_off_conf: float = 0.3  # confidence threshold to leave lane lines
    speed_scale: float = 1.0  # scale correction for visual speed (true speed / estimated speed)
    rate_hz: float = 20.0


@dataclass
class UIConfig:
    window: bool = True
    web_port: int = 8080  # 0 = off; in camera mode, view the picture from a phone or another computer
    web_fps: float = 12.0
    dark_window: bool = False  # camera mode: black out the MacBook screen to avoid reflections
    scale: float = 0.75  # window scale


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
    recovery: RecoveryConfig = field(default_factory=RecoveryConfig)  # stuck -> hold R3 and reverse out
    ui: UIConfig = field(default_factory=UIConfig)
    record: RecordConfig = field(default_factory=RecordConfig)
    control_rate_hz: float = 60.0
    v_assumed: float = 10.0  # assumed speed for the lateral gain when there is no speed estimate
    gains_file: str = "configs/gains.json"  # G(v) table from sysid (loaded if it exists)
    idle_wake_s: float = 5.0  # with --auto-engage, perception invalid this long (e.g. game idle cinematic camera hides the HUD) -> nudge the left stick to wake it; 0 = off
    # Camera reset: hold R3 (look back) for about 0.3 s or more, then release -> GTA's chase camera returns behind the car (0.15 s measured too short, no effect).
    # Done automatically on engage, when the minimap shows the camera is off-center, and on low-speed perception loss; needs rpbridge --allow-buttons to allow R3 (0x0800)
    camera_reset_r3: bool = True
    camera_reset_hold_s: float = 0.4
    camera_reset_settle_s: float = 0.6  # after release, wait for the camera to swing back and the picture to settle (hold steering, no throttle)
    camera_reset_min_interval_s: float = 3.0
    camera_reset_max_speed: float = 3.0  # auto reset for off-center camera / perception loss only at low speed (m/s)


def _apply(obj: Any, data: dict[str, Any], path: str = "") -> None:
    fields = {f.name: f for f in dataclasses.fields(obj)}
    for k, v in data.items():
        if k not in fields:
            # Typos used to print one line and carry on with the default (setting silently had no effect) -> raise, with the closest name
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
            setattr(obj, k, type(cur)(v))  # e.g. TOML gives 14 for a float field
        else:
            setattr(obj, k, v)


def load_config(path: str | Path | list | tuple | None = None, overrides: dict[str, Any] | None = None) -> AppConfig:
    """Load configs/default.toml, then layer each path in order (one or more, e.g. local.toml, gta6_highway.toml), then command-line overrides."""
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
        print(f"[config] loaded G(v) table {gf}", file=sys.stderr)
    return cfg


def resolve(p: str | Path) -> Path:
    """Relative paths are resolved against the project root."""
    p = Path(p).expanduser()
    return p if p.is_absolute() else ROOT / p
