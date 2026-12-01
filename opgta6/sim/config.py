"""Simulator settings and command-line arguments."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field

from .. import protocol as P
from .course import DEFAULT_START_S
from .vehicle import VehicleParams

GT_PORT = 47003


@dataclass
class SimConfig:
    width: int = 1280
    height: int = 720
    camera: str = "chase"  # chase | hood
    input_delay_ms: float = 100.0  # game input processing delay (30 fps game)
    pipeline_delay_ms: float = 60.0  # Remote Play encode / transmit / decode
    game_fps: float = 30.0  # game render frame rate
    publish_fps: float = 60.0  # stream frame rate (repeated frames)
    physics_hz: float = 120.0  # physics step (an integer multiple of the game frame rate)
    telem_hz: float = 100.0
    shm: str = P.SHM_DEFAULT_NAME
    host: str = P.DEFAULT_HOST
    cmd_port: int = P.CMD_PORT
    telem_port: int = P.TELEM_PORT
    gt_host: str = P.DEFAULT_HOST
    gt_port: int = GT_PORT
    show: bool = False
    show_scale: float = 1.0
    seed: int = 0
    npc: int = 6
    duration: float | None = None  # simulated seconds; None = until Ctrl-C / Esc
    start_s: float = DEFAULT_START_S
    start_lane: int = 0
    start_speed: float = 0.0
    auto_reset: bool = False
    button_whitelist: int = 0
    texture: bool = True
    vehicle: dict[str, float] = field(default_factory=dict)  # VehicleParams overrides
    blocks: list[tuple[float, float, float, float, float]] = field(default_factory=list)  # static obstacles (WorldConfig.blocks)
    quiet: bool = False
    status_every_s: float = 5.0

    def vehicle_params(self) -> VehicleParams:
        return VehicleParams().replace(**self.vehicle)


def _res(s: str) -> tuple[int, int]:
    try:
        w, h = s.lower().split("x")
        w, h = int(w), int(h)
    except ValueError:
        raise argparse.ArgumentTypeError(f"resolution must be WxH, e.g. 1280x720: {s}") from None
    if w <= 0 or h <= 0 or w % 2 or h % 2:
        raise argparse.ArgumentTypeError("width and height must be positive even numbers (NV12)")
    if w > P.SHM_DEFAULT_MAX_W * 2 or h > P.SHM_DEFAULT_MAX_H * 2:
        raise argparse.ArgumentTypeError("resolution too large")
    return w, h


def _camera(s: str) -> str:
    from .camera import CameraSpec

    try:
        CameraSpec.by_name(s)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None
    return s


def _block(s: str) -> tuple[float, float, float, float, float]:
    """ahead,lateral[,length,width,height] (m; lateral positive left, relative to the starting lane center). Default is a 0.8 x 0.8 x 1.0 concrete block."""
    try:
        v = [float(x) for x in s.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"format must be ahead,lateral[,length,width,height]: {s}") from None
    if len(v) not in (2, 5):
        raise argparse.ArgumentTypeError(f"need 2 or 5 numbers: {s}")
    return (v[0], v[1], 0.8, 0.8, 1.0) if len(v) == 2 else tuple(v)  # type: ignore[return-value]


def _kv(s: str) -> tuple[str, float]:
    if "=" not in s:
        raise argparse.ArgumentTypeError(f"format must be NAME=VALUE: {s}")
    k, v = s.split("=", 1)
    k = k.strip()
    if k not in VehicleParams.field_names():
        raise argparse.ArgumentTypeError(f"unknown vehicle parameter {k}; available: {', '.join(VehicleParams.field_names())}")
    try:
        return k, float(v)
    except ValueError:
        raise argparse.ArgumentTypeError(f"bad number: {s}") from None


def build_parser() -> argparse.ArgumentParser:
    d = SimConfig()
    ap = argparse.ArgumentParser(
        prog="python -m opgta6.sim",
        description="Closed-loop simulator: replaces PS5 + GTA + rpbridge (same shared-memory frame ring and UDP protocol).",
    )
    ap.add_argument("--res", type=_res, default=(d.width, d.height), help="frame resolution WxH (default 1280x720)")
    ap.add_argument("--camera", type=_camera, default=d.camera,
                    help="chase or hood camera: chase | hood, with optional geometry overrides chase:h=3.1,back=9.6,pitch=9.3,hfov=70")
    ap.add_argument("--input-delay-ms", type=float, default=d.input_delay_ms, help="command-to-effect delay (default 100)")
    ap.add_argument("--pipeline-delay-ms", type=float, default=d.pipeline_delay_ms, help="Remote Play pipeline delay (default 60)")
    ap.add_argument("--game-fps", type=float, default=d.game_fps, help="game render frame rate (default 30)")
    ap.add_argument("--publish-fps", type=float, default=d.publish_fps, help="frame publish rate (default 60, repeated frames)")
    ap.add_argument("--physics-hz", type=float, default=d.physics_hz, help="physics step rate (default 120)")
    ap.add_argument("--shm", default=d.shm, help=f"shared memory name (default {d.shm})")
    ap.add_argument("--host", default=d.host, help="address for command input and telemetry destination")
    ap.add_argument("--cmd-port", type=int, default=d.cmd_port, help=f"command UDP port (default {d.cmd_port})")
    ap.add_argument("--telem-port", type=int, default=d.telem_port, help=f"telemetry UDP port (default {d.telem_port})")
    ap.add_argument("--gt-host", default=d.gt_host, help="ground-truth JSON destination address")
    ap.add_argument("--gt-port", type=int, default=d.gt_port, help=f"ground-truth JSON UDP port (default {d.gt_port})")
    ap.add_argument("--show", action="store_true", help="open a preview window (keyboard W/S/A/D as the human controller, R reset, Esc quit)")
    ap.add_argument("--show-scale", type=float, default=d.show_scale, help="preview window scale")
    ap.add_argument("--seed", type=int, default=d.seed, help="random seed (NPCs)")
    ap.add_argument("--npc", type=int, default=d.npc, help=f"number of NPC cars (default {d.npc})")
    ap.add_argument("--duration", type=float, default=None, help="quit after this many simulated seconds")
    ap.add_argument("--start-s", type=float, default=d.start_s, help="start position along the course (m)")
    ap.add_argument("--start-lane", type=int, default=d.start_lane, choices=[0, 1], help="starting lane (0 = rightmost)")
    ap.add_argument("--start-speed", type=float, default=d.start_speed, help="starting speed (m/s)")
    ap.add_argument("--auto-reset", action="store_true", help="return to the right lane automatically after a collision or more than 3 s off road")
    ap.add_argument("--button-whitelist", type=lambda s: int(s, 0), default=d.button_whitelist, help="button mask the autopilot may press (default 0)")
    ap.add_argument("--no-texture", action="store_true", help="disable ground texture (saves CPU)")
    ap.add_argument("--veh", type=_kv, action="append", default=[], metavar="NAME=VALUE", help="override a VehicleParams field; repeatable")
    ap.add_argument("--block", type=_block, action="append", default=[], metavar="AHEAD,LAT[,L,W,H]",
                    help="static obstacle (concrete block, not recognized by YOLO): meters ahead of the start, lateral offset from the starting lane center (left positive); repeatable")
    ap.add_argument("--quiet", action="store_true", help="don't print periodic status")
    ap.add_argument("--status-every", type=float, default=d.status_every_s, help="print a status line every N seconds (default 5)")
    return ap


def config_from_args(argv: list[str] | None = None) -> SimConfig:
    a = build_parser().parse_args(argv)
    return SimConfig(
        width=a.res[0],
        height=a.res[1],
        camera=a.camera,
        input_delay_ms=a.input_delay_ms,
        pipeline_delay_ms=a.pipeline_delay_ms,
        game_fps=a.game_fps,
        publish_fps=a.publish_fps,
        physics_hz=a.physics_hz,
        shm=a.shm,
        host=a.host,
        cmd_port=a.cmd_port,
        telem_port=a.telem_port,
        gt_host=a.gt_host,
        gt_port=a.gt_port,
        show=a.show,
        show_scale=a.show_scale,
        seed=a.seed,
        npc=a.npc,
        duration=a.duration,
        start_s=a.start_s,
        start_lane=a.start_lane,
        start_speed=a.start_speed,
        auto_reset=a.auto_reset,
        button_whitelist=a.button_whitelist,
        texture=not a.no_texture,
        vehicle=dict(a.veh),
        blocks=list(a.block),
        quiet=a.quiet,
        status_every_s=max(0.5, a.status_every),
    )
