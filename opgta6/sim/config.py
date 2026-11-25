"""模擬器設定與命令列參數。"""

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
    input_delay_ms: float = 100.0  # 遊戲輸入處理延遲（30 fps 遊戲）
    pipeline_delay_ms: float = 60.0  # Remote Play 編碼／傳輸／解碼
    game_fps: float = 30.0  # 遊戲渲染影格率
    publish_fps: float = 60.0  # 串流影格率（重複影格）
    physics_hz: float = 120.0  # 物理步進（取遊戲影格率的整數倍）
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
    duration: float | None = None  # 模擬秒數；None = 直到 Ctrl-C／Esc
    start_s: float = DEFAULT_START_S
    start_lane: int = 0
    start_speed: float = 0.0
    auto_reset: bool = False
    button_whitelist: int = 0
    texture: bool = True
    vehicle: dict[str, float] = field(default_factory=dict)  # VehicleParams 覆寫
    blocks: list[tuple[float, float, float, float, float]] = field(default_factory=list)  # 靜止障礙物（WorldConfig.blocks）
    quiet: bool = False
    status_every_s: float = 5.0

    def vehicle_params(self) -> VehicleParams:
        return VehicleParams().replace(**self.vehicle)


def _res(s: str) -> tuple[int, int]:
    try:
        w, h = s.lower().split("x")
        w, h = int(w), int(h)
    except ValueError:
        raise argparse.ArgumentTypeError(f"解析度格式應為 WxH，例如 1280x720：{s}") from None
    if w <= 0 or h <= 0 or w % 2 or h % 2:
        raise argparse.ArgumentTypeError("寬高必須為正偶數（NV12）")
    if w > P.SHM_DEFAULT_MAX_W * 2 or h > P.SHM_DEFAULT_MAX_H * 2:
        raise argparse.ArgumentTypeError("解析度太大")
    return w, h


def _camera(s: str) -> str:
    from .camera import CameraSpec

    try:
        CameraSpec.by_name(s)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None
    return s


def _block(s: str) -> tuple[float, float, float, float, float]:
    """前方距離,橫向[,長,寬,高]（m；橫向左正，相對起始車道中心）。預設 0.8 × 0.8 × 1.0 的水泥墩。"""
    try:
        v = [float(x) for x in s.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"格式應為 前方距離,橫向[,長,寬,高]：{s}") from None
    if len(v) not in (2, 5):
        raise argparse.ArgumentTypeError(f"要 2 或 5 個數字：{s}")
    return (v[0], v[1], 0.8, 0.8, 1.0) if len(v) == 2 else tuple(v)  # type: ignore[return-value]


def _kv(s: str) -> tuple[str, float]:
    if "=" not in s:
        raise argparse.ArgumentTypeError(f"格式應為 名稱=值：{s}")
    k, v = s.split("=", 1)
    k = k.strip()
    if k not in VehicleParams.field_names():
        raise argparse.ArgumentTypeError(f"未知的車輛參數 {k}；可用：{', '.join(VehicleParams.field_names())}")
    try:
        return k, float(v)
    except ValueError:
        raise argparse.ArgumentTypeError(f"數值錯誤：{s}") from None


def build_parser() -> argparse.ArgumentParser:
    d = SimConfig()
    ap = argparse.ArgumentParser(
        prog="python -m opgta6.sim",
        description="閉迴路模擬器：取代 PS5＋GTA＋rpbridge（同一份共享記憶體影格環與 UDP 協定）。",
    )
    ap.add_argument("--res", type=_res, default=(d.width, d.height), help="影格解析度 WxH（預設 1280x720）")
    ap.add_argument("--camera", type=_camera, default=d.camera,
                    help="追尾鏡頭或引擎蓋鏡頭：chase | hood，可加幾何覆寫 chase:h=3.1,back=9.6,pitch=9.3,hfov=70")
    ap.add_argument("--input-delay-ms", type=float, default=d.input_delay_ms, help="指令生效延遲（預設 100）")
    ap.add_argument("--pipeline-delay-ms", type=float, default=d.pipeline_delay_ms, help="Remote Play 管線延遲（預設 60）")
    ap.add_argument("--game-fps", type=float, default=d.game_fps, help="遊戲渲染影格率（預設 30）")
    ap.add_argument("--publish-fps", type=float, default=d.publish_fps, help="影格發佈率（預設 60，重複影格）")
    ap.add_argument("--physics-hz", type=float, default=d.physics_hz, help="物理步進頻率（預設 120）")
    ap.add_argument("--shm", default=d.shm, help=f"共享記憶體名稱（預設 {d.shm}）")
    ap.add_argument("--host", default=d.host, help="指令接收與遙測目的地位址")
    ap.add_argument("--cmd-port", type=int, default=d.cmd_port, help=f"指令 UDP 埠（預設 {d.cmd_port}）")
    ap.add_argument("--telem-port", type=int, default=d.telem_port, help=f"遙測 UDP 埠（預設 {d.telem_port}）")
    ap.add_argument("--gt-host", default=d.gt_host, help="真值 JSON 目的地位址")
    ap.add_argument("--gt-port", type=int, default=d.gt_port, help=f"真值 JSON UDP 埠（預設 {d.gt_port}）")
    ap.add_argument("--show", action="store_true", help="開預覽視窗（鍵盤 W/S/A/D 當人類手把、R 重設、Esc 結束）")
    ap.add_argument("--show-scale", type=float, default=d.show_scale, help="預覽視窗縮放")
    ap.add_argument("--seed", type=int, default=d.seed, help="亂數種子（NPC）")
    ap.add_argument("--npc", type=int, default=d.npc, help=f"NPC 車數（預設 {d.npc}）")
    ap.add_argument("--duration", type=float, default=None, help="模擬秒數後自動結束")
    ap.add_argument("--start-s", type=float, default=d.start_s, help="起點沿賽道距離（m）")
    ap.add_argument("--start-lane", type=int, default=d.start_lane, choices=[0, 1], help="起始車道（0 = 最右）")
    ap.add_argument("--start-speed", type=float, default=d.start_speed, help="起始速度（m/s）")
    ap.add_argument("--auto-reset", action="store_true", help="碰撞或路外超過 3 s 自動回到右車道")
    ap.add_argument("--button-whitelist", type=lambda s: int(s, 0), default=d.button_whitelist, help="自動駕駛可按的按鈕遮罩（預設 0）")
    ap.add_argument("--no-texture", action="store_true", help="關閉地面紋理（較省 CPU）")
    ap.add_argument("--veh", type=_kv, action="append", default=[], metavar="NAME=VALUE", help="覆寫 VehicleParams 欄位，可重複")
    ap.add_argument("--block", type=_block, action="append", default=[], metavar="AHEAD,LAT[,L,W,H]",
                    help="靜止障礙物（水泥墩，YOLO 認不得）：起點前方幾公尺、相對起始車道中心的橫向（左正），可重複")
    ap.add_argument("--quiet", action="store_true", help="不印週期性狀態")
    ap.add_argument("--status-every", type=float, default=d.status_every_s, help="每幾秒印一行狀態（預設 5）")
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
