#!/usr/bin/env python3
"""opbridge 執行設定（profile）：來源鏡頭、虛擬相機、openpilot 幾何參數、模擬器鏡頭的單一來源。

  gta          GTA6 追尾鏡頭直接送（自己的車在畫面裡 → radard 過濾近距「前車」）
  gta-vcam     GTA6 追尾鏡頭 → 虛擬相機（擋風玻璃位置）；畫面裡沒有自己的車
  sim / sim-vcam / sim-hood    內建模擬器（預設鏡頭／虛擬相機／引擎蓋鏡頭）
  simgta / simgta-vcam         模擬器用 GTA6 的追尾鏡頭幾何（離地 3.1 m、車後 9.6 m、俯角 9.3°）

launch_op.sh 以 OPGTA6_PROFILE 選 profile → 設 openpilot 的環境變數，並寫 ~/.config/openpilot-gta6/op_profile.json；
run.py 讀同一個檔：openpilot 跑的 profile 和要開的不一樣就拒絕（避免拿模擬器的校正去開 GTA）。

  python -m opbridge.profiles list
  python -m opbridge.profiles env gta-vcam       # launch_op.sh 用：印 export 指令
  python -m opbridge.profiles sim-args simgta    # 啟動模擬器用：印 opgta6.sim 參數
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from opgta6.paths import config_dir  # noqa: E402
from opbridge.frames import ChaseCam, VCamSpec, VirtualCamera  # noqa: E402

STATE = config_dir() / "op_profile.json"
SIM_SHM, SIM_CMD_PORT, SIM_TELEM_PORT, SIM_GT_PORT = "opgta6_sim", 47101, 47102, 47103
# 模擬器的車（opgta6/sim/render.py _draw_car）：車廂、下車身（相對車身中心：x0, x1, 半寬, 高；略放大）
SIM_BOXES = ((-1.5, 1.1, 0.9, 1.5), (-2.35, 2.35, 1.0, 1.0))
GTA_CONFIGS = ("configs/default.toml", "configs/local.toml")


@dataclass(frozen=True)
class Profile:
    name: str
    configs: tuple[str, ...]
    vcam: VCamSpec | None = None
    sim: bool = False
    ego_front_m: float = 2.65  # 車身中心到前保險桿
    ego_boxes: tuple = VirtualCamera.EGO_BOXES
    src_pitch_deg: float | None = None  # 虛擬相機的起始追尾鏡頭俯角（None = config）；之後由線上校正修
    # openpilot 的 steerActuatorDelay（發布的橫向延遲 = 這個 + 0.2；modeld 再加約 0.2 → action_t）。
    # 每台「車」不同，跟 openpilot 每個車型一樣：opbridge/fit.py 量「搖桿 → 鏡頭偏航率」的總延遲 L，取 L − 0.4。
    # GTA6 1.1–1.2 s（2026-11-21 使用者 22 分鐘輔助駕駛：1.10 s）→ 0.8；模擬器 0.85 s（2026-11-21 R30 彎那趟）→ 0.45。
    # 模擬器用 GTA 的 0.8 → openpilot 早 0.35 s 轉進彎（10 m/s 早 3–4 m），R30 彎切進內側車道就留在那裡
    steer_delay_s: float = 0.8
    note: str = ""

    def chase(self) -> ChaseCam:
        from opgta6.app.config import load_config

        pc = load_config([ROOT / c for c in self.configs]).perception
        return ChaseCam(hfov_deg=pc.cam_hfov_deg, height_m=pc.cam_height_m, pitch_deg=pc.cam_pitch_deg, x_m=pc.cam_x_m)

    def cam_x_m(self) -> float:
        """送進 openpilot 的相機（追尾、引擎蓋或虛擬）相對車身中心的位置（前正）。"""
        return self.vcam.x_m if self.vcam else self.chase().x_m

    def ego_x_m(self) -> float:
        """車身中心在 openpilot 模型座標（原點 = 相機）的 x。"""
        return -self.cam_x_m()

    def op_env(self) -> dict[str, str]:
        cam = self.chase()
        cam_x = self.cam_x_m()
        pitch = self.vcam.pitch_deg if self.vcam else cam.pitch_deg
        radar_to_camera = self.ego_front_m - cam_x
        ego_in_view = self.vcam is None and cam_x < 0  # 只有追尾鏡頭直接送時，自己的車才會被當成前車
        lead_min_x = radar_to_camera + 2.0 if ego_in_view else 0.0
        return {"OPGTA6_PROFILE": self.name, "OPGTA6_PC_FOCAL": f"{cam.focal:.1f}", "OPGTA6_PITCH_DEG": f"{pitch:.2f}",
                "OPGTA6_RADAR_TO_CAMERA": f"{radar_to_camera:.2f}", "OPGTA6_LEAD_MIN_X": f"{lead_min_x:.2f}",
                "OPGTA6_STEER_DELAY_PROFILE": f"{self.steer_delay_s:.2f}"}

    def sim_camera(self) -> str:
        cam = self.chase()
        if cam.x_m >= 0:
            return "hood"
        return f"chase:h={cam.height_m:g},back={-cam.x_m:g},pitch={cam.pitch_deg:g},hfov={cam.hfov_deg:g}"

    def sim_args(self) -> list[str]:
        return ["--res", "1920x1080", "--camera", self.sim_camera(), "--shm", SIM_SHM, "--cmd-port", str(SIM_CMD_PORT),
                "--telem-port", str(SIM_TELEM_PORT), "--gt-port", str(SIM_GT_PORT)]


SIM_STEER_DELAY = 0.45  # 見 Profile.steer_delay_s
VCAM = VCamSpec(x_m=1.0, height_m=1.5, pitch_deg=0.0)  # 模擬器：1.5 m 直路 RMS 0.12–0.16 m（2.2 m：0.27–0.53；3.1 m 失敗）
PROFILES: dict[str, Profile] = {p.name: p for p in (
    Profile("gta", GTA_CONFIGS, note="GTA6 chase cam as-is"),
    # GTA 的追尾鏡頭俯角每台車不同（2026-11-20 錄影：消失點／模型路面坡度量到 5.4–7.4°，config 的 9.3° 偏大）；
    # 假設太大的傷害遠大於太小（模擬器 +1°：車道置中 96% → 64%；−1°：100%）→ 從 6.5° 起，線上校正再修
    Profile("gta-vcam", GTA_CONFIGS, VCAM, src_pitch_deg=6.5, note="GTA6 chase cam -> virtual windshield camera"),
    Profile("sim", ("configs/default.toml",), sim=True, ego_front_m=2.3, ego_boxes=SIM_BOXES, steer_delay_s=SIM_STEER_DELAY),
    Profile("sim-vcam", ("configs/default.toml",), VCAM, sim=True, ego_front_m=2.3, ego_boxes=SIM_BOXES, steer_delay_s=SIM_STEER_DELAY),
    Profile("sim-hood", ("configs/default.toml", "configs/sim_hood.toml"), sim=True, ego_front_m=2.3, ego_boxes=SIM_BOXES, steer_delay_s=SIM_STEER_DELAY),
    Profile("simgta", ("configs/default.toml", "configs/sim_gta.toml"), sim=True, ego_front_m=2.3, ego_boxes=SIM_BOXES, steer_delay_s=SIM_STEER_DELAY),
    Profile("simgta-vcam", ("configs/default.toml", "configs/sim_gta.toml"), VCAM, sim=True, ego_front_m=2.3, ego_boxes=SIM_BOXES, steer_delay_s=SIM_STEER_DELAY),
)}


def get(name: str) -> Profile:
    if name not in PROFILES:
        raise SystemExit(f"[opbridge] unknown profile '{name}' (available: {', '.join(PROFILES)})")
    return PROFILES[name]


def write_state(name: str, pid: int) -> None:
    p = get(name)
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps({"profile": name, "pid": pid, "env": p.op_env(),
                                 "model": os.environ.get("OPGTA6_MODEL", "small")}, indent=1))


def running() -> dict | None:
    """目前在跑的 openpilot（launch_op.sh）用的 profile；沒在跑則 None。"""
    try:
        st = json.loads(STATE.read_text())
        os.kill(int(st["pid"]), 0)
    except (OSError, ValueError, KeyError):
        return None
    return st


def main(argv: list[str]) -> None:
    if not argv or argv[0] == "list":
        for p in PROFILES.values():
            print(f"{p.name:12s} {'sim ' if p.sim else 'live'} vcam={p.vcam} {p.note}")
        return
    cmd, name = argv[0], argv[1]
    if cmd == "env":
        for k, v in get(name).op_env().items():
            print(f"export {k}={v}")
    elif cmd == "sim-args":
        print(" ".join(get(name).sim_args()))
    elif cmd == "write-state":
        write_state(name, int(argv[2]))
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main(sys.argv[1:])
