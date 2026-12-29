#!/usr/bin/env python3
"""opbridge run settings (profiles): single source for the source
camera, virtual camera, openpilot geometry params and simulator camera.

  gta          GTA6 chase camera fed directly (own car is in the frame → radard filters close "leads")
  gta-vcam     GTA6 chase camera → virtual camera (windshield position); own car not in the frame
  sim / sim-vcam / sim-hood    built-in simulator (default camera / virtual camera / hood camera)
  simgta / simgta-vcam         simulator with GTA6 chase camera geometry (3.1 m high, 9.6 m behind the car, pitch down 9.3°)

launch_op.sh picks a profile with OPGTA6_PROFILE → sets openpilot's
env vars and writes ~/.config/openpilot-gta6/op_profile.json;
run.py reads the same file and refuses if openpilot runs a different
profile than requested (so simulator calibration never drives GTA).

  python -m opbridge.profiles list
  python -m opbridge.profiles env gta-vcam       # for launch_op.sh: print export commands
  python -m opbridge.profiles sim-args simgta    # for starting the simulator: print opgta6.sim args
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

from opgta6 import protocol  # noqa: E402
from opgta6.paths import config_dir  # noqa: E402
from opbridge.frames import ChaseCam, VCamSpec, VirtualCamera  # noqa: E402

STATE = config_dir() / "op_profile.json"
SIM_SHM, SIM_CMD_PORT, SIM_TELEM_PORT, SIM_GT_PORT = "opgta6_sim", 47101, 47102, 47103
# simulator car (opgta6/sim/render.py _draw_car): cabin, lower body (relative
# to car body center: x0, x1, half width, height; slightly enlarged)
SIM_BOXES = ((-1.5, 1.1, 0.9, 1.5), (-2.35, 2.35, 1.0, 1.0))
GTA_CONFIGS = ("configs/default.toml", "configs/local.toml")


@dataclass(frozen=True)
class Profile:
    name: str
    configs: tuple[str, ...]
    vcam: VCamSpec | None = None
    sim: bool = False
    ego_front_m: float = 2.65  # car body center to front bumper
    ego_boxes: tuple = VirtualCamera.EGO_BOXES
    # starting chase camera pitch for the virtual camera (None = config); online calibration corrects it later
    src_pitch_deg: float | None = None
    # openpilot steerActuatorDelay. openpilot 1.0 adds 0.2 s (lateralDelay) and 0.075 s (modeld) and asks the model for the
    # turn it wants that far ahead, so this has to be the measured delay "stick -> the car really turns" - 0.2.
    # GTA6: 0.76 s from the small stick to the turn of the road picture (2026-12-28, 158 recorded drives) -> 0.55. The old
    # 0.8 asked for the turn of 1.075 s ahead: the car turned into and out of curves too early.
    # Simulator: 0.50 s -> 0.30 (2026-12-28; 0.24 s too much there: centred 84 instead of 93 % of the time).
    steer_delay_s: float = 0.55
    # Speed scale (= true chase camera height / the configuration's) of the vehicle all distances were tuned with. 0.80 = the small
    # car; another vehicle's chase camera is moved by its own scale / this one (opbridge/camheight.py)
    ref_scale: float = 1.0
    note: str = ""

    def chase(self) -> ChaseCam:
        from opgta6.app.config import load_config

        pc = load_config([ROOT / c for c in self.configs]).perception
        return ChaseCam(hfov_deg=pc.cam_hfov_deg, height_m=pc.cam_height_m, pitch_deg=pc.cam_pitch_deg, x_m=pc.cam_x_m)

    def cam_x_m(self) -> float:
        """Position of the camera fed to openpilot (chase, hood or
        virtual) relative to the car body center (forward positive)."""
        return self.vcam.x_m if self.vcam else self.chase().x_m

    def ego_x_m(self) -> float:
        """x of the car body center in openpilot model coordinates (origin = camera)."""
        return -self.cam_x_m()

    def op_env(self) -> dict[str, str]:
        cam = self.chase()
        cam_x = self.cam_x_m()
        pitch = self.vcam.pitch_deg if self.vcam else cam.pitch_deg
        radar_to_camera = self.ego_front_m - cam_x
        # own car is mistaken for a lead only when the chase camera is fed directly
        ego_in_view = self.vcam is None and cam_x < 0
        lead_min_x = radar_to_camera + 2.0 if ego_in_view else 0.0
        return {"OPGTA6_PROFILE": self.name, "OPGTA6_PC_FOCAL": f"{cam.focal:.1f}", "OPGTA6_PITCH_DEG": f"{pitch:.2f}",
                "OPGTA6_RADAR_TO_CAMERA": f"{radar_to_camera:.2f}", "OPGTA6_LEAD_MIN_X": f"{lead_min_x:.2f}",
                "OPGTA6_STEER_DELAY_PROFILE": f"{self.steer_delay_s:.2f}"}

    def sim_camera(self) -> str:
        cam = self.chase()
        if cam.x_m >= 0:
            return "hood"
        return f"chase:h={cam.height_m:g},back={-cam.x_m:g},pitch={cam.pitch_deg:g},hfov={cam.hfov_deg:g},tau={SIM_CAM_LAG_S:g}"

    @property
    def telem_port(self) -> int:
        """Where the state of the physical controller arrives. A program that binds a port stops the one that holds it, so the
        simulator and the console must not share one."""
        return SIM_TELEM_PORT if self.sim else protocol.TELEM_PORT

    @property
    def co_scale(self) -> float:
        """What openpilot reads as its speed / the true speed. In the simulator, whose camera is known exactly, its model reads 0.94
        (2026-12-29, two runs: 0.936, 0.948). The configuration takes GTA's chase camera for 1 / ref_scale higher than it is, so
        everything looks that much larger and faster: 0.94 / 0.80 = 1.17, as measured on 18 recorded drives (1.166). Following the
        scale learned from the GPS distance instead brings its noise in: mean error 3.0 -> 3.6 km/h."""
        return 0.94 / self.ref_scale

    def sim_args(self) -> list[str]:
        return ["--res", "1920x1080", "--camera", self.sim_camera(), "--shm", SIM_SHM, "--cmd-port", str(SIM_CMD_PORT),
                "--telem-port", str(SIM_TELEM_PORT), "--gt-port", str(SIM_GT_PORT)]


SIM_STEER_DELAY = 0.30  # see Profile.steer_delay_s
# How far the simulator's chase camera turns behind the car in a curve (s). Measured in GTA6 on 2026-12-27: the direction of
# travel that openpilot's model itself feels, 15 curves of recorded drives: 0.09 s (95 %: 0.05-0.13). The minimap arrow shows
# 0.40 s in 248 drives, but turning the picture by that much makes the model ask for too little (0.90x the real turn instead
# of 1.06x): the arrow is the car's nose, not its direction of travel. With the simulator's own 0.25 s the car cut a 300 m
# curve 0.68 m to the inside instead of 0.41 m.
SIM_CAM_LAG_S = 0.1
# simulator: 1.5 m straight-road RMS 0.12–0.16 m (2.2 m: 0.27–0.53; 3.1 m fails)
VCAM = VCamSpec(x_m=1.0, height_m=1.5, pitch_deg=0.0)
PROFILES: dict[str, Profile] = {p.name: p for p in (
    Profile("gta", GTA_CONFIGS, note="GTA6 chase cam as-is"),
    # GTA chase camera pitch varies by car (2026-11-20 recordings: vanishing point
    # / model road slope measured 5.4–7.4°; the config's 9.3° is too large);
    # assuming too much hurts far more than too little (simulator +1°: lane centering
    # 96% → 64%; −1°: 100%) → start at 6.5°, online calibration corrects it
    Profile("gta-vcam", GTA_CONFIGS, VCAM, src_pitch_deg=6.5, ref_scale=0.80, note="GTA6 chase cam -> virtual windshield camera"),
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
    """Profile used by the running openpilot (launch_op.sh); None if not running."""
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
