#!/usr/bin/env python3
"""GTA6 ⇄ openpilot adapter (runs in openpilot's venv; start openpilot first with opbridge/launch_op.sh).

Follows the structure of openpilot/tools/sim/bridge/common.py, with the "simulator" swapped for GTA6:
  Camera thread 20 Hz: rpbridge shared memory (or a recording) → 1928×1208
  NV12 → VisionIPC; optical flow on the same frame → speed, yaw rate
  Vehicle thread 100 Hz: openpilot's SimulatedCar (Civic 2022 CAN, pandaStates)
  Main loop 100 Hz: openpilot's SimulatedSensors (IMU, GPS, driver monitoring), auto-engage, cruise speed,
                 carControl.actuators (curvature, accel) → left stick and R2 / L2 (sent only with --drive)
Usage (opbridge/run.sh sets up the venv and PYTHONPATH):
  opbridge/run.sh --replay logs/drive_xxx     open loop: recording → openpilot, outputs logged only
  opbridge/run.sh --live                      open loop: live frames, no controller output
  opbridge/run.sh --live --drive              closed loop: openpilot drives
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
from opgta6.ipc.stopflag import StopFlag  # noqa: E402
from opgta6.protocol import BTN_CIRCLE, BTN_CROSS, CMD_AUTOPILOT, Pad  # noqa: E402
from opgta6.vision.camera_model import CameraModel  # noqa: E402
from opgta6.vision.flow import FlowSpeedEstimator  # noqa: E402
from opbridge.actuators import (  # noqa: E402
    ActuatorConfig, ActuatorMapper, FlowDoubt, SpeedPredictor, SpeedTracker, yaw_to_steering_deg,
)
from opbridge import profiles  # noqa: E402
from opbridge.aeb import Aeb, ParkedObstacleHandoff, SameObstacle  # noqa: E402
from opbridge.autopitch import AutoPitch  # noqa: E402
from opbridge.egocar import EgoCarFinder, StartPlace  # noqa: E402
from opbridge.engage import BUTTONS as ARM_BUTTONS, EngageSwitch  # noqa: E402
from opbridge.fuel import FuelLight  # noqa: E402
from opbridge.hud import ADVISOR_PORT, HudSender, ViewSender  # noqa: E402
from opbridge.leadveto import LeadVeto, write_veto  # noqa: E402
from opbridge.minimap_dest import OffRoad  # noqa: E402
from opbridge.navinstr import DistCheck  # noqa: E402
from opbridge.crossing import CrossTraffic, SideHold  # noqa: E402
from opbridge.oncoming import OncomingSide, oncoming_speed  # noqa: E402
from opbridge.picrate import PictureRate  # noqa: E402
from opbridge.opready import wait_until_ready  # noqa: E402
from opbridge.routeodo import RouteSpeedGuard, TrueSpeedRatio, SpeedScaleCalibrator, load_body, load_own_box, load_ratio, load_scale, stored  # noqa: E402
from opbridge.camheight import CameraHeight, geometry  # noqa: E402
from opbridge.settings import DEFAULT_FILES, Settings, SettingsError  # noqa: E402
from opbridge.redlight import LIGHT_M, GreenLight  # noqa: E402
from opbridge.sideroad import SideRoad  # noqa: E402
from opbridge.supervisor import (  # noqa: E402
    BendAway,
    BlindBesideRoute,
    CrawlStop,
    JustTurned,
    PastCorner,
    LostLane,
    NoProgress,
    PassingTraffic,
    RedHold,
    RouteSide,
    SteadyLine,
    StandsUnderBrake,
    StoppedNoLane,
    StopWish,
    YellowAndLine,
    line_beside,
    route_shift,
    keep_explains,
)
from opbridge.mapscale import SCALE, MapScale  # noqa: E402
from opbridge.mapstart import MapStart  # noqa: E402
from opbridge.turnassist import (ForwardEnd, KeepAssist, RouteFollower, TurnAssist, corner_ahead,  # noqa: E402
                                 )
from opbridge.frames import ChaseCam, FramePacker, VirtualCamera  # noqa: E402
from opbridge.steerid import GainAdapter, GainMemory, SteerId, TurnLoop, gain_key  # noqa: E402
from opgta6.paths import config_dir  # noqa: E402
from opbridge.wrongway import LeftYellow, WrongWay, left_line_is_yellow  # noqa: E402
from opbridge.state import (MotionEstimator, SpeedCrossCheck, gyro_from_camodo, imu_sensor_vectors,  # noqa: E402
                            rot_pitch)
from opbridge.cli import build_parser, game_deadzone  # noqa: E402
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


# --------------------------------------------------------------------------- frame sources


# --------------------------------------------------------------------------- cruise speed buttons


# --------------------------------------------------------------------------- adapter
class GTA6Bridge(CameraMixin, VisionMixin, NavMixin, CalibMixin, GatesMixin, StuckMixin,
                 DriveMixin, RecorderMixin):
    def __init__(self, args: argparse.Namespace, settings: Settings | None = None) -> None:
        # parameters for every component (configs/opbridge*.toml, --set; hot reload: see opbridge/settings.py)
        self.settings = S = settings if settings is not None else Settings()
        self.sup = S["supervisor"]  # decision timing (opbridge/supervisor.py; hot-reloadable)
        self.args = args
        self.quit = StopFlag()  # asked to end: the car is braked to a stop first, the speed still being measured
        self.exit = threading.Event()  # all threads end
        self.lock = threading.Lock()
        # profile: which one openpilot is running (state file written by launch_op.sh);
        # run.py must use the same one (consistent camera geometry and calibration pitch)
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
        args.op_model = st.get("model", "small")  # OPGTA6_MODEL from launch_op.sh (recorded in args.json for A/B)
        print(f"[opbridge] openpilot driving model: {args.op_model}", flush=True)
        op_env = self.profile.op_env()
        if st.get("env") != op_env:
            raise SystemExit(f"[opbridge] openpilot was started with {st.get('env')} but profile '{name}' now gives {op_env}: "
                             "restart openpilot (opbridge/launch_op.sh) after changing configs/profiles")
        if args.pitch_deg is None:
            args.pitch_deg = float(op_env["OPGTA6_PITCH_DEG"])
        args.game_deadzone = game_deadzone(args.game_deadzone, self.profile.sim)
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
        # x of the car body center in model coordinates: chase camera +9.6 (GTA), virtual camera −1.0
        EGO_X_M = self.profile.ego_x_m()
        if args.src_pitch is None and self.profile.vcam is not None:
            args.src_pitch = self.profile.src_pitch_deg  # the profile's starting pitch (gta-vcam: 6.5°)
        # starting chase camera pitch (virtual camera + optical-flow speed); online calibration still corrects it later
        if args.src_pitch is not None:
            pc.cam_pitch_deg = float(args.src_pitch)
        self.cam = CameraModel(width=1920, height=1080, hfov_deg=pc.cam_hfov_deg, cam_height_m=pc.cam_height_m,
                               pitch_deg=pc.cam_pitch_deg, x_m=pc.cam_x_m)
        self.flow = FlowSpeedEstimator(cam=self.cam)
        # speed rate-of-change cap 5 m/s² (openpilot asks for at most −3.5 to +2): a flow glitch otherwise turns into a
        # large false acceleration, and excessiveActuation (> 4 or <
        # −7 m/s² for 0.25 s) catching it locks out the whole session
        self.motion = MotionEstimator(median_n=pc.speed_median_n, max_accel=min(5.0, pc.speed_max_accel))
        self.motion_wall_t = 0.0
        self.speed_scale = pc.speed_scale
        # online speed scale calibration: the minimap's remaining route distance serves as an
        # odometer (opbridge/routeodo.py); the value learned last drive is the starting point
        self.odo_q: queue.Queue | None = None
        self.calib: SpeedScaleCalibrator | None = None
        self.route_guard: RouteSpeedGuard | None = None  # catches a speed estimate that is far too low (unlit roads)
        self.true_ratio: TrueSpeedRatio | None = None  # true speed / estimate of this vehicle, for the set speed
        self.route_floor: float | None = None  # the speed the route says we are at least doing (m/s), None = no objection
        if args.speed_calib == "on" and not args.replay and self.profile.vcam is not None:
            self.speed_scale = load_scale(pc.speed_scale, self.profile.name)
            self.calib = SpeedScaleCalibrator(self.speed_scale, S["route_calib"])
            if args.route_speed_guard == "on":
                self.route_guard = RouteSpeedGuard()
                self.true_ratio = TrueSpeedRatio(load_ratio(self.profile.name))
                if self.true_ratio.ratio != 1.0:
                    print(f"[opbridge] true speed was {self.true_ratio.ratio:.2f} x the estimate on the last drive -> set speed "
                          f"{self.true_ratio.set_speed(args.cruise_kph)} km/h until measured again", flush=True)
            print(f"[opbridge] speed scale {self.speed_scale:.3f} (learning from the GPS route distance)", flush=True)
        # How high this vehicle's chase camera is (opbridge/camheight.py). geo_k: its height and distance / the configuration's
        self.cam_height: CameraHeight | None = None
        self.geo_k, self.geo_want = 1.0, None
        self.own_box_saved: tuple | None = None
        if self.calib is not None and S["camera_height"].enabled:
            known = stored(self.profile.name)
            if known is None and self.profile.sim:
                known = self.speed_scale  # the simulator's camera is known exactly
            self.cam_height = CameraHeight(known, S["camera_height"], load_body(self.profile.name))
            if known is not None:
                self.geo_k = geometry(self.speed_scale, self.profile.ref_scale)
            pc.cam_height_m, pc.cam_x_m = pc.cam_height_m * self.geo_k, pc.cam_x_m * self.geo_k
        own = None  # a vehicle with another camera height: start with its own place in the picture, the default boxes are a small car's
        if self.geo_k != 1.0 and args.ego_mask == "auto" and not args.ego_rect and not self.profile.sim:
            own = load_own_box(self.profile.name)
        # navigation turns (opbridge/turnassist.py): read the game GPS
        # turn instructions → slow down → signal → openpilot turn desire
        self.turn = TurnAssist(S["turn"]) if args.turn_assist == "on" else None
        # "keep left / keep right" → openpilot lane change
        self.keep = KeepAssist(S["keep"]) if args.turn_assist == "on" else None
        self.turn_instr: tuple | None = None  # (time, TurnInstr | None)
        self.dist_check = DistCheck()  # holds back distance readings that fall faster than a car drives (blurred digits)
        self.route_cue: tuple | None = None  # (time, minimap route line {dir, to, off} | None)
        # (time, route line in "car-heading coordinates" (N, 2) meters | None): for route following (pure pursuit)
        self.route_xy: tuple | None = None
        self.route_fill = 0.0  # minimap metres from the car to the first drawn route point (RouteFollower fill_m), 0 = not a drawn route
        # the minimap rotates with the camera, not the car heading (the camera lags 15–20° in turns) →
        # use the player arrow angle on the minimap to rotate the route back to car-heading coordinates
        # (time, arrow angle in degrees | None): car heading relative to the camera, right positive
        self.arrow: tuple | None = None
        self.arrow_deg = 0.0  # last arrow angle read (reused when a read occasionally fails)
        self.arrow_pending: float | None = None  # reading that jumped too far: wait for the next one to confirm
        self.cam_bad_since: float | None = None
        # (time, lateral position of the route line beside the car, m): measured while openpilot keeps the lane
        self.line_samples: deque = deque(maxlen=40)
        # for route following: lateral position of the route line
        # relative to our lane (frozen when route following starts)
        self.line_y = 0.0
        self.map_scale = MapScale()  # real metres per configured metre of the minimap
        self.lane_hold = False
        self.odo_n = 0
        # Minimap reader thread: which step it is in since when, and when it last produced a reading. D244 (2026-12-24):
        # no reading for 8.5 s while the car stood (cause unknown, the same pictures read in milliseconds afterwards);
        # the game camera had turned round meanwhile and nothing saw it. Logged and printed so the next stall names its step.
        self.odo_step: tuple[str, float] = ("idle", time.monotonic())
        self.odo_done_t = time.monotonic()
        self.odo_stall_said = -1.0
        self.follow_lost_t: float | None = None
        self.aeb_block_t: float | None = None
        self.same_ob = SameObstacle()  # the wait above only counts while the same thing is in front
        # blocked by a stopped obstacle too long → hand over to route following (opbridge/aeb.py)
        self.parked_ho = ParkedObstacleHandoff()
        # openpilot holds on without a lane and the car gets nowhere → hand over to route following (opbridge/supervisor.py)
        self.no_progress = NoProgress()
        self.route_side = RouteSide()
        self.blind_side = BlindBesideRoute()
        self.bend_away = BendAway()
        self.yellow_and_line = YellowAndLine()
        self.oncoming = OncomingSide(S["oncoming"])  # vehicles coming towards us on our right (opbridge/oncoming.py)
        self.own_v: float | None = None  # our speed, always
        self.oncoming_v: float | None = None  # our speed while the bridge drives; None: do not count passing vehicles
        self.sameway_v: float | None = None  # our speed while the wrong-side latch holds: watch for traffic going our way only
        self.ww_latch_t = -1e9  # when the plain wrong-side rule latched
        self.ww_same_said = False  # printed "not latching: traffic goes our way" for this episode
        self.oncoming_said = False
        self.cross = CrossTraffic(S["crossing"])  # vehicles about to cross our path while the bridge drives (opbridge/crossing.py)
        self.cross_v: float | None = None  # our speed while the bridge follows the route; None: not asked
        self.cross_said = False
        self.side_hold = SideHold(S["side_hold"])  # a vehicle right beside us on the turn side (opbridge/crossing.py, D92)
        self.side_said = False
        self.guard_said = False
        self.handover_t: float | None = None  # route following let go of the car, openpilot not driving yet, since
        self.start_roll_t: float | None = None  # rolling before openpilot's first output, since
        self.route_strip: float | None = None  # widest strip that is not road between us and the GPS line (m)
        self.side_off = False  # handed over by route_side: openpilot waits until the GPS line is close again
        # last time another vehicle was seen nearby in the chase camera (check nothing is alongside before a K-turn)
        self.traffic_t = -1e9
        # last time openpilot was driving (last_active_t is set to now at startup, so it cannot be used for this)
        self.engaged_t = -1e9
        # route behind the car but we are in traffic: drive straight ahead until this time instead of turning around
        self.fwd_until = -1e9
        self.fwd_end = ForwardEnd()  # ends it early once the route is ahead or beside us again
        self.cam_reset_t = -1e9
        self.cam_off_t: float | None = None  # route following: camera off the car's rear since
        # false-lead filter (opbridge/leadveto.py + patches/0007):
        # seam-area leads not confirmed by YOLO → openpilot ignores them
        self.lead_veto = LeadVeto(S["lead_veto"]) if args.lead_veto == "on" else None
        self.veto_x = 0.0
        self.veto_write_t = -1e9
        # disengaged while driving because the lane was lost / camera
        # drifted: brake to a stop until this time (no coasting)
        self.stop_until = -1e9
        self.frozen: tuple[float, float, float] | None = None  # (speed, steering, brake) when the picture froze
        # steering while braking to a stop (last steering before disengaging, slowly returned to center)
        self.stop_steer = 0.0
        self.k_sent = 0.0  # curvature sent to the stick table while openpilot steers (1/m, right positive)
        self.path_curv = 0.0  # current path curvature (1/m, right positive): the AEB corridor bends along it
        self.op_was_active = False
        self.on_foot = False
        self.bike_t = -1e9  # last time the player was seen riding a motorcycle / bicycle
        self.foot_since: float | None = None
        self.veh_since: float | None = None  # since when our own car has been seen continuously while on foot
        self.last_active_t = time.monotonic()  # last engagement (for --exit-on-foot-s)
        self.exit_code = 0  # 3 = early exit from --exit-on-foot-s; 5 = --exit-on-wanted-s (wanted); 6 = --start-from-map failed
        self.wanted_check_t = -1e9
        self.wanted_since: float | None = None  # since when the HUD has shown wanted stars / the red icon
        self.crawl_wait: float | None = None
        self.nav_minimap = None
        self.nav_route = None
        if self.turn is not None:
            from opgta6.vision.minimap import MinimapConfig, MinimapRoute  # noqa: PLC0415

            self.nav_minimap = MinimapConfig.load(ROOT / "configs/minimap_gta6.json")
            self.nav_route = MinimapRoute(self.nav_minimap)
        if self.calib is not None or self.turn is not None:
            self.odo_q = queue.Queue(maxsize=1)  # navigation OCR thread (2 Hz)
        self.mapper = ActuatorMapper(ActuatorConfig(lateral=cfg.lateral, stick_max=cfg.lateral.stick_max,
                                                    pedals=S["pedals"], stick_slew_per_s=args.steer_slew,
                                                    steer_boost=args.steer_boost))
        S.pin("pedals.throttle_max", args.throttle_max, "--throttle-max / [run] throttle_max")
        # The low-speed lateral gate suppresses steering from curvature noise just after moving off. It was 6 m/s until
        # 2026-12-19: below 14 km/h the stick was exactly 0, so in junctions and queues the car went straight whatever
        # openpilot wanted. The present model is calm there: at 4-14 km/h it asks for 0.5 deg/s in the median, 13 deg/s in
        # the 99th percentile (19,637 samples)
        self.mapper.cfg.lat_min_speed = args.lat_min_speed
        # the adapter follows the route line itself (turns at intersections, after a
        # turn until a lane is visible, stopped at an intersection with no visible lane)
        # the stick curve is route following's own measured low-speed curve (lane keeping's
        # steer_curve was measured at high speed; at low speed it oversteers and weaves)
        self.follower = RouteFollower(S["follow"])
        _g = cfg.lateral.gains
        self.follower.lock_scale = lambda v, g=_g, g0=max(_g(0.0), 1e-4): g(v) / g0  # full lock shrinks with speed (D224)
        # this car's steering delay and gain (identified online during route following →
        # route following's delay compensation and full-lock curvature; reset on car change)
        self.steer_id = SteerId(S["steer_id"])
        self.steer_id_reset = False  # vision thread detected a car change → control loop resets
        # online steering gain correction while openpilot is engaged (per speed band; reset on car change)
        self.gain_adapt = GainAdapter(S["gain_adapt"]) if args.lat_gain_adapt == "on" else None
        # the part of the steering error the gain cannot explain: the car pulls to one side
        self.turn_loop = TurnLoop(S["turn_loop"]) if args.lat_turn_loop == "on" else None
        # ... and what was learned on earlier drives, if it looks like the same car
        self.gain_memory = GainMemory(None if self.profile.sim else config_dir() / "steer_gain.json",
                                      gain_key(self.profile.name, args.game_deadzone, self.mapper.cfg.lane_edge_below))
        self.gain_adapt_said: list[float] | None = None
        self.gain_adapt_reset = False
        if own is not None and self.gain_adapt is not None:
            m = S["ego_finder"]
            if self.gain_memory.presume((own[0] + m.margin_x, own[1] + own[4], own[2] - m.margin_x, own[3] - m.margin_bottom), self.gain_adapt):
                print(f"[opbridge] same vehicle as on the last drive, until measured -> steering gain starts at "
                      f"{[round(x, 2) for x in self.gain_adapt.scales]}", flush=True)
        self.steer_id_said: tuple[float, float] | None = None
        stc = S["speed"]
        if args.speed_gains:  # A/B: --speed-gains KP KI BAND (or --set speed.kp=...)
            for k, v in zip(("kp", "ki", "ref_band"), args.speed_gains):
                S.pin(f"speed.{k}", v, "--speed-gains")
        self.speed_tracker = SpeedTracker(stc, throttle_max=args.throttle_max)
        self.v_tgt = 0.0
        # unstuck recovery (goal part two): openpilot wants to accelerate but the car does not move
        # → disengage openpilot → hold R3 to reverse (counter-steer) → drive around → re-engage
        # [recovery] in the opgta6 config files (configs/default.toml) is
        # this section's base, with configs/opbridge*.toml layered on top
        S.rebase("recovery", cfg.recovery, "opgta6 configs [recovery]")
        if not args.recovery:
            S.pin("recovery.enabled", False, "--no-recovery")
        self.recovery = StuckRecovery(S["recovery"])
        self.rec_phase = ""
        self.gave_up_until = 0.0
        self.fuel, self.fuel_t = FuelLight(), -1e9
        self.pace = PictureRate(getattr(args, "pace_check", True))  # too few pictures for openpilot (opbridge/picrate.py)
        self.v_abs = 0.0
        self.v_abs_t = -1e9  # last speed reading

        mask = tuple(args.mask) if args.mask else None
        self.chase = ChaseCam(hfov_deg=pc.cam_hfov_deg, height_m=pc.cam_height_m, pitch_deg=pc.cam_pitch_deg, x_m=pc.cam_x_m)
        self.chase_ref = ChaseCam(height_m=pc.cam_height_m / self.geo_k, x_m=pc.cam_x_m / self.geo_k)  # as configured
        self.ego_finder: EgoCarFinder | None = None
        self.mask_margin_top = S["ego_finder"].margin_top  # top margin inside packer.ego_rect (YOLO box top = its top + this)
        self.ego_hold_until = 0.0
        # the car's own AEB: YOLO on the raw chase view (about 10 Hz) finds vehicles /
        # people in the path ahead and lifts off / brakes when too close (opbridge/aeb.py)
        self.aeb = Aeb(S["aeb"]) if args.aeb == "on" else None
        self.hud = HudSender()  # tools/rp_view.py draws openpilot's view and state back onto the game picture
        # same packet for an external advisor program (optional; only one receiver per port gets it)
        self.hud_advisor = HudSender(ADVISOR_PORT)
        self.view_tx = ViewSender()  # plus a thumbnail of what openpilot actually sees (virtual camera)
        # whether opbridge is working the pedals right now (used to bound the speed estimate, see state.accel_bounds)
        self.driving = False
        self.vis_q: queue.Queue | None = None  # YOLO thread input (AEB and the ego-car mask share one detection pass)
        self.vis_n = 0
        self.vis_failed = False
        self.vis_dets: tuple | None = None  # (time, [(class, confidence, box)], own car box)
        # (time, [(class, confidence, pixel box)], ego car box): for the virtual camera's upright vehicle planes
        self.bb_dets: tuple | None = None
        if self.profile.vcam is not None:
            if mask:
                raise SystemExit("[opbridge] --mask does not apply to virtual-camera profiles (the ego car is already removed)")
            chase = ChaseCam(hfov_deg=pc.cam_hfov_deg, height_m=pc.cam_height_m, pitch_deg=pc.cam_pitch_deg, x_m=pc.cam_x_m)
            boxes = {"profile": self.profile.ego_boxes, "gta": VirtualCamera.EGO_BOXES, "sim": profiles.SIM_BOXES}[args.ego_boxes]
            vspec = self.profile.vcam
            # height only: openpilot's calibration (pitch 0, camera position) is unchanged, no restart needed
            if args.vcam_height is not None:
                import dataclasses

                vspec = dataclasses.replace(vspec, height_m=args.vcam_height)
            # sideways position (2026-12-25): openpilot's lane lines are then relative to the virtual camera, the car sits
            # vcam_y to the right of them (run.jsonl "vcam_y"; analysis adds it back)
            if getattr(args, "vcam_y", None):
                import dataclasses

                vspec = dataclasses.replace(vspec, y_m=float(args.vcam_y))
            if own is not None:
                self.mask_margin_top = own[4]
            self.packer = VirtualCamera(chase, vspec, ego_boxes=boxes, temporal=not args.no_temporal,
                                        ego_rect=tuple(args.ego_rect) if args.ego_rect else own and own[:4],
                                        boxes_h=pc.cam_height_m / self.geo_k)
            if args.auto_exposure:
                self.packer.auto_exposure = float(args.auto_exposure)
                print(f"[opbridge] virtual camera auto-exposure: road brightness -> Y {args.auto_exposure:.0f}", flush=True)
            print(f"[opbridge] profile {name}: virtual camera {vspec} from {chase}; "
                  f"model-input fill {100 * self.packer.fill_frac_model:.0f}%", flush=True)
            # ego-car mask: each car has a different size in the chase camera → measure our own car box with
            # YOLO while driving forward (background thread) and replace the default boxes once measured
            if args.ego_mask == "auto" and not args.ego_rect:
                self.ego_finder = EgoCarFinder(S["ego_finder"])
                print(f"[opbridge] ego-car mask: {'as measured on the last drive' if own else 'profile boxes'} until the car is measured "
                      "(YOLO, while driving forward)", flush=True)
        else:
            self.packer = FramePacker(mask=mask)
            print(f"[opbridge] profile {name}: camera frames as-is", flush=True)
        if self.aeb is not None or self.ego_finder is not None:
            self.vis_q = queue.Queue(maxsize=1)
        # wrong-way detection (yellow line to the right of the car = driving in the
        # oncoming lane): runs every 2nd pass in the YOLO thread (about 5 Hz, 6–8 ms)
        self.wrongway = WrongWay(cfg=S["wrong_way"]) if (self.vis_q is not None and args.wrong_way == "on"
                                       and self.profile.vcam is not None) else None
        self.ww_lines: list = []
        self.ww_dim: list = []  # the same with the detector for poor light, only for yellow_and_line
        self.ww_left: list = []  # yellow on the left by the looser test, only when ww_lines are all on the right
        self.ww_both = False  # wrong side confirmed by yellow_and_line: until that is over, ww_lines holds ww_dim
        self.ww_t = -1e9
        self.left_yellow = LeftYellow()  # no lane change to the left next to a yellow line
        self.ww_on_since: float | None = None  # since when the wrong-way verdict has held (all thresholds passed)
        self.ww_n = 0
        # wrong-way → the adapter drives back along "the yellow line shifted
        # right by half a lane" and hands back once on the correct side
        self.ww_latched = False
        self.ww_uturn_said = False  # already printed "wrong-way but route behind → turn around"
        self.ww_behind: bool | None = None  # route behind us at the first route reading after the yellow-line latch (None = not yet)
        self.lane_any_t = -1e9  # last time openpilot saw at least one of the two lines of our lane
        self.weaker_line: deque = deque()  # (t, probability of the less certain of the two) over the last second
        self.lane_seen_t = -1e9  # last time openpilot could see lane lines (wrong-way verdicts only count on marked roads)
        self.lane_one_t = -1e9  # last time one line of our lane had been seen steadily (only lifts the unmarked speed cap)
        self.steady_line = SteadyLine()
        self.route_seen_t = -1e9  # last time the minimap route line was read (for intersection waits)
        self.ww_stuck_t: float | None = None  # since when the car has been standing still during wrong-way recovery
        self.aeb_brake_t = -1e9  # last time AEB was braking
        self.rear_aborts_seen = 0  # "obstacle behind, not reversing" events already printed
        self.noengage_ok_t = -1e9  # last time "cannot engage, should hand over to route following" held
        # since when the route has stayed behind the car during route following (U-turn needed)
        self.behind_since: float | None = None
        self.kturn_ts: list[float] = []  # recent K-turn times
        # time the camera was confirmed turned behind the car during unstuck recovery (minimap arrow > 120°)
        self.look_back_t: float | None = None
        # route probe (_route_probe): when no route line is visible, hold R3 to look back and find the route
        self.probe_phase = ""
        self.probe_t = 0.0
        self.probe_last_t = -1e9
        self.probe_starts: list[float] = []
        self.dest_seen_t = -1e9  # last time the remaining distance was read on the minimap (= a destination is set)
        # last time a real route was read from the minimap (not the short path to the destination pin)
        self.real_route_t = -1e9
        self.offroad = OffRoad()  # minimap: player arrow is off road (opbridge/minimap_dest.py)
        self.hud_seen_t = time.monotonic()  # last time the minimap player arrow was read (HUD visible)
        self.offroad_dis_t = -1e9  # last time openpilot was disengaged for "driving off road"
        self.model_path = None  # (time, x, y): openpilot's path (modelV2.position), for the minimap look-ahead check
        # (time, meters): how far ahead along the path the whole car would be on grass (None = never)
        self.path_off = (-1e9, None)
        self.path_off_since = None
        self.door_threat_t = -1e9  # last time someone was seen right by the car door (vision)
        self.door_threat_since = None
        self.escape_until = -1e9  # anti-carjacking: drive away until this time
        self.escape_stop_until = -1e9  # ... and, in front of a red light, brake again until this time
        self.red_escapes: list[float] = []  # when that happened
        self.police_t = -1e9  # last time a police car with its lights on was seen (vision)
        self.a_meas = 0.0
        self.cut_hold = None  # (start time, distance): AEB cutting throttle for the same vehicle while the car is stopped
        self.v_ctl = 0.0  # speed given to openpilot / speed tracking (compensated by --speed-predict)
        self.speed_pred = SpeedPredictor() if getattr(args, "speed_predict", "off") == "on" else None
        self.idle_wake_t = -1e9  # last time the right stick was nudged to bring the game camera back
        self.t_run0 = time.monotonic()
        self.odo_k = 0
        # since when the car has been stopped and unable to engage because no lane is visible
        self.noengage_t: float | None = None
        self.gate_block_why = ""
        self.gate_block_since = time.monotonic()
        self.ww_mute_until = -1e9  # wrong-way verdicts muted until this time after recovery gave up
        # openpilot has stopped where no lane is visible
        self.stopped_blind = StoppedNoLane(hold_s=self.sup.stall_to_route_s)
        self.crawl_stop = CrawlStop()  # route following comes up to a turn where openpilot wants to stop
        self.just_turned = JustTurned()
        self.in_junction = False  # just turned: a red light ahead is the next junction's
        self.past_corner = PastCorner()  # ... but not once the car is in the junction
        self.stands = StandsUnderBrake()  # braked long enough to be standing: no L2, it would reverse
        self.stop_wish = StopWish()  # openpilot is braking to a stop before a turn: the turn waits
        self.red_hold = RedHold()  # openpilot has stopped at a red light: no throttle
        self.passing = PassingTraffic()  # vehicles driving past us during a start hold (vision thread)
        # before the first drive: does a road join ours ahead on the minimap? Without a junction no red spot is our light
        self.side_road = None if self.nav_minimap is None else SideRoad(self.nav_minimap, SCALE[0])
        self.no_side_road = False
        self.start_place = StartPlace(S["ego_finder"])  # our car's place before it was measured driving (on-foot check)
        self.want_light = False  # the vision thread looks for a red light
        self.red_light_t = -1e9  # when it last saw one
        self.green_light = GreenLight()
        self.green_until = -1e9  # our light is green: until then no red lamp counts
        self.red_lamp = None  # ... and where in the picture, while the car stands
        # last light check: YOLO confidence, and whether the colour alone (still_red) kept the lamp (2026-12-24, D264: a billboard
        # patch confirmed once at 0.16-0.19 held the start 37 s by colour; replays of the recording cannot tell the two apart)
        self.red_conf, self.red_by_colour = 0.0, False
        self.red_said = False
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

        # an excessiveActuation alert left over from the previous drive keeps
        # hardwared from going onroad (carState never arrives, never ready).
        # Same as pressing "Acknowledge" in the openpilot UI; if it triggers again this
        # drive, selfdrived still disengages (the safety check itself is untouched).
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
        # a restart right after the previous drive: first let openpilot end it, or its model never comes back
        wait_until_ready(messaging.SubMaster(["deviceState", "managerState"]))
        # new VisionIPC server: ask openpilot to rerun the onroad sequence (hardwared OnroadCycleRequested, offroad for
        # 1 s), otherwise the modeld left from last time stays connected to the
        # closed server and gets no frames (measured with back-to-back replay A/B)
        pr.put_bool("OnroadCycleRequested", True)
        self.sm = messaging.SubMaster(["carState", "modelV2", "radarState", "longitudinalPlan", "onroadEvents",
                                       "controlsState", "lateralDelay", "extrinsicsCalibration", "cameraOdometry"])
        self.co_rot: np.ndarray | None = None  # model camera-odometry angular velocity (calib), sent back as the gyro
        self.co_v: float | None = None  # model camera-odometry forward speed (m/s)
        self.co_v_t = 0.0
        self.speed_xc = SpeedCrossCheck(mode=getattr(args, "speed_xcheck", "fill"))
        self.co_vstd: float | None = None
        self.v_flow_raw: float | None = None
        self.flow_doubt = FlowDoubt()
        self.co_t = 0.0
        self.yaw_src = "flow"
        self.vc_vy: tuple[float, float] | None = None  # for virtual camera hole filling: (speed, yaw rate left positive)
        # online virtual camera pitch calibration (model road slope, opbridge/autopitch.py): samples
        # only with the player in the car and the camera behind it; reset on re-entering the car
        self.ap = AutoPitch(self.packer.src_pitch_deg, S["autopitch"]) if self.profile.vcam is not None else None
        # reset requested by the vision thread (re-entered the car);
        # applied by the main loop (the table is rebuilt there)
        self.ap_reset_why: str | None = None
        self.ego_seen_t = -1e9  # last time YOLO saw our own car dead center in the chase camera
        self.ap_skip_until = 0.0
        # virtual camera yaw compensation (degrees, right positive): car heading
        # relative to the chase camera (minimap arrow, read every other frame, smoothed)
        self.vyaw = 0.0
        self.ap_res, self.ap_res_t = 0.0, -1e9
        self.flow_pitch_pending: float | None = None
        self.vc_last_t: float | None = None
        self.gate_ok_since: float | None = None
        self.lost_lane_rule = LostLane(hold_s=args.lost_lane_s)
        self.lost_lane_latched = False
        # no markings (neither lane lines nor road edges visible): like comma / Tesla,
        # keep following the model path, only speed-limited (--lost-lane-action limit)
        self.unmarked = False
        # driver pressing only the gas: rpbridge adds it on top of our commands (openpilot keeps steering)
        self.gas_override = False
        self.human_torque = 0.0  # torque reported to openpilot when the driver takes over and steers (steeringPressed)
        # intersection / road end: braked to a stop by the model with no lane lines and no route →
        # stay stopped and wait for the driver (or a GPS route); do not creep forward on our own.
        # 2026-11-20: at a T-junction the model braked to 8 km/h then let go, and cruise pulled the
        # car across into the hedge opposite (openpilot itself has no navigation and will not turn)
        self.e2e_brake_t = -1e9  # last time the model braked on purpose (desiredAcceleration ≤ −0.6)
        self.junction_hold = False
        self.junction_clear_t: float | None = None
        # last time there was a vehicle ahead (radar lead < 25 m or AEB obstacle <
        # 15 m): the intersection stop guard excludes queueing / stopping behind a car
        self.obstacle_t = -1e9
        self.cruise = CruiseSetter(args.cruise_kph)

        # --start-from-map: the game stays paused on its map until openpilot has output (opbridge/mapstart.py)
        self.map_start = MapStart(state="wait" if args.start_from_map and args.drive else "done")
        self.map_view: bool | None = None  # the last picture is the driving view, not the map
        self.sender = None
        if args.drive:
            from opgta6.ipc.udp import CommandSender

            self.sender = CommandSender(port=args.cmd_port, claim="opbridge") if args.cmd_port else CommandSender(claim="opbridge")
        # "engage switch" (opbridge/engage.py): with --arm gesture it normally stays
        # armed and turns on when Create on the physical controller is pressed twice
        self.arm_sw: EngageSwitch | None = None
        self.telem = None
        if self.sender is not None:
            # physical controller state (rpbridge telemetry): the engage
            # gesture, and reporting the driver's gas to openpilot (gasPressed).
            # 2026-11-20: auto mode did not receive telemetry; when the user took over at full
            # throttle openpilot did not know → excessiveActuation locked out until restart
            from opgta6.ipc.udp import TelemetryReceiver

            # The simulator has its own port: on the console's port, every controller tool used for the game stopped the
            # simulator run, and a simulator run would have stopped a live drive (2026-12-28)
            self.telem = TelemetryReceiver(port=self.profile.telem_port, takeover=True).start()
        if args.arm == "gesture" and self.sender is not None:
            S.pin("engage.arm_button", ARM_BUTTONS[args.arm_button], "--arm-button")
            self.arm_sw = EngageSwitch(S["engage"])
            print(f"[opbridge] openpilot standby: double-press {args.arm_button.upper()} on the controller to engage; "
                  "brake / steer or double-press again to disengage; gas alone speeds up (openpilot keeps steering)",
                  flush=True)
        self.guard = ""  # non-empty = why driving is not allowed right now (English, for the HUD / status line)
        self.stats = {"frames": 0, "cam_miss": 0, "letterbox": 0, "flow_ms": 0.0}
        self.frame_id = 0
        self.out = (0.0, 0.0, 0.0)
        self.rec_q: queue.Queue | None = queue.Queue(maxsize=60) if args.record != "off" else None
        # takeover gate: the model must see the lane ahead (or road edge) within
        # gate_lane_deg of the car heading; with a route on the minimap it must also line up
        self.engage_block = ""
        self.route_deg: float | None = None
        self.route_t = 0.0
        self.lane_deg: float | None = None
        self.lane_src = "none"
        # (monotonic time, openpilot's right ego lane line at the car in m, min probability of the two ego lines)
        self.ego_lane: tuple[float, float, float] | None = None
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
        # also save HUD packets when recording (model path / lane lines / lead /
        # state, 10 Hz, about 100 MB/h): tools/make_clip.py redraws them as they were
        self.hud_log = open(self.log_dir / "hud.jsonl", "w") if args.record != "off" else None  # noqa: SIM115
        (self.log_dir / "args.json").write_text(json.dumps(vars(args), indent=2, default=str))
        # effective parameters + source for every component (for
        # reproducibility); runtime hot reloads go to config_changes.jsonl
        (self.log_dir / "config.json").write_text(json.dumps(S.dump(), indent=1, ensure_ascii=False, default=str))


    # ---------------------------------------------------------------- main loop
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
        while not (self.exit.is_set() or self.quit.is_set()):
            now = time.monotonic()
            st = self.state
            st.cruise_button = 0
            with self.lock:
                m = self.motion.m
                v, a, yaw, h, x, y_ = m.v, m.a, m.yaw_rate, m.heading, m.x, m.y
                # measured acceleration: aggressive mode's deep-throttle
                # ceiling depends on it (SpeedTracker kickdown_amax)
                self.a_meas = a
                # flow occasionally fails for a few frames: keep the last value instead of disengaging right away
                fresh = m.valid and (now - self.motion_wall_t) < 1.5
            co = self.sm["cameraOdometry"]
            if self.sm.updated["cameraOdometry"] and len(co.rot) == 3 and not self.map_start.waiting:
                self.co_rot, self.co_t = np.array(list(co.rot), dtype=float), now
                if len(co.trans) == 3:
                    self.co_v, self.co_v_t = float(co.trans[0]), now
                    self.co_vstd = float(co.transStd[0]) if len(co.transStd) == 3 else None
                    self._autopitch(co, v, yaw, now)
            if fresh:
                if self.co_rot is not None and now - self.co_t < 0.3:
                    gyr_co, yaw = gyro_from_camodo(self.co_rot, self.pitch)  # yaw rate follows openpilot's own vision
                    self.yaw_src = "camodo"
                else:
                    gyr_co = None
                    self.yaw_src = "flow"
                # the speed measurement (optical flow + median + rate limit) lags reality by about 0.7 s (throttle →
                # measured acceleration cross-correlation, 2026-11-28 runs 70 and 84). openpilot's cruise loop (a =
                # (v_cruise − v)/1 s) plus this lag swings around the set speed by ±8 km/h
                # with a period of about 10 s (user: "the speed feels off"). --speed-lead-s:
                # give openpilot and speed tracking a speed "extrapolated ahead"
                v_ctl = v
                if self.speed_pred is not None:
                    v_ctl = max(0.0, v + self.speed_pred.corr)  # Smith predictor (SpeedPredictor): see actuators.py
                elif self.args.speed_lead_s > 0 and v > 3.0:
                    v_ctl = max(0.0, v + max(-3.0, min(3.0, a)) * self.args.speed_lead_s)
                self.v_ctl = v_ctl
                st.velocity = vec3(v_ctl * math.cos(h), v_ctl * math.sin(h), 0.0)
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
            # ACC_STATUS (stock ACC state): with openpilot longitudinal (pcmCruise = False) stock ACC must be off,
            # otherwise selfdrived reports cruiseMismatch after 6 s (the official
            # simulator defaults to stock longitudinal, so it just uses active)
            st.is_engaged = bool(sd.active and self.car.sm["carParams"].pcmCruise)
            if self.map_start.waiting:
                if not self._wait_on_map(now, bool(sd.engageable)):
                    self.exit_code = 6
                    break
                t_start = time.monotonic()
                rk.keep_time()
                continue

            tel = self.telem.latest()[0] if self.telem is not None else None
            self.gas_override = tel is not None and tel.gas_override
            # tell openpilot the driver is pressing the gas (carState.gasPressed): it pauses longitudinal control (no
            # fighting the driver, no braking), and does not treat the driver's hard acceleration as
            # "excessiveActuation" and lock everything out (2026-11-20: full throttle > 4 m/s² → locked until restart).
            # Counts for gas only (added on top) and for a full takeover (rpbridge passing the physical controller through)
            human_drive = tel is not None and tel.override
            st.user_gas = (tel.human.r2 / 255.0) if (tel is not None and (self.gas_override or human_drive)
                                                     and tel.human.r2 > 30) else 0.0
            # driver has fully taken over and is steering → steering torque sensor (steeringPressed):
            # openpilot then does not treat the driver's sharp-turn lateral acceleration
            # as its own "excessiveActuation" and lock out (2026-11-20: the lateral version, also locked until restart)
            self.human_torque = (3000.0 if tel.human.lx > 0 else -3000.0) if (
                human_drive and abs(tel.human.lx) > 8192) else 0.0
            if self.arm_sw is not None:
                ev = self.arm_sw.update(now, tel.human if tel is not None else None, self.gas_override)
                if ev:
                    print(f"[opbridge] openpilot: {self.arm_sw.last_event}", flush=True)
                    if ev == "engage" and self.junction_hold:
                        self.junction_hold = False  # driver double-pressed = "I've checked, go"
                        print("[opbridge] junction hold cleared by the driver", flush=True)
                if not self.arm_sw.armed:
                    # off: immediately stop everything that sends commands
                    # on its own (unstuck recovery, driver-takeover turns)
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
                    desire_p = float(ds[1] if self.turn.side == "left" else ds[2])  # Desire.turnLeft = 1, turnRight = 2
                rc = self.route_cue
                route_dir = rc[1]["dir"] if rc is not None and rc[1] is not None and now - rc[0] < 1.0 else None
                if self.turn.manual and "brg" in self.follower.info:
                    # during route following: the bearing of the target point
                    # (car-heading coordinates) tells whether the turn is done
                    route_dir = self.follower.info["brg"]
                # car heading = camera heading (cameraOdometry / optical flow both measure the
                # camera) − minimap arrow angle (car heading right of the camera is positive)
                heading_car = self.motion.m.heading - math.radians(self.arrow_deg)
                lane_ok = (self.lane_src != "none" and self.lane_deg is not None and abs(self.lane_deg) < 15.0
                           # with the camera facing backward the model's "lane" is the road behind
                           and self._cam_behind(now, 10.0)
                           # openpilot may take over right now: while the camera pitch is calibrating or the route points
                           # elsewhere it may not, and nobody would drive (2026-12-19, D17: 6.6 s at 27 km/h)
                           and not self._engage_block(now)
                           and not self._route_elsewhere(now)  # still turning: that "lane" is not the one we want
                           and not self.ww_latched  # wrong-way: that is the oncoming lane
                           and not self.oncoming.wrong  # the traffic there comes towards us
                           and not self.side_off  # still beside the GPS line: that lane is the wrong one
                           # minimap says off road: bushes and dirt mounds get seen as road edges (2026-11-27 run 1)
                           and not self.offroad.active(now)
                           # just disengaged for "driving off road": for 30 s require the minimap to show clearly on
                           # road (road ≥ 0.4) before handing back, or openpilot takes over
                           # and drives off again (2026-11-27: 17 of 131 handovers went off
                           # road again within 30 s; 6 round trips on the motorcycle run)
                           and not (now - self.offroad_dis_t < 30.0
                                    and (self.offroad.last is None or self.offroad.last[0] < 0.4))
                           # just handed over for "blocked by a parked obstacle": the lane in sight is the one the parked
                           # car stands in. 2026-12-23 D212: the route-following crawl saw that lane and handed back to
                           # openpilot 1 s later ("lane found"), openpilot stopped behind the same parked car again and the
                           # leg ended after 75 s without reversing around it (the guard below only covered the other path)
                           and not self.parked_ho.keep_route(now))
                # how far along the minimap route line the corner "in the instructed direction" is: this
                # decides when to actually start turning (GTA's distance only confirms which intersection)
                rx = self.route_xy
                side = self.turn.side or (instr.side if instr is not None else None)
                corner_m = (corner_ahead(rx[1], side) if rx is not None and rx[1] is not None and now - rx[0] < 1.0
                            else None)
                # openpilot is stopping (red light, stop line, lead car) →
                # the turn waits (route following ignores traffic lights)
                a_plan = float(self.sm["longitudinalPlan"].aTarget)
                wish = a_plan < -0.5 or (v < 1.0 and (bool(self.sm["modelV2"].action.shouldStop) or a_plan <= 0.05))
                act = self.sm["modelV2"].action
                op_stopping = self.stop_wish.update(now, v, bool(sd.active), a_plan, bool(act.shouldStop),
                                                    at_corner=corner_m is not None and corner_m < 6.0)
                was_stop = self.crawl_stop.holding
                crawl = self.turn.phase == "exit" and self.turn.side is None and not self.recovery.active
                past = self.past_corner.update(now, v, self.turn.phase == "manual", corner_m)
                self.in_junction = self.just_turned.update(now, v, self.turn.phase == "manual", self.turn.turned_deg, past)
                if (self.turn.phase == "manual" and (now - self.red_light_t < self.crawl_stop.red_fresh_s or self.crawl_stop.holding)
                        and not self.red_hold.given_up and not self.recovery.active):
                    # The turn has begun, a red light is in sight and the model still wants to stop (D82). Its own wish: for
                    # a second after openpilot lets go the plan swings between -2.7 and +2.0 m/s²
                    crawl, wish = True, float(act.desiredAcceleration) < -0.5 or (v < 1.0 and bool(act.shouldStop))
                near = (instr is not None and getattr(instr, "kind", "") == "turn" and instr.side in ("left", "right")
                        and instr.dist_m is not None and instr.dist_m <= self.turn.cfg.start_m)
                if self.crawl_stop.update(now, v, crawl, near, heading_car, wish, self.red_light_t, past) != was_stop:
                    print("[opbridge] " + ("openpilot wants to stop before the turn -> waiting" if not was_stop else
                                           "going on with the turn"), flush=True)
                ev0 = self.turn.last_event
                self.turn.update(now, instr, heading_car, v, ok, desire_p, route_dir, lane_ok, corner_m, op_stopping,
                                 looking_back=self.recovery.active or abs(self.arrow_deg) > 120.0, red=self.red_hold.holding)
                if self.turn.phase == ph0 and self.turn.last_event != ev0 and self.turn.last_event:
                    print(f"[opbridge] GPS turn: {self.turn.last_event}", flush=True)
                if self.turn.phase != ph0:
                    if self.turn.manual and ph0 not in ("manual", "exit"):
                        self._start_follow(now)
                    if ph0 == "exit" and self.turn.phase == "cooldown" and "lane found" in self.turn.last_event:
                        # route following reached a visible lane: openpilot takes over directly, no need to stop first
                        self.lost_lane_latched = False
                    if ph0 in ("exit", "manual") and self.turn.phase == "cooldown":
                        self.handover_t = now
                    if self.turn.last_event:
                        print(f"[opbridge] GPS turn: {self.turn.last_event}", flush=True)
                k0, ke0 = self.keep.phase, self.keep.last_event
                lc = {"preLaneChange": 1, "laneChangeStarting": 2, "laneChangeFinishing": 3}.get(
                    str(self.sm["modelV2"].meta.laneChangeState), 0)
                left_yellow = self.left_yellow.update(now, self.ww_t, self.ww_lines)
                self.keep.update(now, instr, v, ok and not self.turn.active,
                                 self._outer_gap(instr.side if instr is not None else None), lc, left_yellow)
                if self.keep.last_event != ke0 or (self.keep.phase != k0 and self.keep.phase == "signal"):
                    print(f"[opbridge] GPS keep: {self.keep.last_event}", flush=True)
                blink = self.turn.blinker or self.keep.blinker
                st.left_blinker = blink == "left"
                st.right_blinker = blink == "right"
                # the "driver nudging the wheel" for a lane change
                st.user_torque = self.human_torque or self.keep.torque(now)
                kph = self.args.cruise_kph
                self.cruise.target = self.turn.cruise_kph or (kph if self.true_ratio is None else self.true_ratio.set_speed(kph))
            else:
                st.user_torque = self.human_torque
            if self.sm.updated["modelV2"] and fresh and not self.map_start.waiting:
                self._camera_height(now, v, yaw)
            if self.sm.updated["modelV2"]:
                self._update_lane()
                pos = self.sm["modelV2"].position
                if len(pos.x) >= 2:
                    self.model_path = (now, np.asarray(list(pos.x), float), np.asarray(list(pos.y), float))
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
            # openpilot holding the lane steadily (engaged, aligned lane visible): measure "where
            # the route line is beside the car" now = route line position relative to the lane
            self.lane_hold = (bool(sd.active) and v > 3.0 and self.lane_src != "none" and self.lane_deg is not None
                              and abs(self.lane_deg) < 8.0)
            if (self.ap is not None and sd.active and v > 1.0 and self.lane_src != "none" and self.lane_deg is not None
                    and abs(self.lane_deg) < 8.0):
                self.ap.driven = True
            # no lane lines at intersections: do not disengage for that while turning
            turning = self.turn is not None and self.turn.active
            a_want = float(self.sm["longitudinalPlan"].aTarget)
            stopping = bool(sd.active) and (a_want < -0.5 or (
                v < 1.0 and (bool(self.sm["modelV2"].action.shouldStop) or a_want <= 0.05)))
            lost_lane = self.lost_lane_rule.update(now, v, bool(sd.active), self.lane_src == "none", turning, stopping)
            if v > 0.5:
                self.red_lamp = None  # the camera moves: its place in the picture says nothing any more
            if v > 3.0:
                self.green_until = -1e9  # driven off: the next red light counts again
            # standing, and on the last metres before a turn (D82: the light was in sight from 23 m on, nobody looked)
            self.want_light = self.crawl_stop.holding or (bool(sd.active) and v < 1.0) or (
                self.turn is not None and (self.turn.phase == "manual" or (
                    self.turn.phase == "approach" and self.turn.dist is not None and self.turn.dist <= LIGHT_M)))
            lo = self.sm["radarState"].leadOne
            was_red = self.red_hold.holding
            red_t = self._red_seen_t()
            if now >= self.escape_stop_until and self.red_hold.update(now, v, bool(sd.active) and not self.gas_override and not self.recovery.active, self._model_waits(v),
                                    float(self.sm["modelV2"].action.desiredAcceleration), red_t,
                                    bool(lo.present) and float(lo.dRel) < 40.0 and float(lo.vLead) > 1.5,
                                    self.passing.count()) != was_red:
                print("[opbridge] " + ("red light: staying stopped" if not was_red else "red light: released"
                                       + (f" ({self.red_hold.why})" if self.red_hold.why else "")), flush=True)
            rxv = self.route_xy
            route_seen = rxv is not None and rxv[1] is not None and now - rxv[0] < 2.0
            # GPS route visible → as before, "disengage → the adapter follows the route line until
            # a lane is visible" (2026-11-20: starting off road, continuing speed-limited drove
            # along the grass up a hillside; following the route line got back to a lane in the right direction
            # and handed over to openpilot). Only without a route, keep driving speed-limited along the model path
            if self.args.lost_lane_action == "limit" and not route_seen:
                # openpilot does not need lane lines (end-to-end path): this used
                # to disengage, which on unmarked industrial and residential roads
                # left it stuck at "Lost lane" 62% of the time (2026-11-20 measured). Now
                # it keeps driving speed-limited; AEB and unstuck recovery still apply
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
            # openpilot driving and the minimap says we are off road: it is following "road edges" made of bushes and
            # dirt mounds → disengage, brake, hand over to route following to get back on the
            # road (2026-11-27 run 7: handed to openpilot at an intersection, drove straight
            # across it into the woods; run 1 drove onto a palm-tree median for 40 s)
            if sd.active and self.offroad.active(now) and not turning and not self.lost_lane_latched:
                self.lost_lane_latched = True
                self.offroad_dis_t = now
                if v > 1.0:
                    self.stop_until = now + self.sup.brake_hold_s
                    self.stop_steer = float(self.out[0])
                print("[opbridge] minimap: off the road while openpilot drives -> disengage; route following back to the road",
                      flush=True)
            # openpilot's path runs onto grass ahead (minimap look-ahead): disengage and brake before leaving the road,
            # hand over to route following (2026-11-27 run 60: at an unmarked intersection it followed the model
            # path onto the embankment under an overpass and into bushes; the off-road check beside the arrow
            # only fires after the car has been on grass for 1 s, while the look-ahead saw it
            # 1–2 s earlier). With lane lines visible it must persist a bit longer (on highways
            # driving by the median, the minimap road width is off and single frames misfire). The
            # arrow itself must be on the minimap's drawn road (≥ 40% road in the ring around it):
            # at night the minimap's road is often a few meters off the car's real position, and once the arrow is "on
            # grass" the look-ahead is not trustworthy either (replay of 2026-11-27
            # run 16: without this condition, 23 false triggers in 15 minutes)
            po_t, po_m = self.path_off
            ring = self.offroad.last
            leaving = (bool(sd.active) and not turning and v > 1.0 and po_m is not None and now - po_t < 0.5
                       and po_m <= max(12.0, 2.5 * v) and ring is not None and ring[0] >= 0.4)
            # default is log only (--path-check log): replay run 16 (night, winding country
            # road) would false-trigger 21 times in 15 minutes; the 3D minimap's perspective
            # is inaccurate beyond 10 m and its drawn road is often a few meters off.
            # Run 60's real incident was caught 1–2 s before hitting the embankment
            self.path_off_since = (self.path_off_since or now) if leaving and self.args.path_check != "off" else None
            need = 0.3 if self.lane_src == "none" else 0.8
            if self.path_off_since is not None and now - self.path_off_since >= need and not self.lost_lane_latched:
                if self.args.path_check == "act":
                    self.lost_lane_latched = True
                    self.offroad_dis_t = now
                    self.stop_until = now + self.sup.brake_hold_s
                    self.stop_steer = float(self.out[0])
                    print(f"[opbridge] minimap: openpilot's path leaves the road {po_m:.0f} m ahead -> disengage, brake; "
                          "route following", flush=True)
                elif now - getattr(self, "_path_off_said", -1e9) > 5.0:
                    self._path_off_said = now
                    print(f"[opbridge] minimap look-ahead: openpilot's path runs onto terrain {po_m:.0f} m ahead "
                          f"(log only, v {v * 3.6:.0f} km/h, lanes {self.lane_src})", flush=True)
            # openpilot driving, held in place by AEB, and no lane visible (roadside
            # grass, parking lot, not queueing in a lane) → stopped obstacle:
            # hand over to route following (it reverses around). Does not happen in lane traffic jams (lane is visible)
            if self.aeb is not None and self.aeb.mode == "brake":
                self.aeb_brake_t = now
            # blocked by a stopped obstacle (AEB holding) too long → hand over to route
            # following to reverse around it; rules and measurements in ParkedObstacleHandoff
            held_before = self.parked_ho.held(now)
            # stopped, AEB only "cutting throttle", but what blocks us is a pedestrian: openpilot stops for the person
            # as a lead and AEB need not brake → the timer used to never start (2026-11-27 run 9: a
            # person standing still in the shooting range parking lot, stopped for over 80 s). Vehicles
            # do not count: when queueing at an intersection the lead also gets "cut throttle"
            aeb_person = (self.aeb is not None and self.aeb.mode == "cut" and self.aeb.obs is not None
                          and self.aeb.obs.name == "person")
            # stopped, AEB "cutting throttle" for the same vehicle with the distance unchanged for 30 s: not a queue
            # (leads move) and not a red light → a stopped vehicle blocking the road (2026-11-28 run 71: a semi
            # truck in a work zone sat behind a work vehicle 8.3 m ahead, 1.3 m off center, for over 5 minutes)
            o = self.aeb.obs if self.aeb is not None else None
            if self.aeb is not None and self.aeb.mode == "cut" and o is not None and o.name != "person" and v < 0.3:
                c0 = self.cut_hold
                if c0 is None or abs(o.gap_m - c0[1]) > 1.0:
                    self.cut_hold = (now, o.gap_m)
            else:
                self.cut_hold = None
            aeb_parked_cut = self.cut_hold is not None and now - self.cut_hold[0] > 30.0
            ho_reason = self.parked_ho.update(now, bool(sd.active), v,
                                              self.aeb is not None and (self.aeb.mode == "brake" or aeb_person
                                                                        or aeb_parked_cut),
                                              self.lane_src != "none", can_fire=not self.lost_lane_latched)
            # openpilot driving, braked to a stop by the model itself where no lane is visible (dirt slope,
            # intersection, road end), with a route: hand over to route following to get through
            # (2026-11-20 run 13: stopped on a dirt slope at night with the route right beside it,
            # and kept waiting). Does not happen when queueing in a lane (lane visible / lead car)
            stalled = (bool(sd.active) and v < 0.3 and self.lane_src == "none" and not self.parked_ho.holding
                       and now - self.route_seen_t < 15.0 and now - self.obstacle_t > 3.0)
            self.stopped_blind.hold_s = self.sup.stall_to_route_s  # hot-reloadable
            give_up = self.stopped_blind.update(now, stalled, red_t)
            if self.stopped_blind.waiting and not self.red_said:
                print("[opbridge] stopped with no lane in sight, but a red light is: waiting for openpilot", flush=True)
            self.red_said = self.stopped_blind.waiting
            if give_up and not self.lost_lane_latched:
                self.lost_lane_latched = True
                print("[opbridge] stopped with no lane in sight for 6 s (GPS route available) -> route following takes over",
                      flush=True)
            # same place, but creeping instead of standing still (2026-12-19, highway shoulder)
            ahead = bool(self.sm["radarState"].leadOne.present) or (
                self.aeb is not None and o is not None and now - self.aeb.obs_t < 0.5 and o.gap_m < 15.0)
            creeping = (bool(sd.active) and not turning and not self.lost_lane_latched and not self.parked_ho.holding
                        and now - self.lane_seen_t > 1.0 and now - self.route_seen_t < 15.0 and not self.stopped_blind.waiting
                        and not self.red_hold.holding)
            if self.no_progress.update(now, v, creeping, ahead):
                self.lost_lane_latched = True
                print(f"[opbridge] less than {self.no_progress.max_m:.0f} m in {self.no_progress.window_s:.0f} s with no lane lines "
                      "(GPS route available) -> route following takes over", flush=True)
            # beside the GPS line = wrong carriageway (2026-12-19, left-turn lane led into the oncoming lanes)
            rt, rxy = self.route_xy if self.route_xy is not None else (-1e9, None)
            beside = route_shift(rxy) if now - rt < 1.0 else None
            by = line_beside(rxy) if now - rt < 1.0 else None
            # "keep right" at a motorway exit: the line is meant to leave us, KeepAssist changes lanes for it
            ti = self.turn_instr
            exiting = ti is not None and ti[1] is not None and now - ti[0] < 3.0 and getattr(ti[1], "kind", "") == "keep" \
                and keep_explains(getattr(ti[1], "side", None), by)
            beside_ok_still = bool(sd.active) and not turning and not exiting and not self.lost_lane_latched
            beside_ok = beside_ok_still and v > 1.0
            was_wrong = self.route_side.wrong
            own_side = (now - self.ww_t < 1.0 and left_line_is_yellow(self.ww_lines) and not any(q.y_m < -0.5 for q in self.ww_lines))
            if self.route_side.update(now, rt, beside, self.route_strip, v, beside_ok, own_side):
                self.lost_lane_latched = self.side_off = True
                self.route_side.wrong = False
                self.line_samples.clear()  # measured in the wrong lane: not the position to keep
                print(f"[opbridge] GPS line is {-beside:.1f} m to the right: wrong carriageway -> route following takes over",
                      flush=True)
            elif self.route_side.wrong and not was_wrong:
                print(f"[opbridge] GPS line is {-beside:.1f} m to the right, with {self.route_strip or 0.0:.1f} m of median in "
                      f"between -> at most {self.route_side.crawl_kph:.0f} km/h until there is a gap", flush=True)
            elif self.side_off and (not self.lost_lane_latched or now - rt > 5.0
                                    or (by if beside is None else beside) is not None
                                    and abs(by if beside is None else beside) < self.route_side.back_m):
                self.side_off = False
            # no lane in sight and the GPS line beside us: sidewalk, grass, yard (2026-12-19, D17)
            if self.blind_side.update(rt, by, self.route_strip, v, beside_ok_still and now - self.lane_any_t > 1.0):
                self.lost_lane_latched = self.side_off = True
                self.line_samples.clear()
                print(f"[opbridge] no lane in sight and the GPS line is {abs(by):.1f} m to the {'left' if by > 0 else 'right'}: "
                      "not on our road -> route following takes over", flush=True)
            # the same, before it happens: the line bends away and openpilot goes straight on (2026-12-19, D20, D21)
            md = self.sm["modelV2"]
            soon = ti is not None and ti[1] is not None and now - ti[0] < 3.0 and getattr(ti[1], "side", None) in ("left", "right") \
                and (ti[1].dist_m is None or ti[1].dist_m < self.bend_away.turn_m)
            # also while a turn further on is announced: in D21 the road bent right 30 m before the left turn
            approach = self.turn is not None and self.turn.phase == "approach"
            ours = bool(sd.active) and (approach or not turning) and not exiting and not soon and not self.lost_lane_latched
            blind = now - self.lane_any_t > 1.0
            weak = len(self.weaker_line) > 0 and float(np.median([p for _, p in self.weaker_line])) < 0.25
            if self.bend_away.update(rt, rxy if now - rt < 1.0 else None, -float(md.action.desiredCurvature), v,
                                     ours and blind, ours and weak):
                if approach:
                    self.turn.cancel(now, "the road bends before the turn")
                self.lost_lane_latched = self.side_off = True
                self.line_samples.clear()
                print(f"[opbridge] {'no lane' if blind else 'only one line'} in sight and the GPS line bends "
                      f"{abs(self.bend_away.diff_m):.1f} m to the "
                      f"{'left' if self.bend_away.diff_m > 0 else 'right'} of openpilot's path -> route following takes over", flush=True)
            # vehicles come towards us on our right = wrong carriageway; needs neither a GPS line nor a yellow line (2026-12-19,
            # D15: 90 s against the traffic and up a motorway ramp)
            self.own_v = v
            self.oncoming_v = oncoming_speed(v, bool(sd.active), self.turn, self.in_junction)
            self.sameway_v = v if self.ww_latched and not self.ww_both and not self.in_junction else None
            self.cross_v = max(0.0, v) if self.turn is not None and self.turn.manual and not self.on_foot else None
            if self.oncoming.wrong and (self.on_foot or now - self.oncoming.last_right > self.oncoming.cfg.hold_s):
                self.oncoming = OncomingSide(self.oncoming.cfg)  # a new object: the vision thread may be using the old one
            if self.oncoming.wrong and not self.oncoming_said:
                self.oncoming_said = self.lost_lane_latched = True
                self.stop_until = now + self.sup.brake_hold_s
                self.stop_steer = float(self.out[0])
                print("[opbridge] oncoming vehicles pass on our right: wrong carriageway -> disengage and stop; route following "
                      "takes over (turning around if the GPS route is behind us)", flush=True)
            elif self.oncoming_said and not self.oncoming.wrong:
                self.oncoming_said = False
                print("[opbridge] no more oncoming vehicles on our right", flush=True)
            if ho_reason is not None:
                # 25 s: waiting at a red light (lead stopped, no lane lines in the intersection)
                # does not trigger; queueing in a lane never sits still for a full 60 s
                # route following need not wait another 15 s before going around (already waited): parked_ho.keep_route
                self.lost_lane_latched = True
                print(f"[opbridge] blocked by a parked obstacle for {held_before:.0f} s ({ho_reason}) "
                      f"-> route following takes over", flush=True)
            ww = self.wrongway
            # "really has lane lines": both line probabilities ≥ 0.3. The engage gate's threshold (0.1) is occasionally
            # passed on dirt roads too (0.11–0.21), and using it here
            # would drive dirt roads at cruise 50 km/h (2026-11-20 run 22)
            mdl = self.sm["modelV2"]
            if len(mdl.laneLineProbs) == 4 and min(mdl.laneLineProbs[1], mdl.laneLineProbs[2]) >= 0.3:
                self.lane_seen_t = now
            if len(mdl.laneLineProbs) == 4 and max(mdl.laneLineProbs[1], mdl.laneLineProbs[2]) >= 0.3:
                self.lane_any_t = now
            if len(mdl.laneLineProbs) == 4:
                if self.steady_line.update(now, mdl.laneLineProbs[1], mdl.laneLineProbs[2]):  # lifts the unmarked cap (D156)
                    self.lane_one_t = now
            if len(mdl.laneLineProbs) == 4:
                self.weaker_line.append((now, float(min(mdl.laneLineProbs[1], mdl.laneLineProbs[2]))))
            while self.weaker_line and now - self.weaker_line[0][0] > 1.0:
                self.weaker_line.popleft()
            # only trusted on marked roads (openpilot saw lane lines in the last 3 s): on dirt roads and in woods, lit
            # leaves and tree trunks get taken for yellow lines (2026-11-20
            # run 6: false wrong-way on a dirt road → drove right into the woods)
            # exception: when the yellow line itself is a clear long straight line (≥ 6 m, many points, residual ≤
            # 0.12 m), trust it even if openpilot sees no lane (2026-11-21 user's
            # assisted drive: ended up left of a double yellow line, lane probability
            # 0.05–0.14, wrong-way check muted, stuck facing an oncoming van for minutes)
            # only immediately to the right (≤ 3.5 m: when on the wrong side the center line is right next to us);
            # farther long yellow lines (4.7–5.3 m, other roads, curbs) have shown
            # up in recordings, and those still need openpilot to see a lane
            strong_right = (now - self.ww_t < 1.0
                            and any(q.strong and -3.5 <= q.y_m < -ww.cfg.side_m for q in self.ww_lines)
                            if ww is not None else False)
            # not while the yellow line is seen on our left right now: `active` clears only after clear_s, and
            # latching on that stale state is self-contradictory (D99 2026-12-21: back in our lane, yellow line
            # 2.9 m on the left, latched anyway as openpilot took over -> disengaged, stood still for 3 s)
            # openpilot takes over just now (route following or standing before): a wrong-side state built up while it was
            # not driving is stale. 2026-12-24 D279: in a left turn driven by route following, the yellow hatch of the
            # junction lay 3.5 m on our right for 2 s; with no line seen afterwards the state needs 8 s to clear, and when
            # openpilot took over in the right lane after the turn (double yellow on our LEFT) it latched at once:
            # disengaged, coasted to a stop and stood 6 s in the lane while a tanker passed. Census of 26 live latches
            # (scratch/op10/ww_takeover_sim.py): removes 2, both false (D99, D279), 0 of 7 real touched; a real one shows
            # again within hold_s (1.2 s) of openpilot driving. Not when the GPS line agrees (ww_both).
            if (ww is not None and sd.active and not self.op_was_active and ww.active and not self.ww_latched
                    and not self.ww_both):
                ww.restart()
                print("[opbridge] openpilot takes over: the wrong-side state from before is dropped, must be seen again",
                      flush=True)
            ww_on = (ww is not None and ww.active and ww.last not in ("left", "both") and now - self.ww_t < 1.0
                     and (now - self.lane_seen_t < 3.0 or strong_right) and now >= self.ww_mute_until)
            # the yellow line and the GPS line agree: no lanes needed, also standing and while a turn further on is announced
            both = ww is not None and self.yellow_and_line.update(
                now, [q.y_m for q in self.ww_dim] if now - self.ww_t < 1.0 else [], beside, v,
                bool(sd.active) and (approach or not turning) and not exiting and not soon and not self.ww_latched
                and now >= self.ww_mute_until)
            if both:
                ww.confirm()
                self.ww_both, self.ww_lines = True, self.ww_dim
                if approach:
                    self.turn.cancel(now, "wrong side of the road")
                print(f"[opbridge] yellow line and GPS line ({-beside if beside is not None else 0.0:.1f} m) both on our right", flush=True)
            self.ww_on_since = (self.ww_on_since or now) if ww_on else None
            self.ww_both = self.ww_both and (both or self.ww_latched)
            # latch even when stopped (after 3 s): previously it never fired
            # when blocked by an oncoming car while stopped in the oncoming lane
            # Not while traffic goes our way on our left or in our lane (opbridge/oncoming.py same_min_u; 2026-12-25 D365: white
            # right edge line under sodium lamps read as yellow on a night motorway, steered onto the shoulder into the barrels)
            same = now - self.oncoming.last_same <= self.oncoming.cfg.same_hold_s
            plain = ww_on and sd.active and not self.ww_latched and (v > 1.0 or now - self.ww_on_since >= 3.0)
            if plain and same and not both:
                if not self.ww_same_said:
                    self.ww_same_said = True
                    print(f"[opbridge] yellow line on our right, but a vehicle went our way on our left/in our lane "
                          f"{now - self.oncoming.last_same:.1f} s ago {self.oncoming.same_info}: not the wrong side, no latch",
                          flush=True)
                plain = False
            elif not ww_on:
                self.ww_same_said = False
            if both or plain:
                # driving in the oncoming lane (2026-11-20: at a ramp exit / lane merge openpilot
                # lost the lane, crossed the double yellow line and kept going the wrong way):
                # openpilot does not know "keep right" → disengage; the adapter
                # drives back half a lane to the right of the yellow line
                self.ww_latched = True
                self.ww_latch_t = now
                self.ww_behind = None
                self.lost_lane_latched = True
                if not route_seen:
                    # without a route there is no route following: brake to a
                    # stop first so the car does not coast in the oncoming lane
                    self.stop_until = now + self.sup.brake_hold_s
                print("[opbridge] wrong side of the road -> disengage; moving back to the right of the yellow line",
                      flush=True)
            if self.ww_latched and (ww is None or not ww.active):
                self.ww_latched = False
                self.ww_uturn_said = False
                print("[opbridge] back on the right side of the road", flush=True)
            # latched by the yellow line alone, and now a vehicle goes our way on our left or in our lane: it was not the wrong
            # side (census: 3 false latches ended this way within 15 s, D365 #2 after 0.4 s; none of 8 real ones)
            if self.ww_latched and not self.ww_both and self.oncoming.last_same > self.ww_latch_t:
                self.ww_latched = False
                self.ww_uturn_said = False
                self.ww_mute_until = now + self.sup.wrong_way_mute_s
                if ww is not None:
                    ww.restart()
                print(f"[opbridge] wrong-side latch dropped: a vehicle goes our way on our left/in our lane "
                      f"{self.oncoming.same_info} (wrong-way check muted for {self.sup.wrong_way_mute_s:g} s)", flush=True)
            # driving back to the right makes no progress (blocked by a guardrail) for 15 s → give up and do not
            # re-check for 30 s: it may be a false positive; do not keep pushing into a wall (2026-11-20
            # false positive on a bridge at night: recovery steered full right and pushed against the
            # guardrail for 20 s). Being briefly blocked by an oncoming car (AEB) does not count:
            # giving up too early when really on the wrong side would let openpilot carry on in the oncoming lane
            aeb_blocking = now - self.aeb_brake_t < 2.0
            self.ww_stuck_t = (self.ww_stuck_t or now) if (self.ww_latched and v < 1.0 and not aeb_blocking) else None
            if self.ww_stuck_t is not None and now - self.ww_stuck_t > self.sup.wrong_way_stuck_s:
                self.ww_latched = False
                self.ww_stuck_t = None
                self.ww_mute_until = now + self.sup.wrong_way_mute_s
                print(f"[opbridge] wrong-side recovery is not getting anywhere for {self.sup.wrong_way_stuck_s:g} s "
                      f"-> giving up (wrong-way check muted for {self.sup.wrong_way_mute_s:g} s)", flush=True)
            lane_block = self.engage_block in ("No lane ahead", "Waiting for a stable lane", "Off the road (minimap)") or \
                self.engage_block.startswith("Not aligned with lane") or self.engage_block.startswith("Route is")
            # just handed to route following for "blocked by a stopped object": for 30 s do not hand back to openpilot
            # just because a lane is visible (an illegally parked car in the lane: once
            # handed back, openpilot stops behind it again, AEB brakes again, another
            # 60 s wait → endless loop); let route following reverse around it first
            if (self.lost_lane_latched and not sd.active and self.lane_src != "none" and v < 1.0
                    and not self.ww_latched and not self.oncoming.wrong and not self.engage_block
                    and not self.side_off  # still beside the GPS line: sidewalk or wrong lane (2026-12-19, D17)
                    and not self.parked_ho.keep_route(now)):
                # stopped, lane visible, and the takeover gate allows it → can take over again. Not cleared
                # while the gate still blocks: a weak lane or route mismatch are cases route following
                # must drive through (2026-11-21 run 53 "Route is X deg off", run 68 "No lane ahead" with a cargo box
                # blocking the view: handed to route following, then cleared here on the next frame, and sat still for
                # minutes); a camera just reset by R3 ("Camera not behind the car") is only momentary (run 71: after
                # clearing it had to wait another 8 s before route following)
                self.lost_lane_latched = False
            # stopped where no lane is visible (middle of an intersection, parking lot exit): openpilot
            # cannot take over → the adapter follows the route line slowly until a lane is visible
            # lane lost while driving (intersection, unmarked road): do not let the car coast
            # (measured: coasted at 26 km/h into grass and a wall) → switch to route following at once;
            # if no route can be read, _drive brakes to a stop
            # stopped, openpilot unable to engage because no lane is visible (parking lot, farm, off road), with a
            # route: hand over to route following to reach the road (2026-11-20 run 17:
            # stopped in an empty farm lot after reversing out, openpilot "waiting for
            # a stable lane", route following never started → neither side moved)
            # only "no lane"-type reasons hand over to route following: when the camera is not behind the car (R3 resets
            # it first) or pitch is still calibrating, route following's heading is unreliable too
            # (2026-11-20 run 19: handed to route following with the camera 30° off → drove into a junkyard)
            # "Route is X° off" counts too: some lane is visible but it differs a lot from the route direction (stopped
            # at a fork, beside a dirt road) → following the route is right (2026-11-21 run 49: the reason
            # flipped between "no lane" and "route 40° off", the 8 s timer kept resetting, stopped for 2 minutes)
            # "has a route" = seen within 1.5 s: the minimap route is sometimes there one frame and gone the next
            # (2026-11-21 run 46: dropped every other frame, the 8 s timer reset every time, stood still for 70 s)
            route_ok = now - self.route_seen_t < 1.5
            noeng = (not sd.active and lane_block and not self.guard and v < 1.0 and not self.on_foot
                     and not self.recovery.active and route_ok)
            # brief lapses of the condition (< 2 s: reason switching,
            # one frame without a route read) do not restart the timer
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
            if self.pace.update(now, self.stats["frames"]):
                if self.pace.slow:
                    print(f"[opbridge] COMPUTER TOO SLOW: openpilot got {self.pace.hz:.1f} pictures/s over the last 10 s (it needs "
                          "about 18) -> stopping until it keeps up again; close other programs", flush=True)
                    if v > 1.0 and not self.recovery.active and (sd.active or (self.turn is not None and self.turn.manual)):
                        self.stop_until, self.stop_steer = now + self.sup.brake_hold_s, float(self.out[0])
                else:
                    print(f"[opbridge] the computer keeps up again ({self.pace.hz:.1f} pictures/s)", flush=True)
            if self.pace.slow:  # nobody drives on old pictures: not openpilot (guard below), not route following, not the recovery
                if self.recovery.active:
                    self.recovery.reset()  # reversing: let go, no L2 (that would be throttle backwards)
                if self.turn is not None and self.turn.phase:
                    self.turn.cancel(now, "computer too slow")
            if self.fuel.push(now, max(v, self.v_abs), self.out[1], self.out[2] if self.rec_phase == "reverse" else 0.0):
                print("[opbridge] OUT OF FUEL: the pump light is on and the car moves neither forward nor backward -> disengaged "
                      "until it has fuel", flush=True)
                self.recovery.reset()
                if self.turn is not None and self.turn.phase:
                    self.turn.cancel(now, "out of fuel")
            if self.fuel.empty:
                self.gave_up_until = max(self.gave_up_until, now + 1.0)  # nothing is pressed, as after a recovery that gave up
            if (self.lost_lane_latched and self.turn is not None and not self.turn.phase and not sd.active
                    and not self.on_foot
                    and self.args.engage and self.sender is not None and (self.arm_sw is None or self.arm_sw.armed)
                    and not self.recovery.active and now >= self.gave_up_until and not self.pace.slow
                    and now - self.route_seen_t < 1.5):
                self.crawl_wait = self.crawl_wait or now
                if now - self.crawl_wait > (0.3 if v > 1.0 else 2.0):
                    self.crawl_wait = None
                    if self.turn.start_crawl(now, "no lane here: following the GPS route until openpilot sees one"):
                        print(f"[opbridge] GPS route: {self.turn.last_event}", flush=True)
                        self._start_follow(now)
            else:
                self.crawl_wait = None
            if self._handover_late(now, v, bool(sd.active), human_drive) and self.turn is not None and self.sender is not None \
                    and (self.arm_sw is None or self.arm_sw.armed) and not self.recovery.active:
                why = self.engage_block or "not engaged"
                if self.turn.phase == "cooldown" and now - self.route_seen_t < 1.5 and self.turn.resume(now, why):
                    print(f"[opbridge] GPS turn: {self.turn.last_event}", flush=True)
                    self._start_follow(now)
                else:  # no route line to follow: do not roll on with nobody driving
                    self.stop_until, self.stop_steer = now + self.sup.brake_hold_s, float(self.out[0])
                    print(f"[opbridge] openpilot did not take over ({why}) at {3.6 * v:.0f} km/h -> braking", flush=True)
            # supervision: feed lost, cutscene, no lane for too long → driving not allowed
            self._junction_hold(now, v, sd)
            if self.ww_latched:
                self.guard = "Wrong side of the road: moving back right"
            elif self.oncoming.wrong:
                self.guard = "Wrong side of the road: oncoming traffic on our right"
            elif self.lost_lane_latched:
                self.guard = "Lost lane (out of ODD)"
            elif self.junction_hold:
                self.guard = "Junction: take over or set a GPS route"
            elif self._video_age(now) > self.sup.frozen_stop_s:
                self.guard = "Video frozen"  # _drive_frozen brakes
            elif not fresh:
                self.guard = "No video / speed estimate"
            elif now - self.sm.recv_time["modelV2"] > 1.0:
                # openpilot stays engaged for seconds on its last plan (2026-12-19)
                if sd.active and v > 1.0 and not self.guard.startswith("No model"):
                    self.stop_until = now + self.sup.brake_hold_s
                    self.stop_steer = float(self.out[0])
                elif not engaged_once and v > self.sup.start_roll_mps and not human_drive:
                    self.start_roll_t = self.start_roll_t or now
                    if now - self.start_roll_t > self.sup.start_roll_s:
                        if now >= self.stop_until:
                            print(f"[opbridge] the car rolls at {3.6 * v:.0f} km/h and openpilot has no output yet -> braking", flush=True)
                        self.stop_until, self.stop_steer = now + 0.5, 0.0
                else:
                    self.start_roll_t = None
                self.guard = "No model output from openpilot"
            elif self.stats["letterbox"] >= 3:
                self.guard = "Cutscene (letterbox)"
            else:
                self.guard = ""
            if self.fuel.empty:
                self.guard = "Out of fuel"
            if self.pace.slow:
                self.guard = f"Computer too slow ({self.pace.hz:.0f} pictures/s): close other programs"
            if now < self.gave_up_until and not self.guard:
                self.guard = "Stuck: recovery gave up"
            if self.vis_failed and self.aeb is not None and not self.guard:
                self.guard = "AEB unavailable (YOLO failed)"
            # camera swung to the side while driving (> 35° for 1 s; camera lag
            # in turns is only 15–20°): openpilot is not seeing ahead → disengage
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
                # openpilot disengaged; the adapter follows the route line and hands back after the turn (lane visible)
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

            # openpilot quit on its own (excessiveActuation, commIssue... locked out from re-engaging) while we still
            # want to drive: the car would just coast (2026-11-20: locked out on a 50 km/h curve, the car coasted 15 s
            # with nobody in control and drifted into the oncoming lane) → brake to a stop along the last heading
            if self.op_was_active and not sd.active and want and v > 1.0 and not self.on_foot:
                self.stop_until = max(self.stop_until, now + self.sup.op_fault_brake_s)
                self.stop_steer = float(self.out[0])
                ev = [str(e.name) for e in self.sm["onroadEvents"]][:3]
                print(f"[opbridge] openpilot dropped out while driving {ev} -> braking to a stop", flush=True)
            self.op_was_active = bool(sd.active)
            self._drive(sd.active and fresh and not self.guard, v, now, fresh)
            if self.speed_pred is not None:
                # we only know the throttle we sent while we are the ones driving (openpilot
                # engaged, not recovering, driver not on the gas); otherwise reset to zero
                if self.driving and not self.rec_phase and not self.gas_override and fresh:
                    self.speed_pred.step(self.out[1], self.out[2], v, 0.01)
                else:
                    self.speed_pred.reset()
            if rk.frame % 5 == 0:
                self._log(now - t_start, sd, v, a, yaw)
            if rk.frame % 10 == 5:
                self._hud(sd, v, yaw)
            # settings hot reload (opbridge/settings.py): check the modification time once a second
            if rk.frame % 100 == 50:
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
                # wanted: openpilot drives slowly and stops at intersections, so police catch
                # up within minutes, arrest us and respawn us elsewhere (2026-11-21 run 75:
                # wanted 25 s after driving off in a car stolen by breaking the window, caught
                # at 50 s) → stop this run and let the outer loop lose the police first
                print(f"[opbridge] wanted by the police for {self.args.exit_on_wanted_s:.0f} s -> ending the run "
                      "(--exit-on-wanted-s, exit code 5)", flush=True)
                self.exit_code = 5
                break
            # on foot must last a while (≥ 10 s): if a brief flicker ended the run, it would end
            # immediately after a long stretch without engagement (route following in a parking lot)
            if (self.args.exit_on_foot_s > 0 and self.on_foot and self.foot_since is not None
                    and time.monotonic() - self.foot_since > min(10.0, self.args.exit_on_foot_s)
                    and now - self.last_active_t > self.args.exit_on_foot_s):
                # for automated testing: once the player is out of the car (dragged out, car
                # taken back, died and respawned) there is nothing to test; end this run early
                print(f"[opbridge] on foot, not engaged for {self.args.exit_on_foot_s:.0f} s -> ending the run "
                      "(--exit-on-foot-s)", flush=True)
                self.exit_code = 3
                break
            rk.keep_time()
        self.shutdown()


    def _wait_on_map(self, now: float, engageable: bool) -> bool:
        """--start-from-map, once per main loop turn until the game runs. False: give up, the game stays paused."""
        ms = self.map_start
        fresh = now - self.sm.recv_time["modelV2"] < 0.3
        button = ms.update(now, fresh, engageable, self.map_view)
        if self.sender is not None:
            self.sender.send(Pad(buttons={"close": BTN_CIRCLE, "handbrake": BTN_CROSS}.get(button, 0)), CMD_AUTOPILOT if button else 0)
        if ms.state == "done":
            self.hud_seen_t = now
            print("[opbridge] start: openpilot has output, " + ("the map is closed -> driving" if ms.presses else
                                                                  "the game is not paused -> driving"), flush=True)
        elif ms.state == "failed":
            print("[opbridge] start: " + ("the map does not close" if ms.presses else "no output from openpilot")
                  + " -> ending the run (exit code 6)", flush=True)
        return ms.state != "failed"

    def shutdown(self) -> None:
        try:
            self._park()
        except Exception as e:  # noqa: BLE001  finish normally even if parking fails
            print(f"[opbridge] WARNING: the car was not braked to a stop: {e!r}", flush=True)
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
            # open-loop replay: the recorded car ignores openpilot's commands, so
            # excessiveActuation is bound to fire spuriously and write a persistent alert
            # that blocks the next onroad (hardwared's no_excessive_actuation).
            # Acknowledge it when replay ends (= pressing Acknowledge in the UI).
            from openpilot.common.params import Params

            pr = Params()
            if pr.get("Offroad_ExcessiveActuation") is not None:
                pr.remove("Offroad_ExcessiveActuation")
                print("[opbridge] replay: cleared latched Offroad_ExcessiveActuation (open loop cannot satisfy it)")
        print(f"[opbridge] log: {self.log_dir}")


def main() -> None:
    ap = build_parser(__doc__)
    # read the settings first: the [run] section holds defaults for these flags (the command
    # line still overrides); a bad setting stops here instead of halfway through a drive
    pre, _ = ap.parse_known_args()
    try:
        style = [ROOT / "configs/style_aggressive.toml"] if pre.style == "aggressive" else []
        settings = Settings(files=[*DEFAULT_FILES, *style, *pre.settings], sets=pre.set_,
                            run_keys={x.dest for x in ap._actions if x.dest not in ("help", "settings", "set_")})
    except SettingsError as e:
        sys.exit(f"[opbridge] settings: {e}")
    ap.set_defaults(**settings.run)
    args = ap.parse_args()

    br = GTA6Bridge(args, settings)
    signal.signal(signal.SIGINT, lambda *_: br.quit.set())
    signal.signal(signal.SIGTERM, lambda *_: br.quit.set())
    br.run()
    sys.exit(br.exit_code)


if __name__ == "__main__":
    main()
