"""Perception integration layer: loads perception modules per config, runs them once per frame, and fuses the results into a Plan for the controller.

Lateral source priority (lateral_source = "auto"):
  1. openpilot (not in shadow mode and confident enough) -> path
  2. lane lines (confident enough) -> quadratic lane-center path
  3. minimap GPS route -> heading error (or the route polyline)
Longitudinal: speed from openpilot pose or optical flow; lead car / emergency braking from YOLO + LeadTracker;
a turn ahead on the minimap lowers the suggested speed.
A module that fails to load (missing model file, etc.) only disables that module; the others are unaffected.
"""

from __future__ import annotations

import math
import time
import traceback
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..plan import Plan
from ..types import Frame
from .config import AppConfig, resolve


def offset_path(path: np.ndarray, d: float) -> np.ndarray:
    """Shift a path d meters along its left normal (left positive). In curves changing y alone is wrong; shift along the normal."""
    p = np.asarray(path, dtype=float)
    if abs(d) < 1e-6 or len(p) < 2:
        return p.copy()
    t = np.gradient(p, axis=0)
    n = np.linalg.norm(t, axis=1, keepdims=True)
    t = t / np.maximum(n, 1e-9)
    return p + d * np.stack([-t[:, 1], t[:, 0]], axis=1)


def _get(obj: Any, *names: str, default: Any = None) -> Any:
    """Try attribute names in order (result dataclass field names differ slightly between modules)."""
    if obj is None:
        return default
    for n in names:
        if isinstance(obj, dict) and n in obj:
            return obj[n]
        if hasattr(obj, n):
            v = getattr(obj, n)
            if v is not None:
                return v
    return default


@dataclass
class ModuleState:
    name: str
    enabled: bool
    instance: Any = None
    error: str = ""
    last_ms: float = 0.0
    result: Any = None
    calls: int = 0
    timings: list[float] = field(default_factory=list)


class PerceptionPipeline:
    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        pc = cfg.perception
        self.mods: dict[str, ModuleState] = {
            n: ModuleState(n, en)
            for n, en in (
                ("minimap", pc.minimap),
                ("lanes", pc.lanes),
                ("detector", pc.detector),
                ("flow", pc.flow),
                ("openpilot", pc.openpilot),
            )
        }
        self._shape: tuple[int, int] | None = None
        self.cam = None  # CameraModel (built from the resolution of the first frame)
        self.v_est: float | None = None
        self.yaw_rate: float | None = None
        self.op_agree_s = 0.0  # time openpilot has continuously agreed with the other sources (for shadow-mode evaluation)
        self.route_offset = cfg.perception.route_offset_m  # lateral offset minimap route -> lane center (learned online)
        self.route_offset_n = 0
        self.on_lanes = False  # lateral source hysteresis state
        self.on_openpilot = False  # openpilot lane line hysteresis state
        self._ctl_status = None
        from collections import deque

        self._v_hist: deque = deque(maxlen=max(1, cfg.perception.speed_median_n))
        self._v_filt: float | None = None
        self._v_t: float | None = None
        self._launch_t0: float | None = None  # start time of launch mode (camera off-center)
        self._hold_t0: float | None = None  # start time of holding straight in highway mode (no lane lines visible)
        self._hold_m = 0.0  # accumulated distance held straight
        self._hold_tl = 0.0
        self._maneuver_side = 0.0  # side chosen for turn/approach (+1 left, -1 right)
        self._foot_n = 0  # consecutive frames judged "player on foot (not in a vehicle)"
        self._car_n = 0

    # ------------------------------------------------------------ init
    def _init_modules(self, width: int, height: int) -> None:
        pc = self.cfg.perception
        try:
            from ..vision.camera_model import CameraModel

            self.cam = CameraModel(
                width=width, height=height, hfov_deg=pc.cam_hfov_deg, cam_height_m=pc.cam_height_m,
                pitch_deg=pc.cam_pitch_deg, x_m=pc.cam_x_m,
            )
        except Exception as e:  # noqa: BLE001
            self.cam = None
            print(f"[perception] cannot build CameraModel: {e}")
        builders = {
            "minimap": self._build_minimap,
            "lanes": self._build_lanes,
            "detector": self._build_detector,
            "flow": self._build_flow,
            "openpilot": self._build_openpilot,
        }
        for name, m in self.mods.items():
            if not m.enabled:
                continue
            try:
                m.instance = builders[name]()
            except Exception as e:  # noqa: BLE001
                m.instance = None
                m.error = f"{type(e).__name__}: {e}"

    def _build_minimap(self):
        from ..vision.minimap import MinimapConfig, MinimapRoute

        p = resolve(self.cfg.perception.minimap_config)
        cfg = MinimapConfig.load(p) if p.exists() and hasattr(MinimapConfig, "load") else MinimapConfig()
        return MinimapRoute(cfg)

    def _build_lanes(self):
        from ..vision.lanes import LaneDetector

        try:
            return LaneDetector(cam=self.cam)
        except TypeError:
            return LaneDetector(self.cam)

    def _build_detector(self):
        from ..vision.detector import LeadTracker, ObjectDetector

        p = resolve(self.cfg.perception.detector_model)
        if not p.exists():
            cands = sorted(resolve("models/yolo").glob("*.mlpackage"))
            if not cands:
                raise FileNotFoundError(f"YOLO Core ML model not found ({p}); run tools/export_yolo_coreml.py")
            p = cands[0]
        det = ObjectDetector(str(p))
        from ..vision.detector import LeadTrackerConfig

        pc = self.cfg.perception
        tcfg = LeadTrackerConfig(ego_front_m=pc.ego_front_m)
        if pc.ego_box_norm:
            tcfg.ego_box_norm = tuple(float(x) for x in pc.ego_box_norm)
        trk = LeadTracker(cfg=tcfg, cam=self.cam)
        return (det, trk)

    def _build_flow(self):
        from ..vision.flow import FlowSpeedEstimator

        try:
            return FlowSpeedEstimator(cam=self.cam)
        except TypeError:
            return FlowSpeedEstimator(self.cam)

    def _build_openpilot(self):
        from ..models.openpilot import OpenpilotDriver, make_camera

        pc = self.cfg.perception
        p = resolve(pc.openpilot_model)
        if not p.exists():
            raise FileNotFoundError(f"openpilot model not found ({p}); run tools/fetch_openpilot_model.py")
        w, h = self._shape[1], self._shape[0]
        cam = make_camera(width=w, height=h, hfov_deg=pc.cam_hfov_deg, height_m=pc.cam_height_m,
                          pitch_deg=pc.cam_pitch_deg)
        # The model's expected-delay input: measured loop latency (training range about 0.15-0.65 s)
        lat = min(0.65, max(0.15, self.cfg.lateral.theta_loop_s))
        vh = None
        if pc.openpilot_virtual_hood:
            from ..models.op_geometry import VirtualHood

            vh = VirtualHood(src_x_m=pc.cam_x_m, virt_x_m=pc.openpilot_virt_x_m)
        return OpenpilotDriver(str(p), cam, backend=pc.openpilot_backend, latency_s=lat, vhood=vh)

    def status_lines(self) -> list[str]:
        out = []
        for m in self.mods.values():
            if not m.enabled:
                out.append(f"{m.name}: disabled (config)")
            elif self._shape is None:
                out.append(f"{m.name}: loads on first frame")
            elif m.instance is None:
                out.append(f"{m.name}: load failed - {m.error}")
            else:
                out.append(f"{m.name}: OK")
        return out

    # ------------------------------------------------------------ per frame
    def _run(self, name: str, fn) -> Any:
        m = self.mods[name]
        if m.instance is None:
            m.result = None
            return None
        t0 = time.perf_counter()
        try:
            m.result = fn(m.instance)
        except Exception as e:  # noqa: BLE001
            m.result = None
            if m.calls < 3:
                print(f"[perception] {name} error: {e}")
                traceback.print_exc()
        m.last_ms = (time.perf_counter() - t0) * 1e3
        m.calls += 1
        return m.result

    def process(self, frame: Frame, ctl_status=None) -> Plan:
        self._ctl_status = ctl_status
        h, w = frame.height, frame.width
        if self._shape != (h, w):
            first = self._shape is None
            self._shape = (h, w)
            self._init_modules(w, h)
            if first:
                for s in self.status_lines():
                    print(f"[perception] {s}")
        bgr = frame.bgr()
        t_s = frame.t_capture_ns / 1e9
        mm = self._run("minimap", lambda m: m.process(bgr))
        det_res = self._run("detector", lambda dt: dt[0].process(bgr, frame.t_capture_ns))
        boxes = [d.xyxy for d in det_res.detections] if det_res is not None else None  # lane lines mask out vehicles
        ln = self._run("lanes", lambda m: m.process(bgr, boxes=boxes))
        fl = self._run("flow", lambda m: m.process(frame))
        op = self._run("openpilot", lambda m: m.step(frame, v_ego=self.v_est, t_ns=frame.t_capture_ns))
        dets_lead = None
        if det_res is not None:
            # Lead-car corridor bends along the predicted path (lane lines first, then minimap route)
            path, curv = self._corridor(ln, mm)
            lead = None
            try:
                lead = self.mods["detector"].instance[1].update(
                    det_res, t_s=t_s, frame_wh=(w, h), path_xy=path, curvature=curv)
            except Exception as e:  # noqa: BLE001
                if self.mods["detector"].calls < 3:
                    print(f"[perception] LeadTracker error: {e}")
            dets_lead = (det_res, lead)
            self.mods["detector"].result = dets_lead
        return self._fuse(frame, mm, ln, fl, dets_lead, op)

    @staticmethod
    def _corridor(ln, mm):
        from ..control.lateral import lane_to_path

        if ln is not None and float(_get(ln, "confidence", default=0.0)) >= 0.4:
            off = _get(ln, "lateral_offset_m")
            if off is not None:
                hd = float(_get(ln, "heading_rad", default=0.0))
                cv = float(_get(ln, "curvature", default=0.0))
                return lane_to_path(float(off), hd, cv), cv
        if mm is not None and _get(mm, "found", default=False):
            route = _get(mm, "route_xy")
            if route is not None and len(route) >= 3:
                return np.asarray(route, float), _get(mm, "curvature_ahead")
        return None, None

    # ------------------------------------------------------------ fusion
    def _fuse(self, frame: Frame, mm, ln, fl, dets_lead, op) -> Plan:
        pc = self.cfg.perception
        plan = Plan(t_capture_ns=frame.t_capture_ns)
        # Speed: openpilot pose first (usable in shadow mode too), then optical flow
        v_op = None
        op_valid = op is not None and bool(getattr(op, "valid", False))
        if op_valid:
            v_op = float(op.pose_v[0])
        v_fl = _get(fl, "v_mps", "speed_mps", "v_est", "speed")
        fl_ok = v_fl is not None and bool(_get(fl, "valid", "ok", default=True))
        op_ok = v_op is not None and math.isfinite(v_op)
        if pc.speed_source == "openpilot":
            v = v_op if op_ok else (float(v_fl) if fl_ok else None)
        else:  # auto / flow: optical flow first (median error about 2% on simulator ground truth); openpilot only when it fails
            v = float(v_fl) if fl_ok else (v_op if op_ok and pc.speed_source == "auto" else None)
        if v is not None:
            # Speed filter: in the dark optical flow occasionally produces absurd values (e.g. 28 measured at a real 14 m/s) -> used raw they make longitudinal control slam the brakes.
            # First take the median of recent readings to drop single outliers, then limit the rate of change (speed can't jump instantly)
            v = max(0.0, v * pc.speed_scale)
            self._v_hist.append(v)
            vm = float(np.median(self._v_hist))
            t_now = frame.t_capture_ns / 1e9
            if self._v_filt is None or self._v_t is None:
                self._v_filt = vm
            else:
                dt = min(0.5, max(1e-3, t_now - self._v_t))
                a = pc.speed_max_accel
                self._v_filt = self._v_filt + float(np.clip(vm - self._v_filt, -a * dt, a * dt))
            self._v_t = t_now
            self.v_est = self._v_filt
            plan.debug["v_raw"] = v
        plan.debug["v_op"] = v_op
        plan.debug["v_flow"] = None if v_fl is None else float(v_fl)
        plan.v_est = self.v_est
        yaw = _get(fl, "yaw_rate", "yaw_rate_rps")
        if op_valid:
            yaw = float(op.pose_w[2])
        plan.debug["yaw_rate"] = yaw

        src = pc.lateral_source
        lat_used = None
        # openpilot: its "confidence" predicts whether a human would take over and is often red in normal driving, so it can't be a gate;
        # use valid (warmed up, finite outputs) + the probabilities of both ego lane lines instead.
        lane_thr = pc.openpilot_lane_off if self.on_openpilot else pc.openpilot_lane_on
        op_lane_ok = op_valid and float(min(op.lane_line_probs[1], op.lane_line_probs[2])) > lane_thr
        self.on_openpilot = op_lane_ok
        if op_valid:
            plan.debug["op_lane_probs"] = [round(float(x), 2) for x in op.lane_line_probs]
            try:
                x_car = pc.openpilot_virt_x_m if pc.openpilot_virtual_hood else pc.cam_x_m
                ll = np.asarray(op.lane_lines)  # (4, 33, 2): x forward, y left; origin at the (virtual) camera
                xq = -x_car  # body center x in camera coordinates
                yl = float(np.interp(xq, ll[1, :, 0], ll[1, :, 1]))
                yr = float(np.interp(xq, ll[2, :, 0], ll[2, :, 1]))
                plan.debug["op_center_m"] = round(-(yl + yr) / 2, 3)  # ego offset from the ego lane center, + = right of center
                plan.debug["op_lane_width_m"] = round(yl - yr, 2)
            except Exception:  # noqa: BLE001
                pass
        if op_lane_ok and (src == "openpilot" or (src == "auto" and not pc.openpilot_shadow)):
            xy = np.asarray(op.plan_xy, dtype=float).copy()
            # Model path origin is directly below the (virtual) camera -> convert to body frame (chase camera is behind the car -> add a negative x; the virtual hood camera is near the front)
            xy[:, 0] += pc.openpilot_virt_x_m if pc.openpilot_virtual_hood else pc.cam_x_m
            xy = xy[xy[:, 0] > 0.5]
            if len(xy) >= 3:
                plan.path_xy = xy
                plan.curvature = float(op.desired_curvature)
                lat_used = "openpilot"
            else:
                # Stopped (or very slow): openpilot's trajectory is very short (it predicts it won't move); after removing the camera's offset behind the car no points remain
                # -> draw an arc from its desired curvature as the path (near 0 when stopped = start straight; switch back to the full trajectory once moving)
                from ..control.lateral import lane_to_path

                plan.path_xy = lane_to_path(0.0, 0.0, float(op.desired_curvature))
                plan.curvature = float(op.desired_curvature)
                plan.debug["op_arc"] = True
                lat_used = "openpilot"
        # Highway mode (openpilot only) with no lane lines visible: hold heading straight (go straight through junctions), with speed and time limits
        t_now = frame.t_capture_ns / 1e9
        st_ = getattr(self._ctl_status, "state", None)
        engaged_ = st_ is not None and getattr(st_, "value", str(st_)) != "disabled"
        if not engaged_:
            self._hold_t0, self._hold_m = None, 0.0  # reset on disengage (openpilot can't see lane lines while stopped anyway)
        if lat_used is None and src == "openpilot" and pc.openpilot_hold_fallback and op_valid:
            if self._hold_t0 is None:
                self._hold_t0, self._hold_m, self._hold_tl = t_now, 0.0, t_now
            # Limit "blind straight" driving by distance traveled (stopped time doesn't use it up); time is only a backstop
            self._hold_m += max(0.0, self.v_est or 0.0) * min(0.5, max(0.0, t_now - self._hold_tl))
            self._hold_tl = t_now
            plan.debug["hold_m"] = round(self._hold_m, 1)
            if self._hold_m <= pc.openpilot_hold_max_m and t_now - self._hold_t0 <= pc.openpilot_hold_max_s:
                plan.path_xy = None
                plan.heading_err_rad = 0.0
                plan.target_speed = pc.openpilot_hold_speed if plan.target_speed is None else min(plan.target_speed, pc.openpilot_hold_speed)
                lat_used = "hold"
        elif lat_used == "openpilot":
            self._hold_t0, self._hold_m = None, 0.0
        # Lane lines
        ln_conf = float(_get(ln, "confidence", default=0.0))
        # Hysteresis: switch to lane lines at confidence >= lanes_on_conf, leave below lanes_off_conf
        self.on_lanes = ln_conf >= (pc.lanes_off_conf if self.on_lanes else pc.lanes_on_conf)
        lane_tuple = None
        off = _get(ln, "lateral_offset_m", "offset_m")
        if ln is not None and off is not None and ln_conf >= pc.lanes_off_conf:
            lane_tuple = (float(off), float(_get(ln, "heading_rad", "heading", default=0.0)),
                          float(_get(ln, "curvature", default=0.0)))
        if lat_used is None and lane_tuple is not None and self.on_lanes and src in ("auto", "lanes"):
            plan.lateral_offset_m = lane_tuple[0]
            plan.debug["lane_tuple"] = lane_tuple
            lat_used = "lanes"
        # Minimap
        mm_found = bool(_get(mm, "found", default=False))
        if mm_found:
            he = _get(mm, "heading_err_far_rad", "heading_err_rad", "heading_err_near_rad")
            route = _get(mm, "route_xy", "route_m", "polyline_m")
            route = np.asarray(route, dtype=float) if route is not None and len(route) >= 3 else None
            # When both sources are reliable, learn online the lateral difference "lane center - GPS line" 10 m ahead
            if route is not None and lane_tuple is not None and ln_conf >= pc.lanes_on_conf:
                from ..control.lateral import lane_to_path, path_point_at_arclength

                pl = path_point_at_arclength(lane_to_path(*lane_tuple), 10.0)
                pr = path_point_at_arclength(offset_path(route, self.route_offset), 10.0)
                if pl is not None and pr is not None:
                    resid = float(pl[1] - pr[1])  # lane center relative to the "corrected route"
                    plan.debug["lane_route_resid"] = round(resid, 2)
                    converged = self.route_offset_n >= 60
                    if converged and abs(resid) > 1.6:
                        # Lane lines differ from the GPS route by more than half a lane: most likely locked onto the next lane -> don't trust lane lines in this frame
                        if lat_used == "lanes":
                            lat_used = None
                            plan.lateral_offset_m = None
                            plan.debug.pop("lane_tuple", None)
                        plan.debug["lanes_rejected"] = True
                    elif not converged or abs(resid) < 1.0:
                        a = 0.05 if not converged else 0.01
                        self.route_offset = float(np.clip(self.route_offset + a * resid, -4.0, 4.0))
                        self.route_offset_n += 1
            plan.debug["route_offset"] = round(self.route_offset, 2)
            # Camera not behind the car (after stopping, GTA's chase camera doesn't swing back by itself; the minimap rotates with the camera) -> the route heads sideways/backward from the start.
            # Don't steer from the minimap then: a route bearing over the first 8 m above the threshold counts as unusable (blocks engaging, triggers soft disengage while driving)
            misaligned = False
            if route is not None:
                d8 = np.hypot(route[:, 0], route[:, 1])
                j = int(np.argmax(d8 >= 8.0)) if d8.max() >= 8.0 else len(route) - 1
                ang = math.degrees(math.atan2(route[j, 1], route[j, 0]))
                plan.debug["mm_start_deg"] = round(ang, 1)
                misaligned = abs(ang) > pc.minimap_max_start_deg
                if misaligned:
                    plan.debug["mm_misaligned"] = True
            if lat_used is None and src in ("auto", "minimap") and not misaligned:
                if route is not None:
                    plan.path_xy = offset_path(route, self.route_offset)
                plan.heading_err_rad = None if he is None else float(he)
                lat_used = "minimap"
            turn = _get(mm, "turn_ahead")
            turn_d = _get(mm, "turn_distance_m", "turn_ahead_dist_m")
            if turn and turn_d is not None and turn_d < 60 and not misaligned:
                plan.target_speed = 8.0 if turn_d < 30 else 11.0  # slow down before a turn at the junction ahead
            ca = _get(mm, "curvature_ahead", "curvature_preview")
            if ca is not None and not misaligned:
                plan.debug["curvature_ahead"] = float(ca)
        # Route beside/behind the car (the control loop has already swung the camera back with R3, so the direction is trustworthy) -> turn toward the route's side at low speed (turn);
        # route on the minimap but too far from the car (parking lot, roadside) -> drive toward the nearest route point (approach).
        # Both are capped at turn_speed_mps for at most turn_max_s seconds (timeout -> perception invalid -> gentle stop); hitting something makes recovery reverse with opposite lock (three-point turn).
        maneuver = None
        t_now = frame.t_capture_ns / 1e9
        # Only at launch / very low speed (when navigation wants a turn or U-turn while driving, we can't suddenly cut across lanes in traffic; that's the navigation version's job)
        slow_now = self.v_est is None or self.v_est < pc.turn_max_start_speed or self._launch_t0 is not None
        if lat_used is None and src in ("auto", "minimap") and slow_now:
            if mm_found and plan.debug.get("mm_misaligned") and plan.debug.get("mm_start_deg") is not None:
                maneuver = ("turn", math.radians(float(plan.debug["mm_start_deg"])))
            elif mm is not None and not mm_found and _get(mm, "approach_xy") is not None:
                ax, ay = _get(mm, "approach_xy")
                maneuver = ("approach", math.atan2(ay, ax))
                plan.debug["mm_approach_m"] = round(math.hypot(ax, ay), 1)
        if maneuver is not None:
            # With the route almost directly behind (> 150 deg), +/-180 deg flips side with noise -> keep the side chosen last time
            name, ang = maneuver
            if abs(math.degrees(ang)) > 150.0 and self._maneuver_side != 0.0:
                ang = math.copysign(abs(ang), self._maneuver_side)
                maneuver = (name, ang)
            else:
                self._maneuver_side = math.copysign(1.0, ang) if ang != 0 else self._maneuver_side
            st = getattr(self._ctl_status, "state", None)
            engaged = st is not None and getattr(st, "value", str(st)) != "disabled"
            if not engaged:
                self._launch_t0 = None  # allow engaging; the timer starts only after engaging
            elif self._launch_t0 is None:
                self._launch_t0 = t_now
            if self._launch_t0 is None or t_now - self._launch_t0 <= pc.turn_max_s:
                name, ang = maneuver
                lim = math.radians(pc.turn_max_heading_deg)
                plan.path_xy = None
                plan.heading_err_rad = float(np.clip(ang, -lim, lim))
                plan.target_speed = min(plan.target_speed if plan.target_speed is not None else 1e9, pc.turn_speed_mps)
                plan.debug["maneuver_deg"] = round(math.degrees(ang), 1)
                lat_used = name
        else:
            self._launch_t0 = None
            self._maneuver_side = 0.0
        # Lead car and emergency braking
        if dets_lead is not None:
            _, lead = dets_lead
            if lead is not None:
                plan.lead_ttc_s = _get(lead, "ttc_s", "ttc")
                plan.lead_dist_m = _get(lead, "dist_m", "distance_m")
                plan.emergency_brake = bool(_get(lead, "emergency_brake", "emergency", default=False))
        # openpilot steering but no lane lines visible (night, unmarked road): its laneless path tends to drift toward the shoulder -> slow down
        if lat_used == "openpilot" and pc.openpilot_lowconf_lane > 0 and op_valid:
            lane_min = float(min(op.lane_line_probs[1], op.lane_line_probs[2]))
            if lane_min < pc.openpilot_lowconf_lane:
                cap = pc.openpilot_lowconf_speed
                plan.target_speed = cap if plan.target_speed is None else min(plan.target_speed, cap)
                plan.debug["op_lowconf"] = round(lane_min, 2)
        if pc.openpilot_use_stop and op_valid and bool(op.should_stop) and lat_used == "openpilot":
            plan.stop_request = True
        plan.sources = [lat_used] if lat_used else []
        plan.valid = lat_used is not None
        plan.confidence = {
            "openpilot": float(min(op.lane_line_probs[1], op.lane_line_probs[2])) if op_valid else 0.0,
            "lanes": ln_conf,
            "minimap": float(_get(mm, "confidence", default=0.6)),
            "turn": 0.5,
            "approach": 0.5,
            "hold": 0.5,
        }.get(lat_used, 0.0)
        plan.debug["lat_source"] = lat_used or "none"
        plan.debug["timings_ms"] = {n: round(m.last_ms, 1) for n, m in self.mods.items() if m.instance is not None}
        self._update_shadow(plan, op if op_valid else None)
        # Cinematic/cutscene view (black bars top and bottom): not a drivable picture
        if self._letterbox(frame):
            plan.valid = False
            plan.sources = []
            plan.confidence = 0.0
            plan.debug["lat_source"] = "cinematic"
            plan.debug["cinematic"] = True
        # Player not in a vehicle (dragged out, respawned after arrest, walking): a large human shape at the ego-car position in the screen center, and no own car seen
        elif self._on_foot(dets_lead, frame.width, frame.height):
            plan.valid = False
            plan.sources = []
            plan.confidence = 0.0
            plan.debug["lat_source"] = "on_foot"
            plan.debug["on_foot"] = True
        return plan

    @staticmethod
    def _letterbox(frame) -> bool:
        """Top and bottom 4% of rows are uniform black (NV12 limited-range black = 16) with a normal middle -> cinematic black bars."""
        try:
            y = frame.gray()
        except Exception:  # noqa: BLE001
            return False
        h = y.shape[0]
        k = max(2, int(0.04 * h))
        top, bot, mid = y[:k], y[-k:], y[h // 3: 2 * h // 3]
        return (float(top.mean()) < 22.0 and float(bot.mean()) < 22.0 and float(top.std()) < 3.0
                and float(bot.std()) < 3.0 and float(mid.mean()) > 30.0)

    def _on_foot(self, dets_lead, w: int, h: int) -> bool:
        if dets_lead is None or w <= 0 or h <= 0:
            return self._foot_n >= 3
        det_res, _lead = dets_lead
        trk = self.mods["detector"].instance[1] if self.mods["detector"].instance is not None else None
        eb = getattr(trk, "ego_box", None)
        if eb is None:
            return False
        ex0, ey0, ex1, ey1 = (float(v) for v in eb)
        person = car = False
        for d in getattr(det_res, "detections", []):
            x0, y0, x1, y1 = (float(v) for v in d.xyxy)
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            inside = ex0 <= cx <= ex1 and ey0 <= cy <= ey1
            if d.name == "person" and inside and (y1 - y0) > 0.25 * h and d.conf >= 0.5:
                person = True
            elif d.name in ("car", "truck", "bus") and inside and (x1 - x0) > 0.15 * w:
                car = True
        if person and not car:
            self._foot_n, self._car_n = self._foot_n + 1, 0
        else:
            self._car_n += 1
            if self._car_n >= 5:
                self._foot_n = 0
        return self._foot_n >= 3

    def _update_shadow(self, plan: Plan, op) -> None:
        """openpilot shadow-mode evaluation: accumulate agreement time while its curvature is close enough to the current steering source."""
        if op is None or plan.debug.get("lat_source") in (None, "none", "openpilot"):
            return
        k_op = _get(op, "desired_curvature")
        if k_op is None:
            return
        plan.debug["op_curvature"] = float(k_op)

    # ------------------------------------------------------------ display
    def draw(self, img: np.ndarray, plan: Plan) -> np.ndarray:
        for name in ("lanes", "minimap", "detector", "openpilot", "flow"):
            m = self.mods[name]
            if m.instance is None or m.result is None:
                continue
            try:
                if name == "detector":
                    det, trk = m.instance
                    det_res, lead = m.result
                    det.draw(img, det_res)
                    if lead is not None:
                        trk.draw(img, lead)
                elif name == "openpilot":
                    # The HUD (ui.draw_hud) top-left area reaches y~125 (720p basis) -> put the openpilot text panel below it, don't overlap
                    m.instance.draw(img, m.result, hud_org=(10.0, 135.0))
                else:
                    m.instance.draw(img, m.result)
            except Exception as e:  # noqa: BLE001
                if m.calls < 3:
                    print(f"[perception] {name}.draw error: {e}")
        return img

    def draw_on_camera(self, raw_bgr: np.ndarray, plan: Plan, rectifier) -> np.ndarray:
        """Camera mode "windshield view": draw the overlay on a black layer, then project it back onto the raw camera picture with the inverse homography."""
        if self._shape is None:
            return raw_bgr
        H = getattr(rectifier, "homography", None)  # undistorted camera pixels -> screen pixels
        if H is None:
            return raw_bgr
        layer = np.zeros((self._shape[0], self._shape[1], 3), np.uint8)
        self.draw(layer, plan)
        import cv2

        sx = self._shape[1] / rectifier.config.out_size[0]
        sy = self._shape[0] / rectifier.config.out_size[1]
        S = np.diag([sx, sy, 1.0])  # scale when the perception frame and rectified output sizes differ
        H_inv = np.linalg.inv(S @ np.asarray(H))
        warped = cv2.warpPerspective(layer, H_inv, (raw_bgr.shape[1], raw_bgr.shape[0]), flags=cv2.INTER_NEAREST)
        mask = warped.any(axis=2)
        raw_bgr[mask] = (0.35 * raw_bgr[mask] + 0.65 * warped[mask]).astype(np.uint8)
        return raw_bgr

    def hud_lines(self, plan: Plan) -> list[str]:
        t = plan.debug.get("timings_ms", {})
        return [f"src {plan.debug.get('lat_source', 'none')} ofs={plan.debug.get('route_offset', 0):+.2f}  "
                + " ".join(f"{k[:3]}={v:.0f}" for k, v in t.items())]

    def summary(self, plan: Plan) -> dict:
        return {
            "t_capture_ns": plan.t_capture_ns, "valid": plan.valid, "src": plan.debug.get("lat_source"),
            "curvature": plan.curvature, "heading_err": plan.heading_err_rad, "lat_off": plan.lateral_offset_m,
            "v_est": plan.v_est, "yaw_rate": plan.debug.get("yaw_rate"), "ttc": plan.lead_ttc_s,
            "ebrake": plan.emergency_brake, "op_k": plan.debug.get("op_curvature"),
            "timings_ms": plan.debug.get("timings_ms"),
            # For evaluation (tools/drive_report.py)
            "op_lanes": plan.debug.get("op_lane_probs"), "op_center": plan.debug.get("op_center_m"),
            "op_width": plan.debug.get("op_lane_width_m"), "v_raw": plan.debug.get("v_raw"),
            "v_op": plan.debug.get("v_op"), "v_flow": plan.debug.get("v_flow"), "target_speed": plan.target_speed,
            "lead_dist": plan.lead_dist_m, "op_lowconf": plan.debug.get("op_lowconf"), "op_arc": plan.debug.get("op_arc"),
        }
