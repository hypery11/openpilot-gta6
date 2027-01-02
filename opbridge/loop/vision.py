"""YOLO thread: lead car confirmation, AEB obstacles, ego car position in the frame, on-foot/riding detection.

Part of GTA6Bridge split out of opbridge/run.py: self is the GTA6Bridge; all state is created in GTA6Bridge.__init__.
"""

from __future__ import annotations

import queue
import time
import cv2
from opbridge.aeb import AebConfig, Cam as AebCam, obstacles as aeb_obstacles, own_box, own_car_lengths, whole_ego
from opbridge.redlight import EVERY_S, find_red, still_red
from opbridge.supervisor import VEH_PASSING, PassingTraffic
from opbridge.egocar import car_box, door_threat, near_traffic, on_foot, pick_ego, police_lights, riding
from opbridge.egocar import fmt as fmt_rect
from opbridge.wrongway import with_far, yellow_left_relaxed, yellow_lines, yellow_lines_dim, yellow_lines_far
from opbridge.common import box_iou
from opbridge.crossing import camera_yaw_rate

ROOF_V_MIN = 6.0  # m/s: below this the road between two samples hardly moves and looks as still as our own car


class VisionMixin:
    def vision_loop(self) -> None:
        """Background YOLO (raw chase-camera frame, about 10 Hz):
        - AEB: cars/people on the path ahead → distance → Aeb.observe;
        - ego occlusion: while driving forward, sample our own car box every 5th run → stable and different from the current
          one → virtual camera background rebuild table."""
        det, light_t = None, -1e9
        ego_cfg = self.ego_finder.cfg if self.ego_finder is not None else self.settings["ego_finder"]
        while not self.exit.is_set():
            try:
                t, nv12, ego_ok = self.vis_q.get(timeout=0.5)
            except queue.Empty:
                continue
            bgr = cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12)
            h, w = bgr.shape[:2]
            try:
                if det is None:
                    if self.ego_finder is not None:
                        det = self.ego_finder.detector
                    else:
                        from opgta6.vision.detector import ObjectDetector

                        det = ObjectDetector(conf=0.25)
                    print(f"[opbridge] detector: {det.model_path.stem}"
                          + ("" if det.large else " (the small one, it sees people and motorbikes late: "
                             "run uv run python tools/export_yolo_coreml.py)"), flush=True)
                dets = det.detect(bgr)
            except Exception as e:  # noqa: BLE001
                print(f"[opbridge] YOLO failed ({e}): AEB off, ego mask stays as is -> disengaging", flush=True)
                self.vis_failed = True
                self.vis_q = None
                return
            if self.map_start.waiting:
                continue  # a picture of the map
            pitch = self.packer.src_pitch_deg if self.profile.vcam is not None else self.chase.pitch_deg
            cam = AebCam(focal=self.chase.focal * w / self.chase.width, width=w, height=h,
                         height_m=self.chase.height_m, pitch_deg=pitch)
            own_cfg = own_car_lengths(AebConfig() if self.aeb is None else self.aeb.cfg, self.geo_k)
            ego_now = pick_ego(dets, w, h, ego_cfg)
            self.pass_ego = ego_now or getattr(self, "pass_ego", None)  # as measured in start_overtakers.py: the last one seen
            if ego_now is not None:
                ego_now = whole_ego(dets, ego_now, cam, own_cfg)
            # Start hold (RedHold before the car has driven): vehicles that drive past us and on ahead
            if self.red_hold.holding and not self.red_hold.driven:
                boxes = []
                for d in dets:
                    if d.name not in VEH_PASSING or d.conf < 0.35:
                        continue
                    z = tuple(float(c) / s for c, s in zip(d.xyxy, (w, h, w, h)))
                    if self.pass_ego is not None and PassingTraffic._iou(z, self.pass_ego) > 0.35:
                        continue
                    boxes.append(z)
                self.passing.update(t, boxes)
            elif self.passing.tracks or self.passing.passes:
                self.passing.reset()
            if self.want_light and time.monotonic() - light_t > EVERY_S:  # the small detector takes up to 62 ms, the large one nothing: it has just looked
                light_t = time.monotonic()
                if self.side_road is not None and not self.red_hold.driven:
                    try:
                        free = self.side_road.none_ahead(bgr)
                    except Exception:  # noqa: BLE001  unknown: red lights count
                        free = False
                    if free and not self.no_side_road:
                        print("[opbridge] no junction in sight on the minimap: red lamps do not count for this start", flush=True)
                    self.no_side_road = free
                try:
                    green_s = self.green_light.update(light_t, bgr)
                    if green_s:
                        if light_t > self.green_until:
                            print("[opbridge] the traffic light is green" + (" now" if green_s > 2.0 else ""), flush=True)
                        self.green_until = max(self.green_until, light_t + green_s)
                        self.red_light_t, self.red_lamp = -1e9, None
                    if light_t > self.green_until:
                        conf, lamp = find_red(bgr, det)
                        known = self.red_lamp  # cleared by the main loop as soon as the car moves
                        self.red_conf, self.red_by_colour = conf, False
                        if lamp is not None:
                            self.red_light_t, self.red_lamp = light_t, lamp
                        elif known is not None and still_red(bgr, known):
                            self.red_light_t, self.red_by_colour = light_t, True
                except Exception as e:  # noqa: BLE001  a broken light check must not take AEB down
                    if not self.light_failed:
                        print(f"[opbridge] the red-light check failed ({e}): red lights do not count", flush=True)
                    self.light_failed = True
            # Traffic cones / construction barriers (YOLO has no such class): color-detected boxes go only to AEB and
            # the HUD, not to the ego-car or on-foot logic
            cones = []
            if self.args.cones == "on":
                try:
                    from opbridge.cones import cone_boxes  # noqa: PLC0415

                    ego_c = ego_now
                    if ego_c is None and getattr(self.packer, "ego_rect", None) is not None:
                        # no ego found in this frame: use the measured ego box (with margin)
                        x0e, y0e, x1e, y1e = self.packer.ego_rect
                        ego_c = (x0e, y0e, x1e, y1e)
                    cones = cone_boxes(bgr, ego_c or (0.38, 0.48, 0.62, 0.90), dets)
                except Exception:  # noqa: BLE001  a broken color detector must not take AEB down
                    cones = []
            # Always, not only with --exit-on-wanted-s: the anti-carjack rule needs it too (2026-12-20, D82: an officer with his
            # gun drawn stood at the door, a star was on, and the car drove off from him)
            if time.monotonic() - self.wanted_check_t > 1.0:
                self.wanted_check_t = time.monotonic()
                try:
                    from tools.wanted import is_wanted  # noqa: PLC0415

                    wd = is_wanted(bgr)
                except Exception:  # noqa: BLE001  a broken wanted-level detector must not take AEB down
                    wd = False
                self.wanted_since = (self.wanted_since or self.wanted_check_t) if wd else None
            # Player outside the vehicle (dragged out, car taken back): a person at the center and no own car for 1 s
            # straight → send no commands
            tv = time.monotonic()
            if ego_now is not None:
                self.ego_seen_t = tv
            if near_traffic(dets, w, h, ego_now):
                self.traffic_t = tv
            if riding(dets, w, h):
                self.bike_t = tv
            # Riding a motorcycle seen from behind, the rider often hides the bike and YOLO misses it → it looks like
            # "one person in the middle" (2026-11-22, Beach Island intersection: taken as on foot while riding, run
            # ended after 45 s). Seen riding a two-wheeler in the last 20 s → on-foot needs 6 s straight
            foot_need = 15.0 if self.args.bike else 6.0 if tv - self.bike_t < 20.0 else 1.0
            looking_back = tv <= self.ego_hold_until or self._cam_misaligned(tv, 120.0)
            # Already on foot: not used, or standing next to a parked car would count as being back in ours
            own_place = None if self.on_foot else getattr(self.packer, "ego_rect", None)
            if not self.on_foot and own_place is None:
                # not measured while driving yet: where our car stood at the start (D205, egocar.StartPlace)
                self.start_place.add(tv, ego_now, on_foot(dets, w, h, looking_back, None))
                own_place = self.start_place.place
            if on_foot(dets, w, h, looking_back, own_place):
                self.foot_since = self.foot_since or tv
                self.veh_since = None
                # --bike: from behind, a rider already looks like "one person in the middle" (stopped or riding slowly)
                # → only a crash (_maybe_on_foot latch: still moving within 3 s before the on-foot look began) counts as
                # on foot (2026-11-27 runs 39–42: waiting at red lights and
                # slow riding in parking lots were taken as getting off)
                bike_hold = self.args.bike and getattr(self, "_fall_fs", None) != self.foot_since
                if not self.on_foot and tv - self.foot_since > foot_need and not bike_hold:
                    self.on_foot = True
                    self.start_place.reset()  # back in a car may be another car, another place
                    print("[opbridge] player is on foot (not in a vehicle): no output until back in a car", flush=True)
            else:
                self.foot_since = None
                # Back in the vehicle needs our own car seen for 1.5 s straight: standing at the roadside, YOLO
                # sometimes takes a nearby car for ours, and engaging on one flash sends stick input → the character
                # walks around in the road (2026-11-20 run 3).
                # Motorcycles are too narrow for pick_ego: seen riding a two-wheeler, or not looking on foot with
                # --bike, counts as back on the vehicle
                if self.on_foot and (ego_now is not None or riding(dets, w, h) or self.args.bike):
                    self.veh_since = self.veh_since or tv
                    if tv - self.veh_since > 1.5:
                        self.on_foot = False
                        self.veh_since = None
                        # may be a different car: camera geometry differs, recalibrate pitch
                        self.ap_reset_why = "back in a vehicle"
                        self.steer_id_reset = True  # steering characteristics may differ too
                        self.gain_adapt_reset = True
                        if self.cam_height is not None:
                            self.cam_height.reset(self.speed_scale)
                            self.cam_height.body_now = None
                        if self.ego_finder is not None:
                            self.ego_finder.reset()
                        print("[opbridge] player is back in a vehicle", flush=True)
                else:
                    self.veh_since = None
            # For the HUD: everything YOLO saw in this frame (normalized boxes, at most 20, highest confidence first).
            # The HUD does not draw our own car (it is still used internally for the virtual camera occlusion box)
            boxes = []
            for d in sorted(list(dets) + cones, key=lambda d: -d.conf):
                b = [float(d.xyxy[0]) / w, float(d.xyxy[1]) / h, float(d.xyxy[2]) / w, float(d.xyxy[3]) / h]
                if ego_now is not None and box_iou(b, ego_now) > 0.5:
                    continue
                boxes.append((d.name, round(float(d.conf), 2), [round(q, 3) for q in b]))
            self.vis_dets = (time.monotonic(), boxes[:20], None)
            onc, v_own = self.oncoming, self.oncoming_v
            passing = v_own is not None
            if v_own is None:
                v_own = getattr(self, "sameway_v", None)  # wrong-side latch: only watch for traffic going our way (D365, run.py)
            if v_own is None or self.recovery.active or self._cam_misaligned(time.monotonic(), 25.0):
                onc.tracks.clear()  # not driving, or the camera looks elsewhere
            else:
                onc.update(time.monotonic(), boxes, v_own, focal_w=cam.focal / w, aspect=w / h, height_m=cam.height_m,
                           pitch_deg=cam.pitch_deg, cam_x=self.chase.x_m, passing=passing, curv=self.path_curv)
            ego_bb = ego_now
            if ego_bb is None and getattr(self.packer, "ego_rect", None) is not None:
                x0e, y0e, x1e, y1e = self.packer.ego_rect
                ego_bb = (x0e + ego_cfg.margin_x, y0e + self.mask_margin_top, x1e - ego_cfg.margin_x, y1e - ego_cfg.margin_bottom)
            v_cross = self.cross_v
            if v_cross is None or self.recovery.active or ego_bb is None or self._cam_misaligned(time.monotonic(), 60.0):
                self.cross.reset()
                self.side_hold.reset()
            else:
                self.cross.update(time.monotonic(), [(n_, c_, b_) for n_, c_, b_ in boxes], ego_bb, v_cross,
                                  camera_yaw_rate(self.arrow_deg), focal_w=cam.focal / w, aspect=w / h,
                                  height_m=cam.height_m, pitch_deg=cam.pitch_deg,
                                  ego_len_m=own_cfg.ego_len_m,
                                  heading_deg=self.arrow_deg or 0.0, curv=self.path_curv)
                turn = self.turn
                self.side_hold.update(time.monotonic(), boxes, turn.side if turn is not None and turn.phase == "manual" else None, v_cross,
                                      route=True)
            self.bb_dets = (time.monotonic(), [(d.name, float(d.conf), tuple(float(q) for q in d.xyxy)) for d in dets],
                            ego_bb or (0.40, 0.52, 0.60, 0.84))
            # A police car with its lights on is visible: anti-carjack must not drive off (driving off while an officer
            # walks up to check = resisting arrest; that is how 2026-11-28 run 65 got a wanted level)
            for d in dets:
                if d.name in ("car", "truck") and d.conf >= 0.35:
                    bx = (float(d.xyxy[0]) / w, float(d.xyxy[1]) / h, float(d.xyxy[2]) / w, float(d.xyxy[3]) / h)
                    if (ego_now is None or box_iou(list(bx), list(ego_now)) < 0.5) and police_lights(bgr, bx):
                        self.police_t = tv
                        break
            # Someone at the car door (the owner or a passer-by trying to drag the character out): record the time;
            # _drive drives off when stopped (opbridge/egocar.py door_threat).
            # Only use the ego box YOLO actually found in this frame: when the default box does not match the real body,
            # the driver in the rear window falls in the "door band" (2026-11-27 run 64: three false triggers, camera
            # beside the car, close to the rear).
            # The ego box must look like the usual chase view (lower-center of the frame, big enough): when the camera
            # ends up filming from across the street (2026-11-28 run 79, onto a sidewalk from a dark alley), the car is
            # small in the middle of the frame and every passing pedestrian falls in the "door band"
            chase_view = ego_now is not None and ego_now[2] - ego_now[0] >= 0.13 and ego_now[3] >= 0.75
            if not self.on_foot and chase_view and door_threat(dets, w, h, ego_now):
                self.door_threat_since = self.door_threat_since or tv
                self.door_threat_t = tv
            elif tv - self.door_threat_t > 0.3:
                self.door_threat_since = None
            if self.ego_finder is not None and ego_ok:
                self.vis_n += 1
                if self.vis_n % 5 == 0:
                    self.ego_finder.add(t, ego_now)
                    vy = self.vc_vy
                    if ego_cfg.roof and self.ego_finder.whole is not None and vy is not None and vy[0] >= ROOF_V_MIN \
                            and abs(vy[1]) <= 0.04 and abs(self.arrow_deg) <= 3.0:  # straight: our car stays in its place
                        self.ego_finder.roof.add(nv12[:h], self.ego_finder.whole)
                    rect = self.ego_finder.estimate(t)
                    if self.cam_height is not None and self.ego_finder.whole is not None:
                        self.cam_height.body_now = float(self.ego_finder.whole[2] - self.ego_finder.whole[0])
                    if self.ego_finder.changed(rect, self.packer.ego_rect_wanted) and self.packer.set_ego_rect(rect):
                        self.mask_margin_top = self.ego_finder.margin_top
                        print(f"[opbridge] ego-car mask -> {fmt_rect(rect)} (seen {self.ego_finder.n_seen}, "
                              f"missed {self.ego_finder.n_miss})", flush=True)
            if self.aeb is not None:
                mr = None
                if getattr(self.packer, "ego_rect", None) is not None:
                    mr = car_box(self.packer.ego_rect, self.mask_margin_top, ego_cfg)
                ego = own_box(ego_now, mr, cam, own_cfg)
                # The corridor follows the car's heading (minimap arrow angle) and bends with the current path curvature
                # (openpilot's or route following's)
                self.aeb.observe(time.monotonic(), aeb_obstacles(list(dets) + cones, ego, cam, own_cfg, heading_deg=self.arrow_deg,
                                                                 curv=self.path_curv, memo=self.aeb.memo,
                                                                 t=time.monotonic()),
                                 forward=not self.recovery.active and not self._cam_misaligned(time.monotonic(), 45.0))
            if self.wrongway is not None and not self.on_foot:
                self.ww_n += 1
                if self.ww_n % 2 == 0:
                    try:
                        pitch = self.packer.src_pitch_deg
                        others = [(float(d.xyxy[0]) / w, float(d.xyxy[1]) / h, float(d.xyxy[2]) / w, float(d.xyxy[3]) / h)
                                  for d in dets if d.name in ("car", "truck", "bus", "person", "motorcycle", "bicycle")]
                        view = (bgr, self.chase.hfov_deg, self.chase.height_m, self.chase.x_m, pitch, ego_bb, self.arrow_deg)
                        self.ww_dim = yellow_lines_dim(*view, cfg=self.wrongway.cfg, exclude=others)
                        # GPS line on our right: is the center line of the road beyond the junction there as well? Not from
                        # a standstill: at a red light we are still in our own lane before it (D423)
                        if self.ww_both or (self.beside is not None and self.beside <= -self.yellow_and_line.line_m
                                            and (self.own_v or 0.0) > 1.0):
                            self.ww_dim = with_far(self.ww_dim, yellow_lines_far(*view, cfg=self.wrongway.cfg, exclude=others))
                        self.ww_white = []
                        lines = self.ww_dim if self.ww_both else yellow_lines(*view, self.wrongway.cfg, exclude=others,
                                                                              white=self.ww_white)
                        c = self.wrongway.cfg
                        # yellow only on the right: is there yellow paint on the left after all (looser test)? Then we are
                        # right of the centre line and a white line was read as yellow (D231, WrongWayConfig.left_relaxed)
                        self.ww_left = (yellow_left_relaxed(*view, cfg=c, exclude=others)
                                        if c.left_relaxed and not self.ww_both and lines and all(q.y_m < -c.side_m for q in lines)
                                        else [])  # not while YellowAndLine holds it (not replayed)
                    except Exception as e:  # noqa: BLE001  a broken detector must not take AEB down
                        print(f"[opbridge] wrong-way check failed ({e}): off", flush=True)
                        self.wrongway = None
                        continue
                    tw = time.monotonic()
                    was = self.wrongway.active
                    el = self.ego_lane  # openpilot's own lane, if fresh: a yellow line well beyond it is not the center line
                    lane = (el[1], el[2]) if el is not None and tw - el[0] < 0.3 else None
                    self.wrongway.update(tw, lines + self.ww_left, self.own_v, lane=lane,
                                         yaw=self.vc_vy[1] if self.vc_vy is not None else None, driving=self.op_was_active)
                    self.ww_lines, self.ww_t = lines, tw
                    if self.wrongway.active != was:
                        print("[opbridge] wrong side of the road: yellow line on our right"
                              + (" (we drove over it)" if self.wrongway.crossed_t == tw else "") if self.wrongway.active
                              else "[opbridge] right side of the road again (yellow line on our left)", flush=True)
