"""YOLO thread: lead car confirmation, AEB obstacles, ego car position in the frame, on-foot/riding detection.

Part of GTA6Bridge split out of opbridge/run.py: self is the GTA6Bridge; all state is created in GTA6Bridge.__init__.
"""

from __future__ import annotations

import queue
import time
import cv2
from opbridge.aeb import Cam as AebCam, obstacles as aeb_obstacles
from opbridge.egocar import door_threat, near_traffic, on_foot, pick_ego, police_lights, riding
from opbridge.egocar import fmt as fmt_rect
from opbridge.wrongway import yellow_lines
from opbridge.common import box_iou


class VisionMixin:
    def vision_loop(self) -> None:
        """Background YOLO (raw chase-camera frame, about 10 Hz):
        - AEB: cars/people on the path ahead → distance → Aeb.observe;
        - ego occlusion: while driving forward, sample our own car box every 5th run → stable and different from the current
          one → virtual camera background rebuild table."""
        det = None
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
                dets = det.detect(bgr)
            except Exception as e:  # noqa: BLE001
                print(f"[opbridge] YOLO failed ({e}): AEB off, ego mask stays as is -> disengaging", flush=True)
                self.vis_failed = True
                self.vis_q = None
                return
            ego_now = pick_ego(dets, w, h, ego_cfg)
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
            if self.args.exit_on_wanted_s > 0 and time.monotonic() - self.wanted_check_t > 1.0:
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
            if on_foot(dets, w, h):
                self.foot_since = self.foot_since or tv
                self.veh_since = None
                # --bike: from behind, a rider already looks like "one person in the middle" (stopped or riding slowly)
                # → only a crash (_maybe_on_foot latch: still moving within 3 s before the on-foot look began) counts as
                # on foot (2026-11-27 runs 39–42: waiting at red lights and
                # slow riding in parking lots were taken as getting off)
                bike_hold = self.args.bike and getattr(self, "_fall_fs", None) != self.foot_since
                if not self.on_foot and tv - self.foot_since > foot_need and not bike_hold:
                    self.on_foot = True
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
            ego_bb = ego_now
            if ego_bb is None and getattr(self.packer, "ego_rect", None) is not None:
                x0e, y0e, x1e, y1e = self.packer.ego_rect
                ego_bb = (x0e + ego_cfg.margin_x, y0e + ego_cfg.margin_top, x1e - ego_cfg.margin_x, y1e - ego_cfg.margin_bottom)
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
                    rect = self.ego_finder.estimate(t)
                    if self.ego_finder.changed(rect, self.packer.ego_rect_wanted) and self.packer.set_ego_rect(rect):
                        print(f"[opbridge] ego-car mask -> {fmt_rect(rect)} (seen {self.ego_finder.n_seen}, "
                              f"missed {self.ego_finder.n_miss})", flush=True)
            if self.aeb is not None:
                ego = ego_now
                mr = None
                if getattr(self.packer, "ego_rect", None) is not None:
                    # the occlusion box has extra margin → subtract it to get the YOLO box
                    x0, y0, x1, y1 = self.packer.ego_rect
                    mr = (x0 + ego_cfg.margin_x, y0 + ego_cfg.margin_top, x1 - ego_cfg.margin_x, y1 - ego_cfg.margin_bottom)
                if ego is None:
                    ego = mr
                elif mr is not None and box_iou(list(ego), list(mr)) > 0.2:
                    # This frame's ego box ∪ the long-term measured ego box: YOLO splits a semi truck's cab into two
                    # boxes (lower "car", upper sleeper "truck"); picking only one leaves the other half seen as "a lead
                    # car hidden by our roof" at 0 m → AEB keeps braking (2026-11-21 run 55: the semi stood before an
                    # intersection for 3 minutes). A real lead car shows above the
                    # roof line, mostly outside the union box, so it is unaffected
                    ego = (min(ego[0], mr[0]), min(ego[1], mr[1]), max(ego[2], mr[2]), max(ego[3], mr[3]))
                ego = ego or (0.40, 0.52, 0.60, 0.84)  # not measured yet: typical sedan box
                pitch = self.packer.src_pitch_deg if self.profile.vcam is not None else self.chase.pitch_deg
                cam = AebCam(focal=self.chase.focal * w / self.chase.width, width=w, height=h,
                             height_m=self.chase.height_m, pitch_deg=pitch)
                # The corridor follows the car's heading (minimap arrow angle) and bends with the current path curvature
                # (openpilot's or route following's)
                self.aeb.observe(time.monotonic(), aeb_obstacles(list(dets) + cones, ego, cam, self.aeb.cfg, heading_deg=self.arrow_deg,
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
                        lines = yellow_lines(bgr, self.chase.hfov_deg, self.chase.height_m, self.chase.x_m, pitch,
                                             ego_bb, self.arrow_deg, self.wrongway.cfg, exclude=others)
                    except Exception as e:  # noqa: BLE001  a broken detector must not take AEB down
                        print(f"[opbridge] wrong-way check failed ({e}): off", flush=True)
                        self.wrongway = None
                        continue
                    tw = time.monotonic()
                    was = self.wrongway.active
                    self.wrongway.update(tw, lines)
                    self.ww_lines, self.ww_t = lines, tw
                    if self.wrongway.active != was:
                        print("[opbridge] wrong side of the road: yellow line on our right" if self.wrongway.active
                              else "[opbridge] right side of the road again (yellow line on our left)", flush=True)
