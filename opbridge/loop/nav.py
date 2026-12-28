"""Navigation: OCR of turn instructions, lane direction, route following (pure pursuit on the route line), junction hold,
route probing.

Part of GTA6Bridge split out of opbridge/run.py: self is the GTA6Bridge; all state is created in GTA6Bridge.__init__.
"""

from __future__ import annotations

import math
import queue
import time
import cv2
import numpy as np
from opgta6.protocol import BTN_R3, CMD_AUTOPILOT, Pad
from opbridge.fuel import red_pump
from opbridge.navinstr import arrow_heading, read_turn, rotate_route, route_cues
from opbridge.routeodo import read_route_distance, save_ratio, save_scale
from opbridge.supervisor import line_beside, route_shift
from opbridge.turnassist import (ForwardEnd, kept_offset, lane_line_offset, offset_path, real_path, route_is_behind, route_side)
from opbridge.wrongway import recovery_path
from opbridge.minimap_dest import road_around_arrow
from opbridge.state import (lane_heading_deg)
from opbridge.common import EGO_X_M


def arrow_doubtful(a: float | None, jumped: bool, since_press: float) -> bool:
    """The minimap has swung round but the new arrow angle is not known yet: turned with the old one, the GPS line would point backwards
    (2026-12-20: in 99 % of 453 R3 presses while following the route the target jumped by more than 30 deg, median 163).
    a: accepted angle; jumped: read, but far from the last one and not confirmed; since_press: seconds since we pressed R3."""
    return a is None and (jumped or since_press < 1.2)


class NavMixin:
    def _say_water(self) -> None:
        if time.monotonic() - getattr(self, "_water_said", -1e9) > 10.0:
            self._water_said = time.monotonic()
            print("[opbridge] the way to the GPS line leads through water -> not going there", flush=True)

    def odo_loop(self) -> None:
        """Background (2 Hz): navigation OCR. Turn instruction → TurnAssist; remaining distance → speed scale calibrator
        (the scale is replaced whenever a window yields a result)."""
        while not self.exit.is_set():
            self.odo_step = ("idle", time.monotonic())
            try:
                t, nv12 = self.odo_q.get(timeout=0.5)
            except queue.Empty:
                continue
            self.odo_step = ("fuel light", time.monotonic())
            bgr = cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12)
            if t - self.fuel_t >= 0.4:
                self.fuel_t = t
                if self.fuel.see(t, red_pump(bgr)):
                    print("[opbridge] LOW FUEL: the pump light above the minimap is on", flush=True)
            if self.turn is not None:
                self.odo_n += 1
                follow = self.turn.manual
                # when route following (10 Hz), OCR runs on only a third of the samples
                if not follow or self.odo_n % 3 == 0:
                    try:
                        now = time.monotonic()
                        self.odo_step = ("turn instruction OCR", now)
                        self.turn_instr = (now, self.dist_check.update(now, read_turn(bgr)))
                    except Exception:  # noqa: BLE001  unreadable = no instruction
                        self.turn_instr = (time.monotonic(), None)
                    try:
                        self.odo_step = ("route cues", time.monotonic())
                        self.route_cue = (time.monotonic(), route_cues(bgr, self.nav_minimap))
                    except Exception:  # noqa: BLE001
                        self.route_cue = (time.monotonic(), None)
                # Minimap route line (camera frame) → car-heading frame:
                # rotation = direction of the player arrow on the minimap
                res = None
                try:
                    self.odo_step = ("minimap arrow and route", time.monotonic())
                    a = arrow_heading(bgr)
                    res = self.nav_route.process(bgr)
                    rc = res.route_xy if res.found else None
                    ap = getattr(res, "approach_xy", None)
                    d_ap = math.hypot(ap[0], ap[1]) if ap is not None else 0.0
                    conn = getattr(res, "connector_xy", None)
                    across = res.reason.startswith("route_across_terrain")
                    if rc is None and conn is not None and len(conn) >= 2:
                        # Route is far, but reachable along a road on the minimap
                        # (opgta6/vision/minimap.py _connector): drive along it
                        rc = conn
                    # too far: do not cut straight across (yards, fences and fields wreck the car)
                    elif rc is None and 1.0 < d_ap < 35.0:
                        # Route beside us but too far from the arrow (stopped on grass, in a parking lot, at the
                        # roadside), or only a short piece visible (route heads behind the car, off the minimap): drive
                        # toward the nearest route point (a straight line at least 15 m long; if it is behind, loop
                        # around), and once on the route the minimap shows the real route (2026-11-20:
                        # the route was right there, yet we sat waiting because of "no route")
                        L_ap = max(d_ap, 15.0)
                        n_ap = max(2, int(L_ap))
                        ux, uy = ap[0] / d_ap, ap[1] / d_ap
                        rc = np.stack([np.linspace(0.0, ux * L_ap, n_ap), np.linspace(0.0, uy * L_ap, n_ap)], axis=1)
                    if rc is not None and self.nav_route.over_water(rc):
                        self._say_water()
                        rc, across = None, True
                    if rc is not None:
                        self.real_route_t = time.monotonic()
                    elif time.monotonic() - self.real_route_t > 8.0 and a is not None and abs(a) < 35.0 and not across:
                        # (Route on the far side of grass and not connected by road → do not drive the straight cyan
                        # line; drive our own road and GTA re-routes.)
                        # Minimap draws no route (parking lots, under overpasses: the piece from the player to the road
                        # network is not drawn) but cyan is visible (destination pin at the edge, broken route): hand
                        # route following a 15 m short path in that direction; once
                        # on the road network the minimap draws the real route.
                        # Also counts as "destination set" (the remaining-distance
                        # text is unreadable when minimap icons cover it).
                        # 2026-11-21 run 78: a self-storage lot under an overpass, stood still for 90 s
                        from opbridge.minimap_dest import cyan_direction  # noqa: PLC0415

                        cd = cyan_direction(bgr)
                        if cd is not None:
                            self.dest_seen_t = time.monotonic()
                            th = math.radians(cd[0])  # camera frame (right positive)
                            rc = np.stack([np.linspace(0.0, 15.0 * math.cos(th), 15),
                                           np.linspace(0.0, -15.0 * math.sin(th), 15)], axis=1)
                            if self.nav_route.over_water(rc):
                                self._say_water()
                                rc = None
                except Exception as e:  # noqa: BLE001
                    a, rc = None, None
                    res = None
                    if time.monotonic() - getattr(self, "_route_err_t", -1e9) > 10.0:
                        self._route_err_t = time.monotonic()
                        print(f"[opbridge] minimap route failed: {e!r}", flush=True)
                if rc is None and res is not None and time.monotonic() - getattr(self, "_route_dbg_t", -1e9) > 10.0:
                    self._route_dbg_t = time.monotonic()
                    print(f"[opbridge] minimap route: none ({res.reason}, approach {res.approach_xy})", flush=True)
                tn = time.monotonic()
                jumped = False
                if a is not None and abs((a - self.arrow_deg + 180.0) % 360.0 - 180.0) > 40.0:
                    # Jump of 40° or more: accept only if the next reading is close too (detection misreads now and
                    # then; a real turn, e.g. an R3 camera reset, is confirmed by the next reading)
                    pend, self.arrow_pending = self.arrow_pending, a
                    if pend is None or abs((a - pend + 180.0) % 360.0 - 180.0) > 15.0:
                        a, jumped = None, True
                else:
                    self.arrow_pending = None
                self.arrow = (tn, a)
                self.odo_done_t = tn
                self.odo_step = ("route line in the car frame", tn)
                if a is not None:
                    self.arrow_deg = a
                    self.hud_seen_t = tn  # minimap player arrow readable = HUD shown (not during cutscene cameras)
                    ring = road_around_arrow(bgr, night_blue=True, blocks=True)  # arrow readable = minimap is drawn; D157: sidewalk = block colour
                    if self.offroad.update(tn, ring):
                        print(f"[opbridge] minimap: {'off the road' if self.offroad.state else 'back on the road'} "
                              f"(road {ring[0]:.2f}, terrain {ring[1]:.2f})", flush=True)
                    # Project openpilot's planned path onto the minimap: how far ahead the whole car is on grass
                    # (MinimapRoute.path_terrain). The model path is in virtual camera coordinates (1 m ahead of the car
                    # center, y right positive, along the heading); the
                    # minimap is chase camera up → rotate by −arrow angle
                    mp = self.model_path
                    if res is not None and mp is not None and tn - mp[0] < 0.5:
                        car = np.stack([mp[1] + 1.0, -mp[2]], axis=1)
                        pc = self.nav_route.path_terrain(rotate_route(car, -a))
                        self.path_off = (tn, None if pc is None else pc[0])
                if follow and arrow_doubtful(a, jumped, tn - self.cam_reset_t):
                    rc = None  # the follower carries the last line along (RouteFollower.step)
                rx_car = rotate_route(rc, self.arrow_deg) if rc is not None else None
                side = route_shift(rx_car)
                self.route_strip = (self.nav_route.strip_between(rx_car, self.arrow_deg)
                                    if (side is not None and side < -2.0) or (line_beside(rx_car) or 0.0) < -2.0 else None)
                self.route_xy = (tn, rx_car)
                # straight fill from the car to the first point the minimap draws: only for the drawn route itself (a connector,
                # approach or cyan-direction path is not one)
                self.route_fill = float(res.start_gap_m or 0.0) if (rx_car is not None and res is not None and res.found
                                                                   and rc is res.route_xy) else 0.0
                if rc is not None:
                    self.route_seen_t = tn
                if self.route_xy[1] is not None and self.lane_hold and not follow:
                    # while openpilot keeps the lane: where the route line is beside the car
                    yl = lane_line_offset(self.route_xy[1])
                    if yl is not None:
                        self.line_samples.append((tn, yl))
                if follow:
                    continue  # no distance calibration while route following (saves time)
            self.odo_step = ("distance OCR", time.monotonic())
            self.odo_k += 1
            if self.odo_k % 4 == 0 or not (self.calib is None or self.rec_phase):
                # remaining distance on the minimap: readable = destination set (for route probing)
                lab = read_route_distance(bgr)
                if lab is not None:
                    self.dest_seen_t = time.monotonic()
            else:
                lab = None
            if self.rec_phase and self.true_ratio is not None:
                self.true_ratio.drop()
            if self.calib is None or self.rec_phase:
                continue  # reverse recovery: navigation distance grows
            # D173 (2026-12-23): the cyan route line behind the text left the guard without readings for 4 s on a ramp; the
            # darkest-channel reading goes to the guard only (it drops readings that do not continue the line), not to the
            # speed scale, the true-speed ratio or "destination set". Replay of 56 recordings: route speed +5.8 % of the time,
            # 7 of 8 extra take-overs on readings that continue the line, 1 from a misread (35 km/h taken for 42)
            lab_g = lab if lab is not None or self.route_guard is None else read_route_distance(bgr, darkest=True)
            if lab_g is None:
                continue
            if self.route_guard is not None:
                with self.lock:
                    n0 = self.route_guard.activations
                    self.route_guard.add_gt(t, lab_g[0])
                    n1, vr = self.route_guard.activations, self.route_guard.v_route
                    q = self.true_ratio.add_gt(t, lab[0]) if lab is not None else None
                if q is not None:
                    save_ratio(q, self.profile.name)
                    print(f"[opbridge] true speed is {q:.2f} x the estimate with this vehicle -> set speed "
                          f"{self.true_ratio.set_speed(self.args.cruise_kph)} km/h", flush=True)
                if n1 > n0:
                    print(f"[opbridge] speed estimate far too low: the GPS route says {3.6 * (vr or 0.0):.0f} km/h "
                          f"-> throttle off, speed corrected", flush=True)
            if lab is None:
                continue  # a darkest-channel reading only: not for learning
            if self.true_ratio is not None and self.true_ratio.ratio != 1.0:
                # A tall vehicle: the set speed is corrected instead. The calibrator would creep up window by window (D35:
                # 0.854 -> 0.905), and that speed also steers: right speed with the too tight curvature = oversteer.
                self.calib.reset_window(t)
                continue
            old = self.speed_scale
            cal = self.calib
            new = cal.add_gt(t, lab[0])
            if new is not None and cal is self.calib:  # not replaced meanwhile (another vehicle, _camera_height)
                self.speed_scale = new
                save_scale(self.calib.keep, self.profile.name)
                print(f"[opbridge] speed scale {old:.3f} -> {new:.3f} ({self.calib.last_info})", flush=True)

    def _junction_hold(self, now: float, v: float, sd) -> None:
        """Braked to a stop by the model where there are no lane markings and no route (intersections, road ends) → hold
        and wait for the driver. Without navigation openpilot does not turn at intersections; releasing cruise drives
        straight through (2026-11-20: into the hedge across the road). With a route, route following makes the turn;
        released when lanes become visible, the car is driven off, or the
        driver double-taps Create again (meaning "I'm responsible, go")."""
        md = self.sm["modelV2"]
        if float(md.action.desiredAcceleration) <= -0.6:
            self.e2e_brake_t = now
        rx = self.route_xy
        has_route = rx is not None and rx[1] is not None and now - rx[0] < 2.0
        # "Navigation active" looks at whether a route was read in the last 15 s (route_seen_t is updated by the nav
        # thread): the route is often briefly unreadable (on dirt slopes, minimap covered by icons, route heading behind
        # the car), and those seconds must not count as "no navigation, wait at the intersection for the driver";
        # 2026-11-20 run 13: route lost for 2 s → stuck in place for over 60 s
        route_recent = now - self.route_seen_t < 15.0
        # A car within 25 m ahead = queueing (the lead car hides the lane lines), not an intersection (2026-11-20: false
        # trigger in a traffic jam, released 1 s later)
        lo = self.sm["radarState"].leadOne
        if (bool(lo.present) and float(lo.dRel) < 25.0) or (
                self.aeb is not None and self.aeb.obs is not None and now - self.aeb.obs_t < 0.5 and self.aeb.obs.gap_m < 15.0):
            self.obstacle_t = now
        # 3 s memory: YOLO detections flicker (2026-11-20: AEB braked from 10 m to 0 m and stopped behind the lead car,
        # which happened to go undetected at the moment of stopping → mistaken for an intersection)
        queue = now - self.obstacle_t < 3.0
        if not self.junction_hold:
            # The model braked deliberately within 2 s before stopping (intersection: hard brake at 234 s → stopped at
            # 236.5 s); a sudden stop from hitting something does not count
            # (side impact at a level crossing: last braking 5 s earlier)
            if (sd.active and v < 0.5 and self.lane_src == "none" and now - self.e2e_brake_t < 2.0 and not route_recent
                    and not queue and not (self.turn is not None and self.turn.active)):
                self.junction_hold = True
                self.junction_clear_t = None
                print("[opbridge] stopped where the road has no lane and there is no GPS route (junction / road end) "
                      "-> holding; take over, or set a GPS route", flush=True)
            return
        clear = self.lane_src != "none" or has_route or v > 2.0
        self.junction_clear_t = (self.junction_clear_t or now) if clear else None
        if self.junction_clear_t is not None and now - self.junction_clear_t > 1.0:
            self.junction_hold = False
            print("[opbridge] junction hold cleared", flush=True)

    def _update_lane(self) -> None:
        md = self.sm["modelV2"]
        if len(md.laneLines) == 4 and len(md.laneLines[1].x) > 1:
            self.lane_deg, self.lane_src = lane_heading_deg(
                [list(ln.x) for ln in md.laneLines], [list(ln.y) for ln in md.laneLines], list(md.laneLineProbs),
                [list(e.x) for e in md.roadEdges], [list(e.y) for e in md.roadEdges], list(md.roadEdgeStds), x0=EGO_X_M,
                min_prob=self.args.gate_lane_prob)
            if len(md.laneLineProbs) == 4:
                # our own lane for the wrong-side check (vision thread): right ego line at the car (m, right positive), the
                # lower probability of the two ego lines
                rl = float(np.interp(EGO_X_M, list(md.laneLines[2].x), list(md.laneLines[2].y)))
                self.ego_lane = (time.monotonic(), rl, float(min(md.laneLineProbs[1], md.laneLineProbs[2])))
        else:
            self.lane_deg, self.lane_src = None, "none"

    def _follow_path(self, now: float, real: bool = True):
        """Route-follow path: the route line (car-heading frame) shifted into our lane (line_y = route line position
        measured before route following began). No fresh route → None. real: in real metres (opbridge/mapscale.py), for
        steering; otherwise in the minimap's configured metres, which the "route is behind us" checks were tuned with."""
        rx = self.route_xy
        fresh_route = rx is not None and rx[1] is not None and now - rx[0] <= 0.6
        # Wrong-way but the route is behind us (needs a U-turn): on the wrong side of a divided highway, right of the
        # yellow line is the median, not our lane (2026-11-21 run 40: driving right of the yellow line → onto the
        # median's dirt slope, the trailer got stuck) → no right shift, follow the route's U-turn
        wrong = self.ww_latched or self.oncoming.wrong
        behind = fresh_route and route_is_behind(rx[1])
        # A yellow line on our right alone does not tell the wrong carriageway from the left shoulder of a one-way road (US
        # motorways and ramps have a yellow left edge line). "Route behind us" is judged once, from the first route reading
        # after the yellow-line latch, while the car still points along the road: our own way back to the right turns the
        # car, and the route then reads as behind (2026-12-22 D127: on the left shoulder of a ramp, route ahead at the latch
        # ("GPS line +0.0 m, arrow +1 deg"); 6 s later it read 90-120 deg behind, the turn-around at full lock and 3 km/h
        # spun the car into another car and the guard rail. Same in D45 and D46: 4 of the 7 turn-arounds in live drives were
        # on one-way roads with all traffic going our way). Vehicles coming towards us (oncoming.wrong) need no such check.
        if self.ww_latched and getattr(self, "ww_behind", None) is None and fresh_route:
            self.ww_behind = bool(behind)
        wrong_carriageway = wrong and behind and (self.oncoming.wrong or bool(getattr(self, "ww_behind", None)))
        if wrong_carriageway and not self.ww_uturn_said:
            self.ww_uturn_said = True
            print("[opbridge] wrong side and the GPS route is behind us (wrong carriageway) -> turning around "
                  "along the route instead of crossing the yellow line", flush=True)
        if self.ww_latched and now - self.ww_t < 1.0 and not wrong_carriageway:
            wp = recovery_path(self.ww_lines)
            if wp is not None:
                return wp
        if not fresh_route:
            return None
        off = -self.line_y
        if wrong and not wrong_carriageway:
            off -= 2.0  # wrong-way and no yellow line in this frame: shift the route line (about mid-road) 2 m right
        if self.turn is not None and self.turn.phase == "manual" and self.turn.side == "right":
            # Pure pursuit cuts the inside of a corner = right turns clip the curb
            off += 0.6
        k = self.map_scale.k
        return real_path(rx[1], off, k) if real else offset_path(rx[1], off / k)

    def _follow_fill(self, now: float) -> float:
        """Real metres from the car to the first point the minimap draws of the route (RouteFollower.step fill_m); 0 when the
        route is stale or not the drawn route."""
        rx = self.route_xy
        if rx is None or rx[1] is None or now - rx[0] > 0.6:
            return 0.0
        return self.route_fill * self.map_scale.k

    def _start_follow(self, now: float) -> None:
        """Start route following: keep the route line's lateral position relative to the lane (kept_offset; none measured →
        drive along the line)."""
        self.line_y = kept_offset(self.line_samples, now, self.map_scale.k, self.turn is not None and self.turn.phase == "manual")
        self.follower.reset()
        self.follower.u = self.out[0]  # continue from the current steering, no jump
        self.follow_lost_t = None
        print(f"[opbridge] route following: GPS line is {self.line_y:+.1f} m from our lane ({len(self.line_samples)} samples), "
              f"arrow {self.arrow_deg:+.0f} deg", flush=True)

    def _outer_gap(self, side: str | None) -> float | None:
        """What the model sees: distance from our lane line on the indicated side to the road edge (at 20 m, in m). <
        1.8 = already in the outermost lane."""
        md = self.sm["modelV2"]
        if side not in ("left", "right") or len(md.laneLines) != 4 or len(md.roadEdges) != 2:
            return None
        i_line, i_edge = (1, 0) if side == "left" else (2, 1)
        if md.laneLineProbs[i_line] < 0.3 or md.roadEdgeStds[i_edge] > 1.0:
            return None
        ln, ed = md.laneLines[i_line], md.roadEdges[i_edge]
        y_line = float(np.interp(20.0, list(ln.x), list(ln.y)))
        y_edge = float(np.interp(20.0, list(ed.x), list(ed.y)))
        return (y_line - y_edge) if side == "left" else (y_edge - y_line)

    def _go_forward(self, now: float, why: str) -> None:
        """Route behind us but in traffic: no U-turn (a K-turn, or a U-turn after R3 finds the route, crashes in
        traffic: runs 93 and 95); drive straight ahead for supervisor.go_forward_s instead."""
        self.fwd_until = now + self.sup.go_forward_s
        self.fwd_end = ForwardEnd()
        print(f"[opbridge] {why} but we are in traffic -> no turnaround; going straight ahead for "
              f"{self.sup.go_forward_s:g} s "
              "(openpilot takes over at a lane, GTA reroutes)", flush=True)

    def _in_traffic(self, now: float) -> bool:
        """In road traffic: openpilot was driving within 20 s, or another car was close (within 3 s) and lane lines were
        visible within 5 s. Parking lots full of parked cars and no lane lines → no (a car facing the wrong way at start
        must be able to K-turn out). Minimap shows off-road (woods, fields,
        medians) → no: an openpilot "engage" there mistook road edges in bushes."""
        if self.offroad.active(now) or self.oncoming.wrong:  # against the traffic: going on is worse than turning around
            return False
        return now - self.engaged_t < self.sup.traffic_after_engaged_s or (now - self.traffic_t < 3.0 and now - self.lane_seen_t < 5.0)

    def _route_probe(self, now: float, v: float) -> bool:
        """Stopped, not engaged, no route line for over 6 s (but one seen within 3 minutes = destination set): the route
        is most likely behind us, since the minimap draws only a few meters behind the arrow. Hold R3 to look back: the
        minimap turns with the camera, the route line appears, rotate it back into the car frame by the arrow angle
        (~180°) → if behind, reverse and U-turn toward that side (StuckRecovery.trigger_turnaround,
        with a rear check). Returns True = probing this tick (R3 sent).
        2026-11-21 run 43: after a U-turn recovery the route ended up behind; no lanes and no route visible, it sat
        still doing nothing."""
        wait_s, look_s, cool_s = 6.0, 2.5, 12.0
        if self.probe_phase == "look":
            self.cam_reset_t = now  # do not trigger "camera off → R3 reset" while looking back
            a, rx = self.arrow, self.route_xy
            # The arrow in the same minimap frame is confirmed turned behind the car (> 120°), and the route was
            # computed from that frame (rotated back into the car frame by that arrow angle)
            if (a is not None and a[1] is not None and abs(a[1]) > 120.0 and rx is not None and rx[1] is not None
                    and rx[0] == a[0] and a[0] > self.probe_t + 0.3):
                y = route_side(rx[1])
                self.probe_phase, self.probe_last_t = "", now
                if y is not None and self._in_traffic(now):
                    # Run 95: in the middle of an intersection R3 found the route behind → instant U-turn → hit by a
                    # sports car going straight, its driver got out and attacked
                    self._go_forward(now, f"GPS route found behind us ({'left' if y > -0.5 else 'right'})")
                elif y is not None:
                    side = "left" if y > -0.5 else "right"  # directly behind → turn around to the left
                    if self.recovery.trigger_turnaround(now, 0.05 if side == "left" else -0.05):
                        print(f"[opbridge] GPS route found behind us ({side}) -> turning around", flush=True)
                return False
            if now - self.probe_t > look_s:
                self.probe_phase, self.probe_last_t = "", now
                print("[opbridge] no GPS route behind us either", flush=True)
                return False
            self.sender.send(Pad(buttons=BTN_R3), CMD_AUTOPILOT)
            return True
        has_dest = now - self.route_seen_t < self.sup.route_memory_s or now - self.dest_seen_t < 10.0
        if (v < 0.5 and not self.recovery.active and (self.turn is None or not self.turn.manual)
                and now - self.route_seen_t > wait_s and has_dest and now - self.probe_last_t > cool_s
                and now - self.last_active_t > 5.0 and now - self.t_run0 > wait_s):
            self.probe_starts = [t for t in self.probe_starts if now - t < 180.0]
            if len(self.probe_starts) < 6:
                self.probe_starts.append(now)
                self.probe_phase, self.probe_t = "look", now
                self.cam_reset_t = now
                seen = now - self.route_seen_t
                print(f"[opbridge] no GPS route in view ({'for %.0f s' % seen if seen < 1e5 else 'since the start'}) "
                      "-> looking back (R3) for it", flush=True)
                self.sender.send(Pad(buttons=BTN_R3), CMD_AUTOPILOT)
                return True
        return False
