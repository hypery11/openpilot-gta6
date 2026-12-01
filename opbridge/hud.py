#!/usr/bin/env python3
"""opbridge HUD: draw what openpilot sees back onto the game picture (chase camera) for a human to monitor.

Every 0.1 s run.py sends one JSON status packet over UDP (127.0.0.1:HUD_PORT): the model's lane lines / road edges / driving
path, lead car, AEB, engagement state, reasons; tools/rp_view.py draws it on screen when received (nothing received = the
plain picture only). All on-screen text is in English.

Coordinates: model output is in the virtual camera's device frame (x forward, y right, z
down, origin = virtual camera) → body → chase camera (pitch = online calibration value).
"""

from __future__ import annotations

import json
import math
import socket
import threading
import time

import cv2
import numpy as np

HUD_PORT = 47110
VIEW_PORT = 47111  # thumbnail JPEG of what openpilot actually sees (virtual camera)
ADVISOR_PORT = 47112  # the same HUD status packet for an external advisor program (optional, not in the public release)
ADVICE_PORT = 47113  # external advisor → tools/rp_view.py: latest advice (text + trajectory)
GREEN, WHITE, GRAY, RED, ORANGE, YELLOW = (80, 220, 80), (240, 240, 240), (160, 160, 160), (60, 60, 230), (0, 150, 255), (0, 220, 255)


def _udp(send: bool) -> socket.socket:
    """macOS limits a UDP datagram to 9216 bytes by default (net.inet.udp.maxdgram
    / default buffer): enlarge the buffer to send packets > 9 KB."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF if send else socket.SO_RCVBUF, 1 << 20)
    return s


class HudSender:
    def __init__(self, port: int = HUD_PORT) -> None:
        self.sock = _udp(True)
        self.addr = ("127.0.0.1", port)

    def send(self, pkt: dict) -> None:
        try:
            self.sock.sendto(json.dumps(pkt, separators=(",", ":")).encode(), self.addr)
        except OSError:
            pass  # nobody watching: fine


class HudReceiver:
    """Receive the latest packet in the background; no new packet
    within stale_s → latest() returns None (openpilot not running)."""

    def __init__(self, port: int = HUD_PORT, stale_s: float = 0.6) -> None:
        self.sock = _udp(False)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", port))
        self.sock.settimeout(0.5)
        self.stale_s = stale_s
        self._pkt: dict | None = None
        self._t = 0.0
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self) -> None:
        while True:
            try:
                data, _ = self.sock.recvfrom(65536)
                self._pkt, self._t = json.loads(data), time.monotonic()
            except (OSError, ValueError):
                continue

    def latest(self) -> dict | None:
        return self._pkt if self._pkt is not None and time.monotonic() - self._t < self.stale_s else None


class ViewSender:
    """run.py → virtual camera thumbnail (JPEG, < 60 KB per packet)."""

    def __init__(self, port: int = VIEW_PORT) -> None:
        self.sock = _udp(True)
        self.addr = ("127.0.0.1", port)

    def send(self, bgr: np.ndarray) -> None:
        # Frames full of bushes and grass make large JPEGs: keep lowering
        # quality, and if still too big halve the size (UDP packet limit ≈ 64 KB)
        small = cv2.resize(bgr, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)
        for img, q in ((bgr, 70), (bgr, 50), (bgr, 35), (small, 50), (small, 30)):
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
            if ok and len(buf) < 60000:
                try:
                    self.sock.sendto(buf.tobytes(), self.addr)
                except OSError:
                    pass
                return


class ViewReceiver:
    """Receive the latest thumbnail in the background; nothing new within
    stale_s → None (openpilot not running or not using the virtual camera)."""

    def __init__(self, port: int = VIEW_PORT, stale_s: float = 1.0) -> None:
        self.sock = _udp(False)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", port))
        self.sock.settimeout(0.5)
        self.stale_s = stale_s
        self._jpg: bytes | None = None
        self._t = 0.0
        self._img: np.ndarray | None = None
        self._img_of: bytes | None = None
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self) -> None:
        while True:
            try:
                data, _ = self.sock.recvfrom(65536)
                self._jpg, self._t = data, time.monotonic()
            except OSError:
                continue

    def latest(self) -> np.ndarray | None:
        jpg = self._jpg
        if jpg is None or time.monotonic() - self._t > self.stale_s:
            return None
        if jpg is not self._img_of:
            self._img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            self._img_of = jpg
        return self._img


VIEW_CROP_STYLE = {"narrow": ((255, 220, 0), "model: main"), "wide": ((120, 200, 120), "model: wide")}


def view_thumbnail(y: np.ndarray, uv: np.ndarray, crops: dict[str, tuple[slice, slice]], width: int = 640) -> np.ndarray:
    """Virtual camera (NV12 Y plane, interleaved UV plane) → BGR thumbnail,
    with boxes marking the region each of the two openpilot model inputs uses.

    The main view (blue) looks far ahead and decides lanes and lead car; the wide view
    (green) sees the sides and close range. The model sees nothing outside the boxes.
    """
    bgr = cv2.cvtColor(np.vstack([y, uv]), cv2.COLOR_YUV2BGR_NV12)
    h, w = bgr.shape[:2]
    k = width / w
    small = cv2.resize(bgr, (width, int(round(h * k))), interpolation=cv2.INTER_AREA)
    for name, (rows, cols) in crops.items():
        col, label = VIEW_CROP_STYLE.get(name, ((200, 200, 200), name))
        x0, y0 = max(0, int(cols.start * k)), max(0, int(rows.start * k))
        x1, y1 = min(width - 1, int(cols.stop * k)), min(small.shape[0] - 1, int(rows.stop * k))
        cv2.rectangle(small, (x0, y0), (x1, y1), col, 1, cv2.LINE_AA)
        cv2.putText(small, label, (x0 + 3, y0 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1, cv2.LINE_AA)
    return small


def draw_view(img: np.ndarray, view: np.ndarray, frac: float = 0.34, alpha: float = 0.82) -> np.ndarray:
    """Overlay what openpilot sees, semi-transparent, in the bottom right corner."""
    h, w = img.shape[:2]
    s = w / 1280.0
    vw = int(w * frac)
    vh = int(vw * view.shape[0] / view.shape[1])
    m = int(10 * s)
    x0, y0 = w - vw - m, h - vh - m
    if x0 < 0 or y0 < 0:
        return img
    small = cv2.resize(view, (vw, vh), interpolation=cv2.INTER_AREA)
    roi = img[y0:y0 + vh, x0:x0 + vw]
    cv2.addWeighted(small, alpha, roi, 1.0 - alpha, 0, roi)
    cv2.rectangle(img, (x0, y0), (x0 + vw, y0 + vh), (230, 230, 230), 1, cv2.LINE_AA)
    _text(img, "openpilot view (virtual windshield camera)", (x0 + int(6 * s), y0 + int(16 * s)), 0.42 * s, WHITE, 1)
    return img


def project(pts: np.ndarray, pkt: dict, w: int, h: int) -> np.ndarray:
    """Device-frame points (N×3: x forward, y right, z down, origin = virtual
    camera) → chase-camera image coordinates (N×2, pixels; behind the camera → nan)."""
    ch, vc = pkt["chase"], pkt["vcam"]
    p = math.radians(pkt["pitch"])
    f = 0.5 * w / math.tan(math.radians(ch["hfov"]) / 2)
    xc = pts[:, 0] + vc["x"] - ch["x"]
    yc = pts[:, 1]
    dc = (ch["h"] - vc["h"]) + pts[:, 2]
    fwd = xc * math.cos(p) + dc * math.sin(p)
    down = -xc * math.sin(p) + dc * math.cos(p)
    out = np.full((len(pts), 2), np.nan)
    ok = fwd > 0.5
    out[ok, 0] = w / 2 + f * yc[ok] / fwd[ok]
    out[ok, 1] = h / 2 + f * down[ok] / fwd[ok]
    return out


def _poly(img, pts, color, thick, alpha=1.0) -> None:
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < 2:
        return
    if alpha >= 0.99:
        cv2.polylines(img, [pts.astype(np.int32)], False, color, thick, cv2.LINE_AA)
        return
    ov = img.copy()
    cv2.polylines(ov, [pts.astype(np.int32)], False, color, thick, cv2.LINE_AA)
    cv2.addWeighted(ov, alpha, img, 1 - alpha, 0, img)


def _text(img, s, org, scale, color, thick=2) -> None:
    """Text with a black outline. The outline is drawn with the same line width, offset slightly up/down/left/right: OpenCV
    Hershey fonts space characters wider as the line width grows, so drawing the outline with a thicker line shifts it
    further right along a long string (looks like a ghost image)."""
    o = 1 if scale < 0.6 else 2
    for dx, dy in ((-o, 0), (o, 0), (0, -o), (0, o)):
        cv2.putText(img, s, (org[0] + dx, org[1] + dy), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw(img: np.ndarray, pkt: dict, debug: bool = True) -> np.ndarray:
    """Draw openpilot's view and status on the chase-camera picture (any scale). Modifies img in place and returns it.
    debug=False (demo videos): skip YOLO boxes and the bottom row of small calibration text."""
    h, w = img.shape[:2]
    s = w / 1280.0
    engaged = pkt.get("state") == "engaged"
    xmax = 80.0
    # start drawing at our own front bumper (the device-frame origin is the
    # virtual camera on the roof: drawing from 0 would cover our own car)
    xmin = max(0.0, float(pkt.get("r2c", 0.0)))
    # our own car sits in front of the road layer: save the ego box (normalized chase-frame
    # coordinates) first, then paste it back semi-transparent after the path / lane lines / lead car
    car = None
    er = pkt.get("ego_rect")
    if er and len(er) == 4:
        ex0, ey0, ex1, ey1 = (int(round(er[0] * w)), int(round(er[1] * h)), int(round(er[2] * w)), int(round(er[3] * h)))
        if 0 <= ex0 < ex1 <= w and 0 <= ey0 < ey1 <= h:
            car = (ex0, ey0, img[ey0:ey1, ex0:ex1].copy())
    # Driving path (model plan): a car-wide band. modelV2.position is the camera-origin trajectory (z ≈ 0 = camera height);
    # like the openpilot UI, add the camera's height above ground
    # so it lies on the road (_path_offset_z in model_renderer.py)
    path = pkt.get("path")
    if path:
        xs, ys, zs = (np.asarray(a, float) for a in path)
        zs = zs + float(pkt["vcam"]["h"])
        keep = (xs > xmin) & (xs < xmax)
        if keep.sum() >= 2:
            xs, ys, zs = xs[keep], ys[keep], zs[keep]
            left = project(np.c_[xs, ys - 0.9, zs], pkt, w, h)
            right = project(np.c_[xs, ys + 0.9, zs], pkt, w, h)
            poly = np.vstack([left, right[::-1]])
            poly = poly[np.isfinite(poly).all(axis=1)]
            if len(poly) >= 3:
                ov = img.copy()
                cv2.fillPoly(ov, [poly.astype(np.int32)], GREEN if engaged else GRAY)
                cv2.addWeighted(ov, 0.30, img, 0.70, 0, img)
    # lane lines (probability → opacity) and road edges
    for ln, prob in zip(pkt.get("lanes") or [], pkt.get("lane_probs") or []):
        if prob < 0.15:
            continue
        xs, ys, zs = (np.asarray(a, float) for a in ln)
        keep = (xs > xmin) & (xs < xmax)
        _poly(img, project(np.c_[xs[keep], ys[keep], zs[keep]], pkt, w, h), WHITE, max(2, int(4 * s)), min(1.0, 0.3 + prob))
    for ed, std in zip(pkt.get("edges") or [], pkt.get("edge_stds") or []):
        if std > 1.0:
            continue
        xs, ys, zs = (np.asarray(a, float) for a in ed)
        keep = (xs > xmin) & (xs < xmax)
        _poly(img, project(np.c_[xs[keep], ys[keep], zs[keep]], pkt, w, h), RED, max(2, int(3 * s)), 0.8)
    # Lead car (openpilot leadOne: radar frame → device frame needs radar_to_camera; yRel left positive = −device y,
    # same as _map_to_screen(d_rel, -y_rel, ...) in the openpilot UI)
    lead = pkt.get("lead")
    if lead:
        d, y = lead[0], lead[1]
        p = project(np.array([[d + pkt.get("r2c", 1.65), -y, pkt["vcam"]["h"]]]), pkt, w, h)[0]
        if np.isfinite(p).all():
            u, v = int(p[0]), int(p[1])
            sz = int(max(10, 28 * s * min(1.0, 25.0 / max(d, 5.0))))
            col = RED if d < 15 else YELLOW
            cv2.fillPoly(img, [np.array([[u, v], [u - sz, v + sz // 2], [u + sz, v + sz // 2]], np.int32)], col, cv2.LINE_AA)
            _text(img, f"{d:.0f} m", (u + sz + 4, v + sz // 2), 0.6 * s, col, 1)
    # keep only 45% of the overlay inside the box: the path shows faintly through the body, solid ahead of the bumper
    if car is not None:
        ex0, ey0, patch = car
        roi = img[ey0:ey0 + patch.shape[0], ex0:ex0 + patch.shape[1]]
        cv2.addWeighted(roi, 0.45, patch, 0.55, 0, roi)
    # what YOLO sees (except our own car): thin boxes + English labels
    for name, conf, (bx0, by0, bx1, by1) in (pkt.get("dets") or []) if debug else []:
        p0, p1 = (int(bx0 * w), int(by0 * h)), (int(bx1 * w), int(by1 * h))
        cv2.rectangle(img, p0, p1, (200, 200, 200), 1, cv2.LINE_AA)
        _text(img, f"{name} {conf:.2f}", (p0[0], max(12, p0[1] - 4)), 0.38 * s, (220, 220, 220), 1)
    # AEB detection boxes
    aeb = pkt.get("aeb")
    if aeb and aeb.get("box"):
        x0, y0, x1, y1 = aeb["box"]
        col = RED if aeb.get("mode") == "brake" else ORANGE if aeb.get("mode") == "cut" else YELLOW
        cv2.rectangle(img, (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h)), col, max(2, int(3 * s)))
        _text(img, f"{aeb.get('name', '')} {aeb.get('gap', 0):.1f} m", (int(x0 * w), max(20, int(y0 * h) - 8)), 0.6 * s, col, 1)
    # status bar (top centre: GTA's health bar is top left, PS5 notifications top right, the minimap bottom left)
    st = pkt.get("state", "not_ready")
    # comma's terms: openpilot ENGAGED/DISENGAGED (green/grey border in the car); after
    # the double Create press and before openpilot actually engages it is ENGAGING
    chip, ccol = {"engaged": ("openpilot ENGAGED", GREEN), "ready": ("openpilot READY", WHITE)}.get(
        st, ("openpilot NOT READY", GRAY))
    if pkt.get("assist") == "off":
        chip, ccol = "openpilot DISENGAGED", GRAY
    elif pkt.get("assist") == "on" and st != "engaged":
        chip, ccol = "openpilot ENGAGING", YELLOW
    if pkt.get("rec"):
        ph = {"rear_wait": "obstacle behind, waiting", "rear_stop": "obstacle behind, stopping"}.get(pkt["rec"], pkt["rec"])
        chip, ccol = f"RECOVERY: {ph}", ORANGE
    elif aeb and aeb.get("mode") == "brake":
        chip, ccol = "AEB BRAKE", RED
    line2 = f"{pkt.get('v_kph', 0):.0f} km/h   set {pkt.get('set_kph', 0):.0f}"
    if lead:
        line2 += f"   lead {lead[0]:.0f} m"
    keep = pkt.get("keep")
    if keep and keep.get("phase"):
        line2 += f"   |   keep {str(keep.get('side', '')).upper()}" + (" (changing lane)" if keep["phase"] in ("signal", "changing") else "")
    nav = pkt.get("nav")
    if nav:
        d = nav.get("dist")
        ph = nav.get("phase")
        if ph == "exit":
            line2 += "   |   FOLLOWING GPS ROUTE (no lane yet)"
        else:
            label = {"turn": "TURN", "manual": "DRIVER TURN"}.get(ph, "turn")
            line2 += f"   |   {label} {str(nav.get('side', '')).upper()}" + (f" {d:.0f} m" if d is not None else "")
    reason = pkt.get("alert") or pkt.get("guard") or pkt.get("hold") or ""
    if aeb and aeb.get("mode"):
        reason = reason or f"AEB {aeb['mode']}: {aeb.get('name', '')} {aeb.get('gap', 0):.1f} m"
    foot = (f"cam pitch {pkt.get('pitch', 0):.1f} deg  |  ego mask {pkt.get('ego', '-')}  |  "
            f"speed scale {pkt.get('spd_scale', 1.0):.2f}")
    # one item per row, no overlap: status → speed → reason (if any) → small text
    rows = [(chip, 0.8, ccol, 2, 30), (line2, 0.65, WHITE, 1, 28)]
    if reason:
        rows.append((reason[:46], 0.55, ORANGE, 1, 26))
    if pkt.get("notice"):  # settings file hot reload (opbridge/settings.py): shown for a few seconds
        rows.append((pkt["notice"][:60], 0.5, (255, 210, 120), 1, 24))
    if debug:
        rows.append((foot, 0.42, GRAY, 1, 20))
    pw = int(500 * s)
    ph = int((sum(r[4] for r in rows) + 12) * s)
    x0, y0 = (w - pw) // 2, int(8 * s)
    ov = img.copy()
    cv2.rectangle(ov, (x0, y0), (x0 + pw, y0 + ph), (0, 0, 0), -1)
    cv2.addWeighted(ov, 0.45, img, 0.55, 0, img)
    y = y0
    for txt, sc, col, th, dy in rows:
        y += int(dy * s)
        _text(img, txt, (x0 + int(12 * s), y), sc * s, col, th)
    return img


def draw_advice(img: np.ndarray, adv: dict, age_s: float) -> np.ndarray:
    """Latest advice from the external advisor: a banner across the
    top of the screen (English). Old advice (> 30 s) is not drawn."""
    if age_s > 30.0:
        return img
    h, w = img.shape[:2]
    s = w / 1280.0
    text = str(adv.get("cot") or "").replace("<NOMINAL>", "normal driving, nothing to note")
    head = f"Advisor ({age_s:.0f} s ago, nav: {adv.get('nav', '')}): "
    y0, hh = int(8 * s), int(34 * s)
    overlay = img.copy()
    cv2.rectangle(overlay, (int(8 * s), y0), (w - int(8 * s), y0 + hh), (40, 20, 0), -1)
    a = 0.7 if age_s < 10 else 0.4
    cv2.addWeighted(overlay, a, img, 1 - a, 0, img)
    msg = (head + text)[:150]
    cv2.putText(img, msg, (int(16 * s), y0 + int(23 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * s, (120, 255, 120), max(1, int(s)),
                cv2.LINE_AA)
    return img
