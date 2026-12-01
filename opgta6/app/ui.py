"""Display: comma-style HUD overlay, plus an MJPEG web page (in camera mode, view on a phone or another computer)."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import functools

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..control.state import State
from .controlloop import ControlStatus, fmt_kmh

STATE_COLORS = {  # BGR
    State.DISABLED: (90, 90, 90),
    State.ENABLED: (60, 200, 60),
    State.OVERRIDING: (40, 170, 230),
    State.SOFT_DISABLING: (40, 60, 230),
}
STATE_TEXT = {
    State.DISABLED: "DISABLED",
    State.ENABLED: "ENGAGED",
    State.OVERRIDING: "OVERRIDE",
    State.SOFT_DISABLING: "TAKE CONTROL",
}


_FONT_PATHS = (
    "/System/Library/Fonts/STHeiti Medium.ttc",  # Heiti TC
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
)


@functools.lru_cache(maxsize=16)
def _font(px: int):
    for p in _FONT_PATHS:
        try:
            return ImageFont.truetype(p, px)
        except OSError:
            continue
    return None


def _text(img, s, org, scale=0.6, color=(255, 255, 255), thick=1):
    """Draw text: ASCII with OpenCV, Chinese with Pillow (OpenCV's Hershey fonts have no Chinese). org is the bottom-left baseline."""
    if s.isascii():
        cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
        cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)
        return
    px = max(10, int(32 * scale))
    font = _font(px)
    if font is None:
        _text(img, s.encode("ascii", "replace").decode(), org, scale, color, thick)
        return
    x, y = org
    _, _, r, b = font.getbbox(s)
    x0, y0 = max(0, int(x)), max(0, int(y) - px)
    x1, y1 = min(img.shape[1], x0 + r + 6), min(img.shape[0], y0 + b + 8)
    if x1 <= x0 or y1 <= y0:
        return
    roi = np.ascontiguousarray(img[y0:y1, x0:x1, ::-1])
    pil = Image.fromarray(roi)
    ImageDraw.Draw(pil).text((2, 2), s, font=font, fill=tuple(int(c) for c in color[::-1]),
                             stroke_width=2, stroke_fill=(0, 0, 0))
    img[y0:y1, x0:x1] = np.asarray(pil)[:, :, ::-1]


def _bar(img, x, y, w, h, value, color, centered=False):
    cv2.rectangle(img, (x, y), (x + w, y + h), (40, 40, 40), -1)
    if centered:
        mid = x + w // 2
        end = int(mid + value * w / 2)
        cv2.rectangle(img, (min(mid, end), y), (max(mid, end), y + h), color, -1)
        cv2.line(img, (mid, y - 2), (mid, y + h + 2), (200, 200, 200), 1)
    else:
        cv2.rectangle(img, (x, y), (x + int(value * w), y + h), color, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), (200, 200, 200), 1)


def draw_hud(img: np.ndarray, st: ControlStatus, fps: float, extra: list[str] | None = None) -> None:
    """Draw the status border, speed, actuator values and warnings on img (BGR, modified in place)."""
    h, w = img.shape[:2]
    color = STATE_COLORS.get(st.state, (90, 90, 90))
    t = max(4, w // 160)
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), color, t)  # comma-style status border
    s = w / 1280.0
    # Top left: state and speed
    _text(img, STATE_TEXT.get(st.state, "?"), (int(20 * s), int(45 * s)), 1.1 * s, color, 2)
    _text(img, f"{fmt_kmh(st.v_est)} km/h", (int(20 * s), int(85 * s)), 0.9 * s)
    _text(img, f"target {fmt_kmh(st.v_target)} ({st.limiter})", (int(20 * s), int(112 * s)), 0.55 * s)
    # Top right: actuator values
    x0, y0, bw, bh = int(w - 300 * s), int(25 * s), int(260 * s), int(14 * s)
    _text(img, "steer", (x0 - int(60 * s), y0 + bh), 0.5 * s)
    _bar(img, x0, y0, bw, bh, st.steer, (255, 200, 60), centered=True)
    _text(img, "R2", (x0 - int(60 * s), y0 + int(30 * s) + bh), 0.5 * s)
    _bar(img, x0, y0 + int(30 * s), bw, bh, st.throttle, (60, 200, 60))
    _text(img, "L2", (x0 - int(60 * s), y0 + int(60 * s) + bh), 0.5 * s)
    _bar(img, x0, y0 + int(60 * s), bw, bh, st.brake, (60, 60, 230))
    lines = [
        f"lat {st.lat_mode}  k={st.k_cmd * 1000:+.1f}e-3",
        f"frame {st.frame_age_ms:.0f} ms  bridge {'ok' if st.bridge_session else 'DOWN'}  {fps:.1f} fps",
        f"lon {st.lon_state}",
    ]
    for i, ln in enumerate(lines + (extra or [])):
        _text(img, ln, (x0 - int(60 * s), y0 + int((100 + 24 * i) * s)), 0.5 * s, (220, 220, 220))
    # Bottom: warnings
    for i, a in enumerate(st.alerts[:3]):
        _text(img, a, (int(w / 2 - 250 * s), int(h - (30 + 34 * i) * s)), 0.75 * s, (60, 220, 255), 2)


class MjpegServer:
    """http://<mac>:<port>/ shows the live view; /status returns JSON status."""

    def __init__(self, port: int, fps: float = 12.0) -> None:
        self.port = port
        self.period = 1.0 / max(fps, 1.0)
        self._jpg: bytes | None = None
        self._status: dict = {}
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._last_encode = 0.0
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):  # quiet
                pass

            def do_GET(self):
                try:
                    self._get()
                except (BrokenPipeError, ConnectionResetError):
                    return  # client disconnected first (monitor tool, browser tab closed): normal, don't print a traceback

            def _get(self):
                if self.path.startswith("/stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    try:
                        while True:
                            with server._cond:
                                server._cond.wait(timeout=1.0)
                                jpg = server._jpg
                            if jpg is None:
                                continue
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                            self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode())
                            self.wfile.write(jpg + b"\r\n")
                    except (BrokenPipeError, ConnectionResetError):
                        return
                elif self.path.startswith("/status"):
                    with server._lock:
                        body = json.dumps(server._status, ensure_ascii=False, default=str).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    body = (
                        "<!doctype html><meta name=viewport content='width=device-width'>"
                        "<title>openpilot-gta6</title><body style='margin:0;background:#000'>"
                        "<img src='/stream' style='width:100%;height:auto'></body>"
                    ).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(body)

        self.httpd = ThreadingHTTPServer(("0.0.0.0", port), Handler)
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, name="mjpeg", daemon=True)

    def start(self) -> "MjpegServer":
        self.thread.start()
        return self

    def publish(self, img: np.ndarray, status: dict | None = None) -> None:
        now = time.monotonic()
        if now - self._last_encode < self.period:
            return
        self._last_encode = now
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if not ok:
            return
        with self._cond:
            self._jpg = buf.tobytes()
            if status is not None:
                self._status = status
            self._cond.notify_all()

    def stop(self) -> None:
        self.httpd.shutdown()
