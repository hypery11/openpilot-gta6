"""Ground-truth reference driver (cheating): read the simulator's UDP ground truth -> pure pursuit + speed control -> send commands with CommandSender.

Purpose: verify the simulator's closed loop (latency, arbitration, protocol) without perception, and serve as a baseline for the control layer.
--gt-delay-ms artificially delays the ground truth to simulate perception latency.

    uv run python -m opgta6.sim &                     # in another terminal
    uv run python -m opgta6.sim.gt_driver --duration 120
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import socket
import threading
import time

from .. import protocol as P
from ..ipc.udp import CommandSender
from .config import GT_PORT
from .course import Course
from .vehicle import VehicleParams, speed_reduction


class GtReceiver:
    """Background thread receiving ground-truth JSON, keeping the last few seconds (queried by t_ns)."""

    def __init__(self, host: str = P.DEFAULT_HOST, port: int = GT_PORT, keep_s: float = 3.0) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((host, port))
        self.sock.settimeout(0.2)
        self.keep_ns = int(keep_s * 1e9)
        self._t: list[int] = []
        self._g: list[dict] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.count = 0
        self._th = threading.Thread(target=self._run, name="gt-rx", daemon=True)

    def start(self) -> "GtReceiver":
        self._th.start()
        return self

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                data, _ = self.sock.recvfrom(65536)
            except (socket.timeout, OSError):
                continue
            try:
                g = json.loads(data)
            except ValueError:
                continue
            t = g.get("t_ns") or time.monotonic_ns()
            with self._lock:
                self._t.append(t)
                self._g.append(g)
                self.count += 1
                if len(self._t) > 64 and t - self._t[0] > self.keep_ns:
                    cut = bisect.bisect_left(self._t, t - self.keep_ns)
                    del self._t[:cut]
                    del self._g[:cut]

    def latest(self, before_ns: int | None = None) -> dict | None:
        with self._lock:
            if not self._g:
                return None
            if before_ns is None:
                return self._g[-1]
            i = bisect.bisect_right(self._t, before_ns) - 1
            return self._g[i] if i >= 0 else None

    def history(self) -> list[dict]:
        with self._lock:
            return list(self._g)

    def stop(self) -> None:
        self._stop.set()
        self._th.join(timeout=1.0)
        self.sock.close()


class GtDriver:
    """Pure pursuit (tracking the right lane center) + curvature feedforward converted to stick + speed P control (R2/L2 mutually exclusive)."""

    def __init__(
        self,
        course: Course | None = None,
        vp: VehicleParams | None = None,
        target_speed: float = 18.0,
        lookahead_s: float = 1.3,
        a_lat_max: float = 2.5,
        lane: int = 0,
    ) -> None:
        self.course = course or Course.default()
        self.vp = vp or VehicleParams()
        self.target_speed = target_speed
        self.lookahead_s = lookahead_s
        self.a_lat_max = a_lat_max
        self.d_lane = self.course.layout.lane_center(lane, 1)

    def curve_speed(self, s: float, v: float) -> float:
        horizon = max(40.0, 5.0 * v)
        kmax = max(abs(self.course.curvature(s + ds)) for ds in range(0, int(horizon), 5))
        return math.sqrt(self.a_lat_max / kmax) if kmax > 1e-6 else 99.0

    def compute(self, g: dict) -> P.Pad:
        v = max(0.0, g["v"])
        s = g["s_m"]
        x, y, yaw = g["x"], g["y"], g["yaw"]
        ld = max(10.0, v * self.lookahead_s)
        tx, ty, _ = self.course.pose(s + ld, self.d_lane)
        dx, dy = tx - x, ty - y
        alpha = math.atan2(dy, dx) - yaw
        alpha = (alpha + math.pi) % (2 * math.pi) - math.pi
        dist = math.hypot(dx, dy)
        kappa = 2.0 * math.sin(alpha) / max(dist, 1.0)
        gain = speed_reduction(v, self.vp) * math.radians(self.vp.max_steer_deg) / self.vp.wheelbase
        stick = max(-1.0, min(1.0, -kappa / gain))
        v_t = min(self.target_speed, self.curve_speed(s, v))
        a_cmd = 0.8 * (v_t - v)
        r2 = l2 = 0.0
        if a_cmd > 0.05:
            r2 = min(1.0, a_cmd / 3.0 + (0.1 if v > 10 else 0.0))
            if v < 2.0:
                r2 = min(r2, 0.5)  # no full throttle when starting off
        elif a_cmd < -0.4:
            l2 = min(1.0, -a_cmd / 8.0) if v > 0.6 else 0.0  # release L2 when nearly stopped, to avoid reversing
        return P.Pad(lx=P.stick_from_float(stick), r2=P.trigger_from_float(r2), l2=P.trigger_from_float(l2))


def drive(cmd_port: int, gt_port: int, duration: float, rate_hz: float = 60.0, gt_delay_ms: float = 0.0,
          target_speed: float = 18.0, host: str = P.DEFAULT_HOST, stop: threading.Event | None = None) -> dict:
    rx = GtReceiver(host, gt_port).start()
    tx = CommandSender(host, cmd_port)
    drv = GtDriver(target_speed=target_speed)
    period = 1.0 / rate_hz
    t_end = time.monotonic() + duration
    sent = 0
    try:
        nxt = time.monotonic()
        while time.monotonic() < t_end and not (stop and stop.is_set()):
            before = time.monotonic_ns() - int(gt_delay_ms * 1e6) if gt_delay_ms > 0 else None
            g = rx.latest(before)
            if g is not None:
                tx.send(drv.compute(g), P.CMD_AUTOPILOT)
                sent += 1
            nxt += period
            time.sleep(max(0.0, nxt - time.monotonic()))
    finally:
        hist = rx.history()
        rx.stop()
        tx.close()
    return {"sent": sent, "gt_received": rx.count, "last_gt": hist[-1] if hist else None}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m opgta6.sim.gt_driver", description="Drive using simulator ground truth (reference controller)")
    ap.add_argument("--host", default=P.DEFAULT_HOST)
    ap.add_argument("--cmd-port", type=int, default=P.CMD_PORT)
    ap.add_argument("--gt-port", type=int, default=GT_PORT)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--rate", type=float, default=60.0)
    ap.add_argument("--speed", type=float, default=18.0, help="target speed m/s")
    ap.add_argument("--gt-delay-ms", type=float, default=0.0, help="artificially delay ground truth (simulates perception latency)")
    a = ap.parse_args(argv)
    r = drive(a.cmd_port, a.gt_port, a.duration, a.rate, a.gt_delay_ms, a.speed, a.host)
    g = r["last_gt"] or {}
    print(f"sent {r['sent']} commands, received {r['gt_received']} ground-truth packets; last v={g.get('v')} m/s s={g.get('s_m')} m e_lat={g.get('lat_offset_m')} m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
