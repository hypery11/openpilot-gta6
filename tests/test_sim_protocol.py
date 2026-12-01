"""Simulator protocol round trip: shared memory "opgta6_sim_test", commands 47201, telemetry 47202, ground truth 47203 (not the defaults, so others are not disturbed).

Runs the real-time simulator on a thread in the same process and talks to it only through the protocol (FrameRingReader, CommandSender,
TelemetryReceiver, UDP ground truth); the human gamepad is injected with ScriptedHuman.
"""

import json
import socket
import threading
import time

import numpy as np
import pytest

from opgta6 import protocol as P
from opgta6.ipc.shm import FrameRingReader
from opgta6.ipc.udp import CommandSender, TelemetryReceiver
from opgta6.protocol import SHM_HEADER_SIZE, SHM_SLOT
from opgta6.sim.config import SimConfig
from opgta6.sim.human import ScriptedHuman
from opgta6.sim.minimap import minimap_geometry
from opgta6.sim.runner import RealtimeSim
from opgta6.sim.testing import exclusive_resource

# measures frame rate, latency and telemetry rate on the real-time simulator: needs a real Mac (skipped on shared CI VMs, see tests/conftest.py)
pytestmark = pytest.mark.realtime

SHM = "opgta6_sim_test"
CMD_PORT, TEL_PORT, GT_PORT = 47201, 47202, 47203


class GtSink:
    def __init__(self, port: int) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", port))
        self.sock.settimeout(0.1)
        self.msgs: list[dict] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                data, _ = self.sock.recvfrom(65536)
            except (socket.timeout, OSError):
                continue
            assert data.endswith(b"\n")  # JSON lines
            with self._lock:
                self.msgs.append(json.loads(data))

    def latest(self) -> dict | None:
        with self._lock:
            return self.msgs[-1] if self.msgs else None

    def since(self, t_ns: int) -> list[dict]:
        with self._lock:
            return [m for m in self.msgs if m["t_ns"] >= t_ns]

    def close(self) -> None:
        self._stop.set()
        self._th.join(1.0)
        self.sock.close()


@pytest.fixture(scope="module")
def env():
    # someone else may be running the full suite on the same machine: queue on a file lock (opgta6_sim_test and 47201-47203 are shared)
    with exclusive_resource("opgta6_sim_test"):
        yield from _env()


def _env():
    human = ScriptedHuman()
    cfg = SimConfig(shm=SHM, cmd_port=CMD_PORT, telem_port=TEL_PORT, gt_port=GT_PORT, npc=0, quiet=True)
    gt = GtSink(GT_PORT)
    tel = TelemetryReceiver(port=TEL_PORT).start()
    sim = RealtimeSim(cfg, human=human)
    th = threading.Thread(target=sim.run, name="sim", daemon=True)
    th.start()
    # wait for telemetry first (shared memory is created and its header written before the bridge thread starts), then open the reader:
    # FrameRingReader.open() only retries on FileNotFoundError; opening right between the writer's shm_open and ftruncate
    # gives OSError(EINVAL) (size 0 cannot be mmapped), so retry here.
    deadline = time.monotonic() + 15
    while (tel.latest()[0] is None or gt.latest() is None) and time.monotonic() < deadline:
        time.sleep(0.05)
    reader = FrameRingReader(SHM)
    while True:
        try:
            if reader.open(wait_s=1.0):
                break
        except (OSError, RuntimeError):
            pass
        assert time.monotonic() < deadline, "simulator did not create shared memory"
        time.sleep(0.05)
    tx = CommandSender(port=CMD_PORT)
    yield sim, human, reader, tx, tel, gt
    sim.stop()
    th.join(10.0)
    reader.close()
    tx.close()
    tel.stop()
    gt.close()
    assert not th.is_alive()
    assert sim.summary is not None and sim.summary["frames_published"] > 0


def _send_for(tx: CommandSender, seconds: float, pad: P.Pad, flags: int = P.CMD_AUTOPILOT, rate: float = 50.0) -> int:
    t_end = time.monotonic() + seconds
    t_first = None
    while time.monotonic() < t_end:
        tx.send(pad, flags)
        if t_first is None:
            t_first = time.monotonic_ns()
        time.sleep(1.0 / rate)
    return t_first


def test_frames_on_shm(env):
    sim, human, reader, tx, tel, gt = env
    assert reader.source == "sim"
    frames, lat, src = [], [], []
    t_end = time.monotonic() + 1.5
    while time.monotonic() < t_end:
        f = reader.wait(0.1, poll_s=0.0005)
        if f is None:
            continue
        now = time.monotonic_ns()
        off = SHM_HEADER_SIZE + (f.seq % reader.slot_count) * reader.slot_stride
        hdr = SHM_SLOT.unpack_from(reader.mm, off)
        if hdr[0] == f.seq:
            src.append((f.t_capture_ns, hdr[2]))  # (t_capture, t_source)
        frames.append(f)
        lat.append((now - f.t_capture_ns) / 1e6)
    fps = len(frames) / 1.5
    print(f"published {fps:.1f} fps, median read latency {np.median(lat):.2f} ms")
    assert 50 <= fps <= 66
    f = frames[-1]
    assert (f.width, f.height, f.fmt) == (1280, 720, P.FMT_NV12)
    assert f.data.shape == (1080, 1280)
    assert np.median(lat) < 10.0  # t_capture_ns = publish time
    # 30 fps game -> 60 Hz stream: each game frame is published about twice; t_capture - t_source ≈ 60 ms pipeline latency (+ 0..16.7)
    uniq = {s for _, s in src}
    print(f"{len(uniq)} distinct game frames / {len(src)} publishes")
    assert 1.6 <= len(src) / max(1, len(uniq)) <= 2.4
    pipe = [(c - s) / 1e6 for c, s in src]
    print(f"t_capture - t_source: median {np.median(pipe):.1f} ms, range {min(pipe):.1f}-{max(pipe):.1f} ms")
    assert 58.0 <= np.median(pipe) <= 85.0
    assert min(pipe) >= 59.0
    # the pink minimap route is still recognizable after the NV12 round trip
    g = minimap_geometry(1280, 720)
    roi = f.bgr()[g.y0 : g.y1, g.x0 : g.x1].astype(int)
    pink = (abs(roi[..., 2] - 255) < 40) & (abs(roi[..., 1] - 64) < 40) & (abs(roi[..., 0] - 200) < 40)
    assert pink.sum() > 300


def test_telemetry_idle(env):
    sim, human, reader, tx, tel, gt = env
    c0 = tel.count
    time.sleep(1.0)
    rate = tel.count - c0
    t, _ = tel.latest()
    print(f"telemetry {rate} Hz; flags={t.flags:#x}")
    assert 80 <= rate <= 115
    assert t.session and t.gamepad  # ScriptedHuman = gamepad present
    assert t.flags & P.TEL_WATCHDOG and not t.ap_output and not t.override
    assert t.output == P.Pad() and t.last_cmd_age_us == 0xFFFFFFFF
    assert (t.video_width, t.video_height) == (1280, 720)
    assert t.frames_decoded > 0 and 55.0 <= t.decode_fps <= 65.0
    assert abs(time.monotonic_ns() - t.last_frame_t_ns) < 100_000_000
    g = gt.latest()
    for k in ("t_ns", "v", "s_m", "lat_offset_m", "heading_err_rad", "offroad", "collision", "events", "lead", "pad"):
        assert k in g
    assert g["lane"] == 0 and abs(g["lat_offset_m"]) < 0.01 and g["v"] == 0.0


def test_commands_move_car_then_watchdog_neutralizes(env):
    sim, human, reader, tx, tel, gt = env
    v0 = gt.latest()["v"]
    t_send = _send_for(tx, 2.5, P.Pad(r2=200))
    t, _ = tel.latest()
    assert t.ap_output and not t.flags & P.TEL_WATCHDOG and t.output.r2 == 200
    assert t.last_cmd_seq == tx.seq or t.last_cmd_seq == tx.seq - 1
    assert t.last_cmd_age_us < 60_000
    # input latency: time the game actually receives r2 - time the first command was sent ≈ 100 ms
    first = next(m for m in gt.since(t_send - 50_000_000) if m["pad"]["r2"] > 0)
    delay_ms = (first["t_ns"] - t_send) / 1e6
    print(f"command -> game received: {delay_ms:.1f} ms")
    assert 98.0 <= delay_ms <= 130.0  # 100 ms + physics tick quantization (<= 8.3 ms) + scheduling jitter
    g = gt.latest()
    assert g["v"] > v0 + 4.0, g["v"]
    # push the stick right -> turn right (negative yaw rate)
    _send_for(tx, 1.2, P.Pad(lx=9000, r2=120))
    t, _ = tel.latest()
    assert t.output.lx == 9000 and t.ap_output
    g = gt.latest()
    assert g["yaw_rate"] < -0.02, g["yaw_rate"]
    # the picture is moving
    a = reader.wait(0.5)
    time.sleep(0.3)
    b = reader.wait(0.5)
    assert a is not None and b is not None and np.abs(a.gray().astype(int) - b.gray().astype(int)).mean() > 2.0
    # stop sending commands -> watchdog neutralizes after 100 ms
    t_stop = time.monotonic_ns()
    time.sleep(0.25)
    t, _ = tel.latest()
    assert t.flags & P.TEL_WATCHDOG and not t.ap_output
    assert t.output == P.Pad()
    assert t.last_cmd_age_us > 100_000
    time.sleep(0.3)
    later = gt.since(t_stop + 300_000_000)
    assert later and all(m["pad"]["r2"] == 0 and m["pad"]["lx"] == 0 for m in later)
    assert later[-1]["a_long"] < 0.0  # throttle released -> coasting deceleration
    assert later[-1]["bridge"]["watchdog"] and not later[-1]["bridge"]["ap"]


def test_estop_and_button_whitelist(env):
    sim, human, reader, tx, tel, gt = env
    _send_for(tx, 0.3, P.Pad(r2=255), P.CMD_AUTOPILOT | P.CMD_ESTOP)
    t, _ = tel.latest()
    assert t.flags & P.TEL_ESTOP and not t.ap_output and t.output == P.Pad()
    _send_for(tx, 0.3, P.Pad(buttons=P.BTN_CROSS | P.BTN_OPTIONS, lx=1000))
    t, _ = tel.latest()
    assert t.ap_output and not t.flags & P.TEL_ESTOP
    assert t.output.buttons == 0 and t.output.lx == 1000


def test_human_override_with_hold(env):
    sim, human, reader, tx, tel, gt = env
    stop = threading.Event()

    def ap_stream():
        while not stop.is_set():
            tx.send(P.Pad(lx=-5000, r2=60), P.CMD_AUTOPILOT)
            time.sleep(0.02)

    th = threading.Thread(target=ap_stream, daemon=True)
    th.start()
    try:
        time.sleep(0.3)
        t, _ = tel.latest()
        assert t.ap_output and t.output.lx == -5000
        human.set(P.Pad(lx=20000))  # human pushes the stick > 8192
        time.sleep(0.1)
        t, _ = tel.latest()
        assert t.override and not t.ap_output
        assert t.human.lx == 20000 and t.output.lx == 20000
        human.set(P.Pad())  # release
        t_release = time.monotonic()
        time.sleep(0.3)
        t, _ = tel.latest()
        assert t.override and not t.ap_output and t.output == P.Pad()  # within the 500 ms hold
        while time.monotonic() - t_release < 0.65:
            time.sleep(0.01)
        t, _ = tel.latest()
        assert not t.override and t.ap_output and t.output.lx == -5000
    finally:
        stop.set()
        th.join(1.0)
