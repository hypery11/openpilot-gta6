"""Fake bridge: arbitration rules (same as rpbridge), input delay line, frame release queue, bridge thread.

Arbitration rules copied from rpbridge's include/rpb_protocol.h (every output tick):
    human_active = controller present && (|lx|>8192 || |ly|>16384 || |rx|>8192 || |ry|>8192 || l2>30 || r2>30 || buttons!=0),
                   held for 500 ms after the last activity
    ap_fresh = last command's AUTOPILOT flag is 1 && command age <= 100 ms
    if (ESTOP)                          -> output human (neutral if no controller)
    else if (ap_fresh && !human_active) -> output command (buttons &= whitelist; default whitelist = 0)
    else                                -> output human (neutral if no controller)
"""

from __future__ import annotations

import bisect
import select
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .. import protocol as P
from ..ipc.shm import FrameRingWriter
from ..ipc.udp import CommandReceiver, TelemetrySender
from ..protocol import Command, Pad, Telemetry

NEUTRAL = Pad()


def copy_pad(p: Pad) -> Pad:
    return Pad(p.buttons, p.lx, p.ly, p.rx, p.ry, p.l2, p.r2)


@dataclass
class ArbiterState:
    output: Pad = field(default_factory=Pad)
    flags: int = P.TEL_SESSION
    ap_output: bool = False
    human_active: bool = False
    watchdog: bool = True
    estop: bool = False
    cmd_age_ns: int | None = None


class Arbiter:
    """rpbridge's arbitration state machine (pure logic; the caller supplies time, convenient for unit tests).

    Definition of TEL_WATCHDOG (not fixed by the header; chosen here): no command ever received, or the last command is older than 100 ms.
    ESTOP follows the flag of the "last command" (regardless of age); the next command without ESTOP clears it.
    """

    def __init__(self, button_whitelist: int = 0, watchdog_ms: int = P.WATCHDOG_MS, hold_ms: int = P.OVERRIDE_HOLD_MS) -> None:
        self.whitelist = button_whitelist
        self.watchdog_ns = watchdog_ms * 1_000_000
        self.hold_ns = hold_ms * 1_000_000
        self.last_human_ns: int | None = None
        self.state = ArbiterState()
        # Statistics
        self.override_events = 0
        self.watchdog_trips = 0
        self.estop_events = 0
        self._prev = ArbiterState()

    def update(self, now_ns: int, cmd: Command | None, t_recv_ns: int, human_present: bool, human: Pad) -> ArbiterState:
        if human_present and human.human_active():
            self.last_human_ns = now_ns
        human_active = human_present and self.last_human_ns is not None and now_ns - self.last_human_ns <= self.hold_ns
        age = None if cmd is None else now_ns - t_recv_ns
        stale = age is None or age > self.watchdog_ns
        ap_fresh = cmd is not None and bool(cmd.flags & P.CMD_AUTOPILOT) and not stale
        estop = cmd is not None and bool(cmd.flags & P.CMD_ESTOP)
        human_out = copy_pad(human) if human_present else Pad()
        if estop:
            out, ap = human_out, False
        elif ap_fresh and not human_active:
            out = copy_pad(cmd.pad)
            out.buttons &= self.whitelist
            ap = True
        else:
            out, ap = human_out, False
        flags = P.TEL_SESSION
        if human_present:
            flags |= P.TEL_GAMEPAD
        if human_active:
            flags |= P.TEL_OVERRIDE
        if stale:
            flags |= P.TEL_WATCHDOG
        if ap:
            flags |= P.TEL_AP_OUTPUT
        if estop:
            flags |= P.TEL_ESTOP
        st = ArbiterState(out, flags, ap, human_active, stale, estop, age)
        prev = self.state
        if human_active and not prev.human_active:
            self.override_events += 1
        if stale and not prev.watchdog and cmd is not None and cmd.flags & P.CMD_AUTOPILOT:
            self.watchdog_trips += 1
        if estop and not prev.estop:
            self.estop_events += 1
        self.state = st
        return st


class DelayLine:
    """bridge output -> controller state the game actually receives (timestamped history, query the value at t - delay)."""

    def __init__(self, keep_s: float = 5.0) -> None:
        self._t: list[int] = []
        self._p: list[Pad] = []
        self._lock = threading.Lock()
        self.keep_ns = int(keep_s * 1e9)

    def push(self, t_ns: int, pad: Pad) -> None:
        with self._lock:
            if self._p and self._p[-1] == pad:
                return
            self._t.append(t_ns)
            self._p.append(copy_pad(pad))
            if len(self._t) > 512 and t_ns - self._t[0] > 2 * self.keep_ns:
                cut = bisect.bisect_left(self._t, t_ns - self.keep_ns) - 1
                if cut > 0:
                    del self._t[:cut]
                    del self._p[:cut]

    def at(self, t_ns: int) -> Pad:
        with self._lock:
            i = bisect.bisect_right(self._t, t_ns) - 1
            return self._p[i] if i >= 0 else NEUTRAL


@dataclass
class QueuedFrame:
    release_ns: int  # when it may be published (game render time + pipeline delay)
    t_source_ns: int  # state time when the game rendered this frame
    game_frame: int
    nv12: np.ndarray
    bgr: np.ndarray | None = None  # for preview (--show)


class FrameQueue:
    """Main thread (game) -> bridge thread (streaming)."""

    def __init__(self) -> None:
        self._q: deque[QueuedFrame] = deque()
        self._lock = threading.Lock()

    def put(self, f: QueuedFrame) -> None:
        with self._lock:
            self._q.append(f)
            while len(self._q) > 16:
                self._q.popleft()

    def take_released(self, now_ns: int) -> QueuedFrame | None:
        """Take all frames whose release time has passed and return the newest (older ones are dropped)."""
        latest = None
        with self._lock:
            while self._q and self._q[0].release_ns <= now_ns:
                latest = self._q.popleft()
        return latest


@dataclass
class BridgeConfig:
    width: int
    height: int
    publish_fps: float = 60.0
    telem_hz: float = 100.0
    button_whitelist: int = 0


class FakeBridge:
    """Bridge thread: receive commands -> arbitrate -> output to the delay line; publish frames at 60 Hz (repeated); telemetry at 100 Hz."""

    def __init__(
        self,
        cfg: BridgeConfig,
        writer: FrameRingWriter,
        cmd_rx: CommandReceiver,
        telem_tx: TelemetrySender,
        human,
        delay: DelayLine,
        frames: FrameQueue,
    ) -> None:
        self.cfg = cfg
        self.writer = writer
        self.cmd_rx = cmd_rx
        self.telem_tx = telem_tx
        self.human = human
        self.delay = delay
        self.frames = frames
        self.arbiter = Arbiter(cfg.button_whitelist)
        self.last_cmd: Command | None = None
        self.last_cmd_recv_ns = 0
        self.cmd_count = 0
        self.current: QueuedFrame | None = None
        self.last_published: QueuedFrame | None = None
        self.frames_published = 0
        self.unique_published = 0
        self.last_frame_t_ns = 0
        self.telem_seq = 0
        self.ap_time_ns = 0
        self.run_time_ns = 0
        self._pub_times: deque[int] = deque()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="opgta6-sim-bridge", daemon=True)
        self.error: BaseException | None = None

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    @property
    def state(self) -> ArbiterState:
        return self.arbiter.state

    def _run(self) -> None:
        try:
            self._loop()
        except BaseException as e:  # let the main thread know the bridge died
            self.error = e
            raise

    def _loop(self) -> None:
        pub_period = 1e9 / self.cfg.publish_fps
        tel_period = 1e9 / self.cfg.telem_hz
        t0 = time.monotonic_ns()
        k_pub = 1
        k_tel = 0
        last_hb = t0
        prev_now = t0
        sock = self.cmd_rx.sock
        while not self._stop.is_set():
            now = time.monotonic_ns()
            cmd, t_recv = self.cmd_rx.poll()
            if cmd is not None:
                self.last_cmd, self.last_cmd_recv_ns = cmd, t_recv
                self.cmd_count += 1
            st = self.arbiter.update(now, self.last_cmd, self.last_cmd_recv_ns, self.human.present, self.human.pad())
            self.delay.push(now, st.output)
            if st.ap_output:
                self.ap_time_ns += now - prev_now
            self.run_time_ns += now - prev_now
            prev_now = now
            # Frame publishing (60 Hz; each game frame is published twice)
            t_pub = t0 + int(k_pub * pub_period)
            if now >= t_pub:
                f = self.frames.take_released(now)
                if f is not None:
                    self.current = f
                    self.unique_published += 1
                if self.current is not None:
                    t_cap = time.monotonic_ns()
                    self.writer.write_nv12(
                        self.current.nv12, t_capture_ns=t_cap, frame_index=self.frames_published + 1,
                        t_source_ns=self.current.t_source_ns,
                    )
                    self.frames_published += 1
                    self.last_frame_t_ns = t_cap
                    self.last_published = self.current
                    self._pub_times.append(t_cap)
                    while self._pub_times and t_cap - self._pub_times[0] > 1_000_000_000:
                        self._pub_times.popleft()
                    last_hb = t_cap
                k_pub += 1
                if now - t_pub > 4 * pub_period:  # too far behind -> realign, don't burst
                    k_pub = int((now - t0) / pub_period) + 1
            if now - last_hb > 50_000_000:
                self.writer.heartbeat()
                last_hb = now
            # Telemetry (100 Hz)
            t_tel = t0 + int(k_tel * tel_period)
            if now >= t_tel:
                self._send_telemetry(now, st)
                k_tel += 1
                if now - t_tel > 4 * tel_period:
                    k_tel = int((now - t0) / tel_period) + 1
            # Wait for the next event or an incoming command (at most 2 ms, so timeout checks stay prompt)
            nxt = min(t0 + int(k_pub * pub_period), t0 + int(k_tel * tel_period), now + 2_000_000)
            timeout = max(0.0, (nxt - time.monotonic_ns()) / 1e9)
            if timeout > 0:
                try:
                    select.select([sock], [], [], timeout)
                except (OSError, ValueError):
                    time.sleep(timeout)

    def _send_telemetry(self, now: int, st: ArbiterState) -> None:
        self.telem_seq += 1
        age_us = 0xFFFFFFFF if st.cmd_age_ns is None else max(0, st.cmd_age_ns // 1000)
        n_pub = len(self._pub_times)
        fps = 0.0
        if n_pub >= 2:
            span = self._pub_times[-1] - self._pub_times[0]
            if span > 0:
                fps = (n_pub - 1) * 1e9 / span
        human = self.human.pad() if self.human.present else Pad()
        self.telem_tx.send(
            Telemetry(
                flags=st.flags,
                seq=self.telem_seq,
                t_ns=time.monotonic_ns(),
                last_cmd_seq=0 if self.last_cmd is None else self.last_cmd.seq,
                last_cmd_age_us=int(min(age_us, 0xFFFFFFFF)),
                human=human,
                output=st.output,
                frames_decoded=self.frames_published,
                last_frame_t_ns=self.last_frame_t_ns,
                video_width=self.cfg.width,
                video_height=self.cfg.height,
                decode_fps=fps,
            )
        )
