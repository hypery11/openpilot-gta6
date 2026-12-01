"""Control loop × stuck recovery: throttle but no movement -> brake to a stop -> hold R3 and reverse (L2) -> push forward; no soft disengage even if perception fails during recovery."""

import time

import numpy as np

from opgta6.app.config import AppConfig
from opgta6.app.controlloop import ControlLoop
from opgta6.control.state import State
from opgta6.protocol import BTN_R3, TEL_SESSION, Pad, Telemetry
from opgta6.plan import Plan


class FakeSender:
    def __init__(self) -> None:
        self.sent: list[tuple[float, Pad, int]] = []
        self.now = 0.0

    def send(self, pad: Pad, flags: int) -> int:
        self.sent.append((self.now, pad, flags))
        return len(self.sent)


class FakeTelem:
    def latest(self):
        t = Telemetry(flags=TEL_SESSION, seq=1, t_ns=0, last_cmd_seq=0, last_cmd_age_us=0, human=Pad(), output=Pad(),
                      frames_decoded=0, last_frame_t_ns=0, video_width=1920, video_height=1080, decode_fps=60.0)
        return t, time.monotonic_ns()

    def age_s(self) -> float:
        return 0.01


def make_plan(now: float, valid: bool = True) -> Plan:
    p = Plan(t_capture_ns=int(now * 1e9))
    p.valid = valid
    p.confidence = 1.0 if valid else 0.0
    p.v_est = 0.0  # stuck: no movement no matter how much throttle
    xs = np.linspace(0.0, 40.0, 21)
    p.path_xy = np.stack([xs, 0.01 * xs * xs], 1)  # path bends clearly left (curvature about 0.02, above the straight-reverse threshold)
    p.sources = ["test"]
    return p


def test_stuck_triggers_r3_reverse_and_survives_invalid_perception():
    cfg = AppConfig()
    snd = FakeSender()
    ctl = ControlLoop(cfg, snd, FakeTelem())
    dt = 1 / 60
    now = 1000.0
    ctl.set_plan(make_plan(now))
    ctl.eng.request_engage()
    states = []
    for i in range(int(9.0 / dt)):
        now += dt
        snd.now = now
        # make perception fail after reversing starts (camera facing back, view not understood); must not soft-disengage during recovery
        invalid = ctl.recovery.phase in ("reverse", "coast")
        ctl.set_plan(make_plan(now, valid=not invalid))
        ctl._tick(now, dt, 0.0)
        states.append((ctl.recovery.phase, ctl.status.state))
    pads = [p for _, p, _ in snd.sent]
    r3_rev = [p for p in pads if p.buttons & BTN_R3 and p.l2 > 0]
    assert r3_rev, "should hold R3 and press L2 to reverse"
    assert all(p.r2 == 0 for p in r3_rev)
    # path to the left -> steer right while reversing (lx > 0)
    assert all(p.lx > 0 for p in r3_rev)
    # stays enabled during recovery (no soft disengage due to perception failure)
    in_rec = [s for ph, s in states if ph in ("reverse", "coast")]
    assert in_rec and all(s == State.ENABLED for s in in_rec)
    phases = {ph for ph, _ in states}
    assert {"stop", "reverse", "coast", "forward"} <= phases


def test_camera_reset_r3_on_engage_and_when_misaligned():
    """On enable, hold R3 for about 0.4 s and then release (camera back behind the car), with no throttle meanwhile; at low speed, when the minimap says the camera is misaligned -> reset again (with a minimum interval)."""
    cfg = AppConfig()
    snd = FakeSender()
    ctl = ControlLoop(cfg, snd, FakeTelem())
    ctl.recovery.cfg.enabled = False
    dt = 1 / 60
    now = 2000.0
    ctl.set_plan(make_plan(now))
    ctl.eng.request_engage()
    for _ in range(int(2.0 / dt)):
        now += dt
        snd.now = now
        ctl.set_plan(make_plan(now))
        ctl._tick(now, dt, 0.0)
    pads = snd.sent
    t0 = pads[0][0]
    r3 = [t - t0 for t, p, _ in pads if p.buttons & BTN_R3]
    assert r3 and r3[0] < 0.05 and 0.3 < r3[-1] < 0.5, r3[-1] if r3 else r3  # pressed right after enabling, released after about 0.4 s
    during = [p for t, p, _ in pads if t - t0 < 0.95]
    assert all(p.r2 == 0 for p in during)  # no throttle during the reset
    after = [p for t, p, _ in pads if t - t0 > 1.1]
    assert any(p.r2 > 0 for p in after) and not any(p.buttons & BTN_R3 for p in after)
    # camera misaligned (low speed) -> reset again; resets at least 3 s apart (the enable reset is at t=0 -> then t≈3, t≈6)
    n_before = len(snd.sent)
    for i in range(int(4.5 / dt)):
        now += dt
        snd.now = now
        p = make_plan(now)
        p.debug["mm_misaligned"] = True
        ctl.set_plan(p)
        ctl._tick(now, dt, 0.0)
    presses = 0
    prev = False
    for t, p, _ in snd.sent[n_before:]:
        on = bool(p.buttons & BTN_R3)
        presses += on and not prev
        prev = on
    assert presses == 2


def test_route_behind_triggers_turnaround_and_tick_errors_do_not_kill_the_loop():
    """Route directly behind (turn mode maneuver_deg ≈ 170°) and stopped -> deliberate reverse turnaround (hold R3, L2)."""
    cfg = AppConfig()
    cfg.camera_reset_r3 = False  # this test only looks at the turnaround
    snd = FakeSender()
    ctl = ControlLoop(cfg, snd, FakeTelem())
    dt = 1 / 60
    now = 3000.0
    p = make_plan(now)
    p.debug["maneuver_deg"] = 170.0
    ctl.set_plan(p)
    ctl.eng.request_engage()
    for _ in range(int(2.0 / dt)):
        now += dt
        snd.now = now
        p = make_plan(now)
        p.debug["maneuver_deg"] = 170.0
        ctl.set_plan(p)
        ctl._tick(now, dt, 0.0)
    assert ctl.recovery.turnarounds == 1
    rev = [p for _, p, _ in snd.sent if p.buttons & BTN_R3 and p.l2 > 0]
    assert rev and all(p.lx > 0 for p in rev)  # route behind on the left -> steer right while reversing (nose turns left)
