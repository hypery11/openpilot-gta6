"""Simulator fake bridge: arbitration rules (same as rpb_protocol.h), delay line, frame queue. Pure logic, deterministic."""

import numpy as np

from opgta6 import protocol as P
from opgta6.protocol import Command, Pad
from opgta6.sim.bridge import Arbiter, DelayLine, FrameQueue, QueuedFrame

MS = 1_000_000


def _cmd(seq, flags=P.CMD_AUTOPILOT, **pad):
    return Command(seq, 0, flags, Pad(**pad))


def test_no_command_is_neutral_and_watchdog():
    a = Arbiter()
    st = a.update(0, None, 0, False, Pad())
    assert st.output == Pad() and not st.ap_output
    assert st.flags & P.TEL_SESSION and st.flags & P.TEL_WATCHDOG
    assert not st.flags & P.TEL_GAMEPAD and st.cmd_age_ns is None


def test_fresh_autopilot_passes_then_watchdog_neutralizes():
    a = Arbiter()
    c = _cmd(1, lx=12000, r2=200)
    st = a.update(1000 * MS, c, 1000 * MS, False, Pad())
    assert st.ap_output and st.output.lx == 12000 and st.output.r2 == 200
    assert st.flags & P.TEL_AP_OUTPUT and not st.flags & P.TEL_WATCHDOG
    st = a.update(1100 * MS, c, 1000 * MS, False, Pad())  # exactly 100 ms: still valid
    assert st.ap_output
    st = a.update(1100 * MS + 1, c, 1000 * MS, False, Pad())  # > 100 ms: timed out
    assert not st.ap_output and st.output == Pad()
    assert st.flags & P.TEL_WATCHDOG and not st.flags & P.TEL_AP_OUTPUT
    assert a.watchdog_trips == 1


def test_command_without_autopilot_flag_is_not_output():
    a = Arbiter()
    st = a.update(10 * MS, _cmd(1, flags=0, lx=20000), 10 * MS, False, Pad())
    assert not st.ap_output and st.output == Pad() and not st.watchdog


def test_buttons_whitelist():
    a = Arbiter()
    st = a.update(0, _cmd(1, buttons=P.BTN_CROSS | P.BTN_OPTIONS, lx=5), 0, False, Pad())
    assert st.ap_output and st.output.buttons == 0 and st.output.lx == 5
    a2 = Arbiter(button_whitelist=P.BTN_CROSS)
    st = a2.update(0, _cmd(1, buttons=P.BTN_CROSS | P.BTN_OPTIONS), 0, False, Pad())
    assert st.output.buttons == P.BTN_CROSS


def test_estop_outputs_human_or_neutral():
    a = Arbiter()
    st = a.update(0, _cmd(1, flags=P.CMD_AUTOPILOT | P.CMD_ESTOP, r2=255), 0, False, Pad())
    assert not st.ap_output and st.output == Pad() and st.flags & P.TEL_ESTOP
    human = Pad(lx=3000, l2=10)  # human input below the threshold still passes through
    st = a.update(1 * MS, _cmd(2, flags=P.CMD_AUTOPILOT | P.CMD_ESTOP, r2=255), 1 * MS, True, human)
    assert st.output == human and st.flags & P.TEL_GAMEPAD
    st = a.update(2 * MS, _cmd(3, r2=255), 2 * MS, True, Pad())  # next command without ESTOP -> resume
    assert st.ap_output and not st.estop


def test_human_override_and_500ms_hold():
    a = Arbiter()
    t = 0
    ap = _cmd(1, lx=-10000, r2=100)
    st = a.update(t, ap, t, True, Pad())
    assert st.ap_output
    # human pushes the stick past 8192 -> yield immediately
    t = 10 * MS
    st = a.update(t, ap, t, True, Pad(lx=9000))
    assert not st.ap_output and st.output.lx == 9000 and st.flags & P.TEL_OVERRIDE
    t_last = t
    # hold for 500 ms after release (output the human's current value = neutral)
    for dt in (100, 300, 500):
        t = t_last + dt * MS
        st = a.update(t, ap, t, True, Pad())
        assert not st.ap_output and st.human_active and st.output == Pad(), dt
    t = t_last + 500 * MS + 1
    st = a.update(t, ap, t, True, Pad())
    assert st.ap_output and not st.human_active
    assert a.override_events == 1


def test_human_thresholds_match_header():
    a = Arbiter()
    for pad, active in (
        (Pad(lx=8192), False), (Pad(lx=8193), True), (Pad(ly=16384), False), (Pad(ly=-16385), True),
        (Pad(rx=-8193), True), (Pad(ry=8193), True), (Pad(l2=30), False), (Pad(l2=31), True),
        (Pad(r2=31), True), (Pad(buttons=P.BTN_L1), True),
    ):
        a = Arbiter()
        st = a.update(0, _cmd(1), 0, True, pad)
        assert st.human_active == active, pad
    # human input does not count when no gamepad is connected
    st = Arbiter().update(0, _cmd(1), 0, False, Pad(lx=30000))
    assert st.ap_output


def test_delay_line_lookup():
    d = DelayLine()
    assert d.at(123) == Pad()
    d.push(100, Pad(lx=1))
    d.push(200, Pad(lx=1))  # identical values are not recorded twice
    d.push(300, Pad(lx=2))
    assert d.at(99) == Pad()
    assert d.at(100).lx == 1 and d.at(299).lx == 1 and d.at(300).lx == 2 and d.at(10**12).lx == 2


def test_frame_queue_releases_latest_due():
    q = FrameQueue()
    z = np.zeros((6, 4), np.uint8)
    for k in range(3):
        q.put(QueuedFrame(release_ns=100 + 10 * k, t_source_ns=k, game_frame=k, nv12=z))
    assert q.take_released(99) is None
    f = q.take_released(115)
    assert f is not None and f.game_frame == 1  # 0 expired and was dropped; returns the newest publishable frame, 1
    assert q.take_released(115) is None
    assert q.take_released(1000).game_frame == 2
