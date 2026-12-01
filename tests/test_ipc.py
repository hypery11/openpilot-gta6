import time

import numpy as np

from opgta6 import protocol as P
from opgta6.ipc.shm import FrameRingReader, FrameRingWriter
from opgta6.ipc.udp import CommandReceiver, CommandSender, TelemetryReceiver, TelemetrySender
from opgta6.types import bgr_to_nv12


def test_struct_sizes():
    assert P.CMD.size == 36
    assert P.TELEM.size == 80
    assert P.SHM_HEADER.size == 128
    assert P.SHM_SLOT.size == 64


def test_command_roundtrip():
    pad = P.Pad(buttons=P.BTN_CROSS, lx=-12345, ly=100, rx=7, ry=-7, l2=10, r2=255)
    raw = P.pack_command(42, 123456789, P.CMD_AUTOPILOT, pad)
    c = P.unpack_command(raw)
    assert c is not None and c.seq == 42 and c.t_send_ns == 123456789
    assert c.flags == P.CMD_AUTOPILOT and c.pad == pad
    assert P.unpack_command(raw[:-1]) is None
    assert P.unpack_command(b"X" + raw[1:]) is None


def test_telemetry_roundtrip():
    t = P.Telemetry(
        flags=P.TEL_SESSION | P.TEL_GAMEPAD, seq=9, t_ns=5, last_cmd_seq=3, last_cmd_age_us=1500,
        human=P.Pad(lx=100, r2=40), output=P.Pad(lx=-100, l2=3), frames_decoded=77,
        last_frame_t_ns=99, video_width=1920, video_height=1080, decode_fps=59.94,
    )
    u = P.unpack_telemetry(P.pack_telemetry(t))
    assert u is not None
    assert u.human == t.human and u.output == t.output
    assert u.video_width == 1920 and abs(u.decode_fps - 59.94) < 1e-6
    assert u.session and u.gamepad and not u.override


def test_value_conversion():
    assert P.stick_from_float(1.0) == 32767
    assert P.stick_from_float(-2.0) == -32767
    assert P.trigger_from_float(0.5) == 128
    assert P.Pad(lx=9000).human_active()
    assert not P.Pad(lx=8000, l2=30).human_active()


def test_shm_nv12_roundtrip():
    name = "opgta6_test_nv12"
    w, h = 640, 360
    bgr = np.random.default_rng(0).integers(0, 255, (h, w, 3), dtype=np.uint8)
    nv12 = bgr_to_nv12(bgr)
    with FrameRingWriter(name, max_w=w, max_h=h, slots=3, source="test") as wr:
        r = FrameRingReader(name)
        assert r.open()
        assert r.source == "test"
        assert r.read_latest() is None
        wr.write_nv12(nv12, t_capture_ns=111)
        f = r.read_latest()
        assert f is not None and f.width == w and f.height == h and f.t_capture_ns == 111
        assert np.array_equal(f.data, nv12)
        assert f.gray().shape == (h, w)
        assert r.read_latest() is None  # no new frame
        for i in range(10):  # wrap around all slots
            wr.write_nv12(nv12)
        f2 = r.read_latest()
        assert f2 is not None and f2.seq == 11
        assert r.writer_alive()
        r.close()


def test_shm_bgr_roundtrip():
    name = "opgta6_test_bgr"
    bgr = np.zeros((120, 160, 3), np.uint8)
    bgr[10:20, 30:40] = (1, 2, 3)
    with FrameRingWriter(name, max_w=160, max_h=120, slots=2) as wr:
        wr.write_bgr(bgr)
        r = FrameRingReader(name)
        assert r.open()
        f = r.read_latest()
        assert f is not None and np.array_equal(f.bgr(), bgr)
        r.close()


def test_udp_loopback():
    rx = CommandReceiver(port=47901)
    tx = CommandSender(port=47901)
    tx.send(P.Pad(lx=1), P.CMD_AUTOPILOT)
    tx.send(P.Pad(lx=2), P.CMD_AUTOPILOT)
    time.sleep(0.05)
    c, t_recv = rx.poll()
    assert c is not None and c.pad.lx == 2 and c.seq == 2 and t_recv > 0
    rx.close()
    tx.close()

    trx = TelemetryReceiver(port=47902).start()
    ttx = TelemetrySender(port=47902)
    ttx.send(P.Telemetry(P.TEL_SESSION, 1, time.monotonic_ns(), 0, 0, P.Pad(), P.Pad(), 0, 0, 0, 0, 0.0))
    time.sleep(0.3)
    t, _ = trx.latest()
    assert t is not None and t.session
    trx.stop()
    ttx.close()
