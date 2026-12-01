"""Send controller input by hand (through rpbridge, AUTOPILOT flag): for getting in/out of cars, opening the map, setting waypoints, nudging the car.

  uv run python tools/pad.py press triangle            # press triangle for 0.15 s (get in/out)
  uv run python tools/pad.py press cross --hold 0.5    # hold ×
  uv run python tools/pad.py stick lx=-0.6 r2=0.25 --hold 1.5   # steer left with light throttle for 1.5 s
  uv run python tools/pad.py seq "press touchpad; wait 1.5; stick ly=0.8 --hold 0.6; press cross; press circle"
  add --snap out.png: save one frame at the end

Buttons are only sent if they are in rpbridge's --allow-buttons whitelist (Options and PS are not allowed by default).
Any input on a controller connected to the Mac aborts.
"""

from __future__ import annotations

import argparse
import shlex
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from opgta6 import protocol as P  # noqa: E402
from opgta6.ipc.udp import CommandSender, TelemetryReceiver  # noqa: E402

BUTTONS = {
    "cross": P.BTN_CROSS, "x": P.BTN_CROSS, "circle": P.BTN_CIRCLE, "o": P.BTN_CIRCLE,
    "square": P.BTN_SQUARE, "triangle": P.BTN_TRIANGLE, "tri": P.BTN_TRIANGLE,
    "left": P.BTN_DPAD_LEFT, "right": P.BTN_DPAD_RIGHT, "up": P.BTN_DPAD_UP, "down": P.BTN_DPAD_DOWN,
    "l1": P.BTN_L1, "r1": P.BTN_R1, "l3": P.BTN_L3, "r3": P.BTN_R3,
    "options": P.BTN_OPTIONS, "share": P.BTN_SHARE, "touchpad": P.BTN_TOUCHPAD, "ps": P.BTN_PS,
}


class Pad:
    def __init__(self, claim: str = "pad") -> None:
        """claim: the controller name recorded in the lock file (tools/road_operator.py uses "operator")."""
        self.tx = CommandSender(claim=claim)
        self.tr = TelemetryReceiver(takeover=True).start()

    def hold(self, pad: P.Pad, seconds: float) -> bool:
        t_end = time.monotonic() + seconds
        while time.monotonic() < t_end:
            tel, _ = self.tr.latest()
            if tel is not None and tel.override:
                print("human takeover → abort")
                return False
            self.tx.send(pad, P.CMD_AUTOPILOT)
            time.sleep(1 / 60)
        return True

    def release(self, seconds: float = 0.12) -> bool:
        return self.hold(P.Pad(), seconds)

    def close(self) -> None:
        self.tr.stop()


def parse_stick(items: list[str]) -> P.Pad:
    pad = P.Pad()
    for it in items:
        k, _, v = it.partition("=")
        x = float(v)
        if k in ("lx", "ly", "rx", "ry"):
            setattr(pad, k, P.stick_from_float(x))
        elif k in ("l2", "r2"):
            setattr(pad, k, P.trigger_from_float(x))
        elif k in BUTTONS:
            pad.buttons |= BUTTONS[k] if x else 0
        else:
            raise SystemExit(f"unknown {k}")
    return pad


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="pad", epilog='seq "<step>; <step>": run several steps in order; --snap out.png: save one frame at the end')
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("press")
    b.add_argument("button", choices=sorted(BUTTONS))
    b.add_argument("--hold", type=float, default=0.15)
    s = sub.add_parser("stick")
    s.add_argument("axes", nargs="+", help="lx=-0.5 ly=0 rx=… r2=0.3 l2=… or button_name=1")
    s.add_argument("--hold", type=float, default=0.5)
    w = sub.add_parser("wait")
    w.add_argument("seconds", type=float)
    return ap


def run(pad: Pad, a: argparse.Namespace) -> bool:
    if a.cmd == "press":
        ok = pad.hold(P.Pad(buttons=BUTTONS[a.button]), a.hold)
        return ok and pad.release()
    if a.cmd == "stick":
        ok = pad.hold(parse_stick(a.axes), a.hold)
        return ok and pad.release()
    pad.release(a.seconds)  # keep sending neutral while waiting (avoids the watchdog toggling back and forth)
    return True


def snap(path: str) -> None:
    import cv2

    from opgta6.ipc.shm import FrameRingReader

    rd = FrameRingReader()
    if not rd.open(wait_s=2.0):
        print("no frames")
        return
    f = None
    t_end = time.monotonic() + 0.4
    while time.monotonic() < t_end:
        g = rd.wait(0.05)
        if g is not None:
            f = g
    if f is not None:
        cv2.imwrite(path, f.bgr())
        print(f"frame → {path}")
    rd.close()


def main() -> None:
    argv = sys.argv[1:]
    snap_path = None
    if "--snap" in argv:
        i = argv.index("--snap")
        snap_path = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    # parse every step first (--help and bad arguments exit here); only take control once we are sure to send input:
    # taking control stops the running controller (e.g. an opbridge waiting in assist mode)
    ap = parser()
    if argv and argv[0] == "seq":
        if len(argv) < 2:
            ap.error('seq needs a quoted step list, e.g. seq "press cross; wait 1"')
        steps = [ap.parse_args(shlex.split(st.strip())) for st in argv[1].split(";") if st.strip()]
    else:
        steps = [ap.parse_args(argv)]
    pad = Pad()
    try:
        for a in steps:
            if not run(pad, a):
                break
    finally:
        pad.close()
    if snap_path:
        snap(snap_path)


if __name__ == "__main__":
    main()
