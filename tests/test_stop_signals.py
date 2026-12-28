"""A stop signal that arrives twice (Ctrl-C and `uv run` passing it on) must not hang the program (2026-12-28)."""
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CHILD = """
import signal, sys, threading, time
from opgta6.ipc.stopflag import StopFlag
flag = {"flag": StopFlag, "event": threading.Event}[sys.argv[1]]()
for s in (signal.SIGINT, signal.SIGTERM):
    signal.signal(s, lambda *_: flag.set())
print("ready", flush=True)
end = time.monotonic() + 1.0
while time.monotonic() < end:
    flag.is_set()
for s in (signal.SIGINT, signal.SIGTERM):
    signal.signal(s, signal.SIG_IGN)
print("ended" if flag.is_set() else "no signal", flush=True)
"""


def child(kind: str, wait_s: float) -> str:
    """The signals have to come from outside: only then does one arrive while the handler of the other is running."""
    p = subprocess.Popen([sys.executable, "-c", CHILD, kind], cwd=ROOT, stdout=subprocess.PIPE, text=True)
    try:
        assert p.stdout.readline().strip() == "ready"
        end = time.monotonic() + 0.8
        while time.monotonic() < end:
            p.send_signal(signal.SIGINT)
            p.send_signal(signal.SIGTERM)
            time.sleep(0.0003)
        return p.communicate(timeout=wait_s)[0].strip()
    except subprocess.TimeoutExpired:
        return "hangs"
    finally:
        p.kill()
        p.wait()


def test_a_burst_of_stop_signals_does_not_hang():
    assert child("flag", 20) == "ended"


def test_no_signal_handler_sets_a_threading_event():
    """Every program that handles signals itself uses StopFlag for it."""
    run, sim = (ROOT / "opbridge/run.py").read_text(), (ROOT / "opgta6/sim/runner.py").read_text()
    assert re.search(r"self\.quit = StopFlag\(\)", run) and re.search(r"self\._stop = StopFlag\(\)", sim)
