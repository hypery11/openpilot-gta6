"""Simulator CLI: python -m opgta6.sim prints a summary when done, exits cleanly on Ctrl-C, checks arguments, and removes shared memory on exit.

Uses shm "opgta6_sim_test" and ports 47201/47202/47203 (not the defaults).
"""

import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from opgta6.ipc.shm import FrameRingReader
from opgta6.sim.testing import exclusive_resource

ROOT = Path(__file__).resolve().parents[1]
ARGS = ["--shm", "opgta6_sim_test", "--cmd-port", "47201", "--telem-port", "47202", "--gt-port", "47203"]


@pytest.fixture(scope="module", autouse=True)
def _serialize():
    # someone else may be running the full suite on the same machine: queue on a file lock (opgta6_sim_test and 47201-47203 are shared)
    with exclusive_resource("opgta6_sim_test"):
        yield


def _run(extra, **kw):
    return subprocess.run([sys.executable, "-m", "opgta6.sim", *ARGS, *extra], capture_output=True, text=True, cwd=ROOT, **kw)


def test_cli_duration_prints_summary_and_cleans_up():
    r = _run(["--duration", "2", "--quiet", "--npc", "2", "--res", "640x360", "--camera", "hood"], timeout=90)
    assert r.returncode == 0, r.stderr
    out = r.stdout
    print(out)
    for key in ("opgta6.sim summary", "distance", "avg speed", "lateral error", "off road", "render"):
        assert key in out
    assert not FrameRingReader("opgta6_sim_test").open()  # unlinked on exit


def test_cli_sigint_exits_cleanly():
    p = subprocess.Popen([sys.executable, "-m", "opgta6.sim", *ARGS, "--npc", "0"], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        time.sleep(4.0)
        p.send_signal(signal.SIGINT)
        out, err = p.communicate(timeout=30)
    finally:
        if p.poll() is None:
            p.kill()
    assert p.returncode == 0, err
    assert "opgta6.sim: 1280x720 chase" in out and "opgta6.sim summary" in out


def test_cli_rejects_bad_args():
    assert _run(["--veh", "no_such_param=1"], timeout=60).returncode == 2
    assert _run(["--res", "641x360"], timeout=60).returncode == 2
    h = _run(["--help"], timeout=60)
    assert h.returncode == 0
    for flag in ("--res", "--camera", "--input-delay-ms", "--pipeline-delay-ms", "--game-fps", "--shm", "--cmd-port",
                 "--telem-port", "--gt-port", "--show", "--seed", "--npc"):
        assert flag in h.stdout
