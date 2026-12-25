"""opbridge/launch_op.sh started in the background must not pass "ignore SIGINT" on to openpilot."""
import re
import shlex
import subprocess
import sys
from pathlib import Path

LAUNCH = Path(__file__).resolve().parents[1] / "opbridge/launch_op.sh"
SHOW = f"{shlex.quote(sys.executable)} -c 'import signal; print(signal.getsignal(signal.SIGINT) == signal.SIG_IGN)'"


def _ignored(command: str) -> str:
    return subprocess.run(["bash", "-c", f"({command}) & wait"], capture_output=True, text=True, check=True).stdout.strip()


def test_openpilot_gets_the_stop_signal_when_started_in_the_background():
    line = re.findall(r"^exec .*$", LAUNCH.read_text(), re.M)[-1]
    assert line.endswith("./manager.py")
    assert _ignored("exec " + SHOW) == "True"  # what "&" does without the fix
    assert _ignored(line.removesuffix("./manager.py") + SHOW) == "False"
