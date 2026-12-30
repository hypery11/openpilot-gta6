"""opbridge/launch_op.sh started in the background must not pass "ignore SIGINT" on to openpilot."""
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAUNCH = ROOT / "opbridge/launch_op.sh"
SHOW = f"{shlex.quote(sys.executable)} -c 'import signal; print(signal.getsignal(signal.SIGINT) == signal.SIG_IGN)'"


def _ignored(command: str) -> str:
    return subprocess.run(["bash", "-c", f"({command}) & wait"], capture_output=True, text=True, check=True).stdout.strip()


def test_openpilot_gets_the_stop_signal_when_started_in_the_background():
    line = re.findall(r"^exec .*$", LAUNCH.read_text(), re.M)[-1]
    assert line.endswith("./manager.py")
    assert _ignored("exec " + SHOW) == "True"  # what "&" does without the fix
    assert _ignored(line.removesuffix("./manager.py") + SHOW) == "False"


def _pattern(name: str) -> str:
    return subprocess.run(["bash", "-c", f'source "{ROOT}/scripts/op_running.sh"; printf %s "${name}"'], capture_output=True, text=True, check=True).stdout


def _matches(name: str, line: str) -> bool:
    return subprocess.run(["grep", "-qE", _pattern(name)], input=line + "\n", text=True).returncode == 0


def test_a_running_openpilot_is_found_by_its_real_names():
    """Up to 0.7.1 the scripts looked for the manager's full path, which is not in its command line: scripts/assist.sh always said
    "openpilot is not running", and a manager left alone stayed for 14 hours."""
    for line in ("python3 ./manager.py", "/opt/homebrew/Python.app/Contents/MacOS/Python ./manager.py",
                 "/x/.venv/bin/python3.12 /Volumes/opdev/openpilot/openpilot/system/manager/manager.py"):
        assert _matches("OP_MANAGER", line) and _matches("OP_ANY", line), line
    assert _matches("OP_ANY", "openpilot.system.hardware.hardwared") and not _matches("OP_MANAGER", "openpilot.system.hardware.hardwared")
    for line in ("vim ./manager.py", "python3 ./my_manager.py", "python3 manager.pyx", "bash opbridge/stop_op.sh"):
        assert not _matches("OP_ANY", line), line


def test_the_pattern_fits_how_openpilot_is_started(tmp_path):
    (tmp_path / "manager.py").write_text("#!/usr/bin/env python3\nimport os, subprocess\n"
                                         "print(subprocess.run(['ps', '-ww', '-o', 'command=', '-p', str(os.getpid())], capture_output=True, text=True).stdout)\n")
    (tmp_path / "manager.py").chmod(0o755)
    line = re.findall(r"^exec .*$", LAUNCH.read_text(), re.M)[-1]
    shown = subprocess.run(["bash", "-c", line], cwd=tmp_path, capture_output=True, text=True, check=True).stdout.strip()
    assert _matches("OP_MANAGER", shown), shown


def test_no_script_has_its_own_idea_of_the_name():
    for p in [*ROOT.glob("opbridge/*.sh"), *ROOT.glob("scripts/*.sh")]:
        if p.name != "op_running.sh":
            assert not re.search(r"pgrep[^\n]*(manager|selfdrive)", p.read_text()), p.name
