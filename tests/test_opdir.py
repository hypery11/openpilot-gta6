"""Which openpilot checkout is used: opbridge/opdir.py and scripts/opdir.sh must agree."""
import os
import subprocess
from pathlib import Path

import pytest

from opbridge.opdir import openpilot_dir

ROOT = Path(__file__).resolve().parents[1]


def _shell(env: dict) -> Path:
    r = subprocess.run(["bash", "-euo", "pipefail", "-c", f"source '{ROOT}/scripts/opdir.sh'; echo \"$OP\""],
                       capture_output=True, text=True, env=env, check=True)
    return Path(r.stdout.strip())


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("OPENPILOT_DIR", raising=False)
    (tmp_path / ".config/openpilot-gta6").mkdir(parents=True)
    (tmp_path / "op10/openpilot").mkdir(parents=True)
    return tmp_path


def test_the_setting_picks_the_checkout(home):
    for text in (f"{home}/op10\n", "~/op10\n"):
        (home / ".config/openpilot-gta6/openpilot_dir").write_text(text)
        assert openpilot_dir() == _shell(dict(os.environ)) == home / "op10"


def test_the_environment_variable_still_wins(home, monkeypatch):
    (home / ".config/openpilot-gta6/openpilot_dir").write_text(f"{home}/op10\n")
    monkeypatch.setenv("OPENPILOT_DIR", str(home / "other"))
    assert openpilot_dir() == _shell(dict(os.environ)) == home / "other"


def test_a_missing_checkout_in_the_setting_is_ignored(home):
    without = _shell(dict(os.environ))
    for text in ("", f"{home}/gone\n"):
        (home / ".config/openpilot-gta6/openpilot_dir").write_text(text)
        assert _shell(dict(os.environ)) == without != home / "gone"
        assert openpilot_dir() != home / "gone"
