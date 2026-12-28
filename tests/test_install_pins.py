"""What the install steps fetch has a fixed version. On 2026-12-28 `uv run --with ultralytics` brought torch 2.16, which has no
torch.jit.trace: the detector could not be made on a new computer, and without it openpilot does not engage."""
import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _tool():
    spec = importlib.util.spec_from_file_location("export_yolo_coreml", ROOT / "tools" / "export_yolo_coreml.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_install_scripts_fetch_fixed_versions():
    loose = []
    for f in [*(ROOT / "scripts").glob("*.sh"), *(ROOT / "opbridge").glob("*.sh")]:
        loose += [f"{f.name}: {p}" for p in re.findall(r"--with[ =]\"?([^\s\"]+)", f.read_text()) if "==" not in p]
    assert not loose


def test_the_export_restarts_itself_with_the_pinned_versions(monkeypatch):
    m = _tool()
    monkeypatch.setattr(m.metadata, "version", lambda p: {**m.PINS, "torch": "2.16.0"}[p])
    assert not m._pinned()
    monkeypatch.setattr(m.metadata, "version", lambda p: {**m.PINS, "torch": m.PINS["torch"] + "+cpu"}[p])
    assert m._pinned()
    asked = []
    monkeypatch.setattr(m.shutil, "which", lambda _: "uv")
    monkeypatch.setattr(m.subprocess, "call", lambda cmd, **k: asked.extend(cmd) or 0)
    try:
        m._reexec_pinned()
    except SystemExit as e:
        assert e.code == 0
    assert all(f"{p}=={v}" in asked for p, v in m.PINS.items())
