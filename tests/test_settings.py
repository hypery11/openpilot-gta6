"""opbridge/settings.py: layering order, strict checks, hot reload (in-place edits, only changed fields, pinned values, restart-required fields)."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from opgta6.control.recovery import RecoveryConfig, StuckRecovery
from opbridge import settings as st
from opbridge.aeb import Aeb


def _write(p: Path, text: str) -> None:
    p.write_text(text)
    # two writes within the same second: mtime_ns may also be equal (filesystem resolution) -> push it later so the change is visible
    t = time.time() + (getattr(_write, "n", 0) + 1)
    _write.n = getattr(_write, "n", 0) + 1
    os.utime(p, (t, t))


def _s(tmp_path, team="", local="", sets=(), run_keys=None):
    a, b = tmp_path / "opbridge.toml", tmp_path / "opbridge.local.toml"
    if team:
        _write(a, team)
    if local:
        _write(b, local)
    logs = []
    return st.Settings(files=[a, b], sets=sets, run_keys=run_keys, log=logs.append), a, b, logs


def test_layers_override_in_order_and_record_sources(tmp_path):
    s, *_ = _s(tmp_path, team="[aeb]\nttc_brake_s = 4.0\ncut_gap_m = 9.0\n", local="[aeb]\nttc_brake_s = 3.5\n",
               sets=["recovery.reverse_s=4"])
    assert s["aeb"].ttc_brake_s == 3.5 and s["aeb"].cut_gap_m == 9.0
    assert s["recovery"].reverse_s == 4.0 and isinstance(s["recovery"].reverse_s, float)
    assert s.source["aeb.ttc_brake_s"].endswith("opbridge.local.toml") and s.source["recovery.reverse_s"] == "--set"
    d = s.dump()["sections"]["aeb"]
    assert d["ttc_brake_s"] == {"value": 3.5, "source": s.source["aeb.ttc_brake_s"]}


def test_typos_and_wrong_types_are_errors_with_a_hint(tmp_path):
    with pytest.raises(st.SettingsError, match="did you mean 'reverse_s'"):
        _s(tmp_path, team="[recovery]\nrevers_s = 3\n")
    with pytest.raises(st.SettingsError, match="unknown section"):
        _s(tmp_path, team="[recovry]\nreverse_s = 3\n")
    with pytest.raises(st.SettingsError, match="expected true/false"):
        _s(tmp_path, team="[recovery]\nenabled = 1\n")
    with pytest.raises(st.SettingsError, match="expected a number"):
        _s(tmp_path, team='[recovery]\nreverse_s = "3"\n')
    with pytest.raises(st.SettingsError, match="not a run.py option"):
        _s(tmp_path, team="[run]\ncruise_kpf = 40\n", run_keys={"cruise_kph", "throttle_max"})


def test_run_section_gives_cli_defaults(tmp_path):
    s, *_ = _s(tmp_path, team="[run]\ncruise_kph = 40\n", run_keys={"cruise_kph"})
    assert s.run == {"cruise_kph": 40}


def test_hot_reload_changes_the_live_component_in_place(tmp_path):
    s, team, local, logs = _s(tmp_path, team="[recovery]\nreverse_s = 3.0\n")
    rec = StuckRecovery(s["recovery"])
    aeb = Aeb(s["aeb"])
    _write(team, "[recovery]\nreverse_s = 4.5\n[aeb]\nttc_brake_s = 2.0\n")
    msgs = s.poll(now=10.0)
    assert any("recovery.reverse_s: 3.0 -> 4.5" in m for m in msgs)
    assert rec.cfg.reverse_s == 4.5 and aeb.cfg.ttc_brake_s == 2.0  # same instance: components see it immediately
    assert "Settings reloaded" in s.notice_text(11.0) and s.notice_text(20.0) == ""
    assert s.poll(now=12.0) == []  # no further change -> nothing to do


def test_reload_keeps_runtime_learned_values_and_reverts_removed_keys(tmp_path):
    s, team, _, _ = _s(tmp_path, team="[follow]\npredict_s = 0.9\n[aeb]\nttc_brake_s = 2.0\n")
    s["follow"].predict_s = 1.234  # learned at runtime (written back by steering identification)
    _write(team, "[follow]\npredict_s = 0.9\n")  # only aeb.ttc_brake_s removed
    s.poll()
    assert s["follow"].predict_s == 1.234  # fields unchanged in the file are left alone
    assert s["aeb"].ttc_brake_s == st.SECTIONS["aeb"]().ttc_brake_s  # removed ones go back to the default
    assert s.configured("follow", "predict_s") == 0.9  # a "reset" goes back to the config file value


def test_pinned_restart_only_and_bad_reload(tmp_path):
    s, team, _, logs = _s(tmp_path, team="[pedals]\nthrottle_max = 0.5\n")
    s.pin("pedals.throttle_max", 0.75, "--throttle-max")
    _write(team, "[pedals]\nthrottle_max = 0.4\n[gain_adapt]\nbands = [[1.0, 2.0]]\n[run]\ncruise_kph = 30\n")
    msgs = s.poll()
    assert s["pedals"].throttle_max == 0.75 and any("kept" in m for m in msgs)
    assert s["gain_adapt"].bands != ((1.0, 2.0),) and any("needs a restart" in m for m in msgs)
    assert any("[run]" in m and "restart" in m for m in msgs)
    _write(team, "[pedals]\nthrottle_max = \n")  # a half-saved broken file
    msgs = s.poll()
    assert msgs and "keeping the previous values" in msgs[0] and s["pedals"].throttle_max == 0.75


def test_rebase_uses_the_main_config_recovery_instance_then_the_opbridge_layers(tmp_path):
    s, *_ = _s(tmp_path, team="[recovery]\nreverse_l2 = 0.9\n")
    opgta6 = RecoveryConfig(reverse_s=2.5, reverse_l2=0.6)
    s.rebase("recovery", opgta6, "configs/default.toml")
    assert s["recovery"] is opgta6
    assert opgta6.reverse_s == 2.5 and opgta6.reverse_l2 == 0.9
    assert s.source["recovery.reverse_s"] == "configs/default.toml"
    assert s.configured("recovery", "reverse_s") == 2.5


def test_set_values_are_parsed_as_toml():
    assert st.parse_set("recovery.escalate=[[1, 1, 1, 1]]") == ("recovery", "escalate", [[1, 1, 1, 1]])
    assert st.parse_set("recovery.look_back=false")[2] is False
    with pytest.raises(st.SettingsError):
        st.parse_set("reverse_s=3")


def test_template_lists_every_field_and_parses_when_uncommented():
    import dataclasses
    import tomllib

    tables, cur = {}, None
    for line in st.template().splitlines():
        if line.startswith("# [") and line.endswith(")"):
            cur = line[3:line.index("]")]
            tables[cur] = []
        elif cur and line.startswith("# ") and not line.startswith("#   ") and " = " in line:
            tables[cur].append(line[2:].split("  # ")[0])
    parsed = tomllib.loads("\n".join(f"[{k}]\n" + "\n".join(v) for k, v in tables.items()))
    for name, cls in st.SECTIONS.items():
        assert set(parsed[name]) == {f.name for f in dataclasses.fields(cls)}
    # the template with comments removed is itself a valid config (values = defaults)
    s = st.Settings(files=[], sets=[f"{n}.{k}={st._toml(v)}" for n, kv in parsed.items() for k, v in kv.items()])
    assert all(src == "--set" for src in s.source.values())
