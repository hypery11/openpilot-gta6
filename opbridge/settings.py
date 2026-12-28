#!/usr/bin/env python3
"""opbridge parameters: single entry point for every component's
settings (layering, strict checks, hot reload, reproducibility).

Each component (AEB, unstuck recovery, route following...) has its own XxxConfig
dataclass; the defaults in code carry their explanations and measurement notes.
This module gathers them into one settings tree that TOML can override, layered in this order (later wins):

  1. Code defaults (each module's XxxConfig)
  2. The matching section in the profile's opgta6 config files (currently only [recovery], configs/default.toml)
  3. configs/opbridge.toml          team-shared overrides (version controlled)
  4. configs/opbridge.local.toml    personal overrides (not version controlled)
  5. --settings FILE                one extra layer (A/B: one file per parameter set)
  6. --set section.key=value        command line (repeatable)
  7. Explicit command-line flags (--throttle-max, --speed-gains...): pinned, hot reload never overrides them

The [run] section holds defaults for run.py's command-line flags (flag
name with - replaced by _); the command line still overrides it.

Strict: unknown sections / fields or type mismatches → error with the
closest valid name suggested (a typo never silently does nothing).

Hot reload: run.py calls poll() every second. A settings file changed → re-read
and check; if it passes, write the "changed fields" in place into the live
config instances (components see them on the next control cycle) and print old
-> new; a read or check failure → keep the old values and print the error.
Only values in the files are compared: values learned at runtime and written back (e.g.
follow.predict_s from steering identification) are not overwritten by files that did not change them.
RESTART_ONLY fields and [run] only print a restart notice.

  uv run python -m opbridge.settings show # effective values and sources (only those differing from code defaults)
  uv run python -m opbridge.settings show --all
  uv run python -m opbridge.settings template > configs/opbridge.local.toml
  # every parameter (commented out) + description
  uv run python -m opbridge.settings check                   # validate the settings files only
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import difflib
import inspect
import json
import math
import re
import sys
import time
import tomllib
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from opgta6.control.recovery import RecoveryConfig  # noqa: E402
from opbridge.actuators import PedalConfig, SpeedTrackConfig  # noqa: E402
from opbridge.aeb import AebConfig  # noqa: E402
from opbridge.autopitch import AutoPitchConfig  # noqa: E402
from opbridge.camheight import CameraHeightConfig  # noqa: E402
from opbridge.egocar import EgoFinderConfig  # noqa: E402
from opbridge.engage import EngageConfig  # noqa: E402
from opbridge.frames import PictureConfig  # noqa: E402
from opbridge.leadveto import LeadVetoConfig  # noqa: E402
from opbridge.crossing import CrossConfig, SideConfig  # noqa: E402
from opbridge.oncoming import OncomingConfig  # noqa: E402
from opbridge.routeodo import CalibConfig  # noqa: E402
from opbridge.steerid import GainAdaptConfig, SteerIdConfig, TurnLoopConfig  # noqa: E402
from opbridge.supervisor import SupervisorConfig  # noqa: E402
from opbridge.turnassist import FollowConfig, KeepConfig, TurnConfig  # noqa: E402
from opbridge.wrongway import WrongWayConfig  # noqa: E402

# section name → config class (the section name is the TOML [section])
SECTIONS: dict[str, type] = {
    "aeb": AebConfig,  # our own AEB (YOLO on the chase view)
    "recovery": RecoveryConfig,  # stuck → hold R3 to reverse out
    "speed": SpeedTrackConfig,  # speed tracking (openpilot longitudinal plan → R2 / L2)
    "pedals": PedalConfig,  # acceleration → trigger feedforward
    "follow": FollowConfig,  # the adapter's own GPS line following
    "turn": TurnConfig,  # navigation turn assist
    "keep": KeepConfig,  # keep left / keep right (lane change)
    "lead_veto": LeadVetoConfig,  # close leads not confirmed by YOLO → openpilot ignores them
    "autopitch": AutoPitchConfig,  # online chase camera pitch calibration for the virtual camera
    "camera_height": CameraHeightConfig,  # another vehicle with a higher or lower chase camera, from the lane width
    "wrong_way": WrongWayConfig,  # wrong-way detection (yellow line on the right)
    "oncoming": OncomingConfig,  # wrong carriageway: oncoming vehicles pass on our right
    "crossing": CrossConfig,  # cross traffic while the bridge drives through a junction
    "side_hold": SideConfig,  # a vehicle right beside us on the side route following turns to
    "steer_id": SteerIdConfig,  # steering delay / gain identification during route following
    "gain_adapt": GainAdaptConfig,  # steering gain correction while openpilot is engaged
    "turn_loop": TurnLoopConfig,  # the car turns as openpilot asks (pull of the road, wrong gain, wrong speed)
    "engage": EngageConfig,  # double-press Create to take over / hand back
    "picture": PictureConfig,  # when pictures go to openpilot, and the road moved to that moment
    "ego_finder": EgoFinderConfig,  # YOLO measures our own car's box (virtual camera mask)
    "route_calib": CalibConfig,  # GPS route distance → speed scale calibration
    "supervisor": SupervisorConfig,  # decision timing: switch to route following, wait, give up, camera R3 reset
}
# changes need a restart (consumed when the component is built)
RESTART_ONLY = {"gain_adapt.bands"}
TEAM = ROOT / "configs" / "opbridge.toml"
LOCAL = ROOT / "configs" / "opbridge.local.toml"
DEFAULT_FILES = (TEAM, LOCAL)


class SettingsError(ValueError):
    pass


def _hint(name: str, options) -> str:
    m = difflib.get_close_matches(name, list(options), n=1, cutoff=0.6)
    return f" (did you mean '{m[0]}'?)" if m else ""


def _tuple(v: Any) -> Any:
    return tuple(_tuple(x) for x in v) if isinstance(v, (list, tuple)) else v


def _coerce(cur: Any, v: Any, where: str) -> Any:
    """File value → same type as the code default; mismatch is an error (bool is not a number, numbers cannot be NaN)."""
    if isinstance(cur, bool):
        if isinstance(v, bool):
            return v
        raise SettingsError(f"{where}: expected true/false, got {v!r}")
    if isinstance(cur, int):
        if isinstance(v, int) and not isinstance(v, bool):
            return v
        if isinstance(v, float) and v.is_integer():
            return int(v)
        raise SettingsError(f"{where}: expected an integer, got {v!r}")
    if isinstance(cur, float):
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            return float(v)
        raise SettingsError(f"{where}: expected a number, got {v!r}")
    if isinstance(cur, str):
        if isinstance(v, str):
            return v
        raise SettingsError(f"{where}: expected a string, got {v!r}")
    if isinstance(cur, tuple):
        if isinstance(v, (list, tuple)):
            return _tuple(v)
        raise SettingsError(f"{where}: expected an array, got {v!r}")
    raise SettingsError(f"{where}: field type {type(cur).__name__} cannot be set from a file")


def parse_set(item: str) -> tuple[str, str, Any]:
    """'section.key=value' → (section, key, value). The value is parsed
    as TOML (4.5, true, [1, 2], "text"); if that fails it is a string."""
    if "=" not in item or "." not in item.split("=", 1)[0]:
        raise SettingsError(f"--set {item!r}: expected section.key=value")
    lhs, raw = item.split("=", 1)
    sec, key = lhs.strip().split(".", 1)
    try:
        val = tomllib.loads(f"v = {raw.strip()}")["v"]
    except tomllib.TOMLDecodeError:
        val = raw.strip()
    return sec.strip(), key.strip(), val


class Settings:
    """Holds each section's config instance (components take these instances
    when built → hot reload edits them in place and components see it at once)."""

    def __init__(self, files=DEFAULT_FILES, sets=(), run_keys=None, log: Callable[[str], None] | None = None) -> None:
        self.files = [Path(f) for f in files]
        self.sets = list(sets)
        self.run_keys = set(run_keys) if run_keys is not None else None
        self.log = log or (lambda s: print(s, flush=True))
        self.cfg: dict[str, Any] = {name: cls() for name, cls in SECTIONS.items()}
        self.baseline = {name: self._snap(inst) for name, inst in self.cfg.items()}
        self.base_src: dict[str, str] = {}  # "section.field" → source in layer 2 (opgta6 config file)
        self.pinned: dict[str, str] = {}  # "section.field" → why it is pinned (command-line flag)
        self.source: dict[str, str] = {}  # "section.field" → source of the effective value
        self.run: dict[str, Any] = {}  # [run]: defaults for command-line flags
        self.changes: list[dict] = []  # hot reloads applied at runtime (written to the log)
        self.notice = ("", 0.0)  # for the HUD: (message, time.monotonic())
        self._mtimes = self._stat()
        self.merged = self._load()
        self._apply(self.merged, initial=True)

    # ------------------------------------------------------------ loading
    @staticmethod
    def _snap(inst: Any) -> dict[str, Any]:
        return {f.name: copy.deepcopy(getattr(inst, f.name)) for f in dataclasses.fields(inst)}

    def _stat(self) -> dict[Path, float | None]:
        out = {}
        for p in self.files:
            try:
                out[p] = p.stat().st_mtime_ns
            except OSError:
                out[p] = None
        return out

    def _layers(self) -> list[tuple[str, dict]]:
        layers = []
        for p in self.files:
            if not p.exists():
                continue
            try:
                with open(p, "rb") as fh:
                    layers.append((self._label(p), tomllib.load(fh)))
            except tomllib.TOMLDecodeError as e:
                raise SettingsError(f"{self._label(p)}: {e}") from None
        if self.sets:
            d: dict[str, dict] = {}
            for item in self.sets:
                sec, key, val = parse_set(item)
                d.setdefault(sec, {})[key] = val
            layers.append(("--set", d))
        return layers

    @staticmethod
    def _label(p: Path) -> str:
        try:
            return str(p.resolve().relative_to(ROOT))
        except ValueError:
            return str(p)

    def _load(self) -> dict[str, dict[str, tuple[Any, str]]]:
        """Stack all layers and check → {section: {field: (value,
        source)}} (the "run" section holds command-line flag defaults)."""
        merged: dict[str, dict[str, tuple[Any, str]]] = {}
        for label, data in self._layers():
            for sec, table in data.items():
                if not isinstance(table, dict):
                    raise SettingsError(f"{label}: '{sec}' must be a [section] table")
                if sec == "run":
                    for k, v in table.items():
                        if self.run_keys is not None and k not in self.run_keys:
                            raise SettingsError(f"{label}: [run] {k} is not a run.py option{_hint(k, self.run_keys)}")
                        merged.setdefault("run", {})[k] = (v, label)
                    continue
                if sec not in SECTIONS:
                    raise SettingsError(f"{label}: unknown section [{sec}]{_hint(sec, list(SECTIONS) + ['run'])}")
                names = self.baseline[sec]
                for k, v in table.items():
                    if k not in names:
                        raise SettingsError(f"{label}: unknown key {sec}.{k}{_hint(k, names)}")
                    merged.setdefault(sec, {})[k] = (_coerce(names[k], v, f"{label}: {sec}.{k}"), label)
        return merged

    # ------------------------------------------------------------ applying
    def _apply(self, merged: dict, initial: bool) -> list[str]:
        """Write merged into the config instances. On hot reload only fields that "changed in
        the files this time" are touched; fields removed from a file go back to the default."""
        msgs: list[str] = []
        old = {} if initial else self.merged
        keys = {(s, k) for s, kv in merged.items() if s != "run" for k in kv}
        keys |= {(s, k) for s, kv in old.items() if s != "run" for k in kv}
        for sec, key in sorted(keys):
            full = f"{sec}.{key}"
            new = merged.get(sec, {}).get(key)
            prev = old.get(sec, {}).get(key)
            if not initial and new is not None and prev is not None and new[0] == prev[0]:
                if new[1] != prev[1]:
                    self.source[full] = new[1]
                continue  # this value did not change in the files: keep the runtime value (it may have been learned online)
            target, src = new if new is not None else (self.baseline[sec][key], self.base_src.get(full, "default"))
            if full in self.pinned:
                if not initial:
                    msgs.append(f"{full}: kept {getattr(self.cfg[sec], key)!r} ({self.pinned[full]})")
                continue
            cur = getattr(self.cfg[sec], key)
            if not initial and full in RESTART_ONLY:
                if cur != target:
                    msgs.append(f"{full}: {cur!r} -> {target!r} needs a restart (not applied)")
                continue
            if cur != target:
                setattr(self.cfg[sec], key, copy.deepcopy(target))
                if not initial:
                    msgs.append(f"{full}: {cur!r} -> {target!r}")
            self.source[full] = src
        new_run = {k: v for k, (v, _) in merged.get("run", {}).items()}
        if not initial and new_run != self.run:
            changed = sorted(k for k in set(new_run) | set(self.run) if new_run.get(k) != self.run.get(k))
            msgs.append(f"[run] {', '.join(changed)} changed: restart run.py to apply")
        if initial:
            self.run = new_run
        return msgs

    def rebase(self, name: str, inst: Any, label: str) -> None:
        """Layer 2: use an instance already loaded elsewhere (e.g. cfg.recovery from the
        opgta6 config files) as this section's base, then stack opbridge's layers on top."""
        defaults = self._snap(SECTIONS[name]())
        self.cfg[name] = inst
        self.baseline[name] = self._snap(inst)
        for k, v in self.baseline[name].items():
            if v != defaults[k]:
                self.base_src[f"{name}.{k}"] = label
                self.source[f"{name}.{k}"] = label
        for k, (v, src) in self.merged.get(name, {}).items():
            full = f"{name}.{k}"
            if full not in self.pinned:
                setattr(inst, k, copy.deepcopy(v))
                self.source[full] = src

    def pin(self, full: str, value: Any, why: str) -> None:
        """Values set by command-line flags: written in, never touched by hot reload."""
        sec, key = full.split(".", 1)
        setattr(self.cfg[sec], key, value)
        self.pinned[full] = why
        self.source[full] = why

    def configured(self, sec: str, key: str) -> Any:
        """Value given by the settings files (or default), without changes
        learned at runtime: used when online learning "starts over"."""
        hit = self.merged.get(sec, {}).get(key)
        return copy.deepcopy(hit[0] if hit is not None else self.baseline[sec][key])

    def __getitem__(self, name: str) -> Any:
        return self.cfg[name]

    # ------------------------------------------------------------ hot reload
    def poll(self, now: float | None = None) -> list[str]:
        """Settings file changed → reload and apply; returns a message
        (empty = no change). Read / check failure → keep the old values."""
        m = self._stat()
        if m == self._mtimes:
            return []
        self._mtimes = m
        try:
            merged = self._load()
        except SettingsError as e:
            msg = f"[settings] reload failed, keeping the previous values: {e}"
            self.log(msg)
            self.notice = ("Settings reload failed (see console)", time.monotonic() if now is None else now)
            return [msg]
        msgs = self._apply(merged, initial=False)
        self.merged = merged
        if not msgs:
            msgs = ["no effective change"]
        t = time.monotonic() if now is None else now
        for s in msgs:
            self.log(f"[settings] {s}")
        applied = [s for s in msgs if "->" in s and "not applied" not in s]
        self.changes.append({"t": round(t, 3), "changes": msgs})
        self.notice = (f"Settings reloaded: {applied[0]}" + (f" (+{len(applied) - 1})" if len(applied) > 1 else "")
                       if applied else "Settings reloaded: " + msgs[0], t)
        return msgs

    def notice_text(self, now: float, keep_s: float = 4.0) -> str:
        msg, t = self.notice
        return msg if msg and now - t < keep_s else ""

    # ------------------------------------------------------------ output
    def dump(self) -> dict:
        """Effective value + source for each section (written to config.json in the log, for reproducibility)."""
        out: dict[str, Any] = {"files": [self._label(p) for p in self.files if p.exists()], "set": self.sets,
                               "run": self.run, "sections": {}}
        for name, inst in self.cfg.items():
            out["sections"][name] = {
                k: {"value": list(v) if isinstance(v, tuple) else v, "source": self.source.get(f"{name}.{k}", "default")}
                for k, v in self._snap(inst).items()}
        return out


# ---------------------------------------------------------------- TOML output
def _toml(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml(x) for x in v) + "]"
    raise TypeError(type(v))


_FIELD = re.compile(r"^\s+(\w+)\s*:\s*[^=]+?=\s*(.*?)\s*(?:#\s?(.*))?$")


def field_docs(cls: type) -> dict[str, list[str]]:
    """Each field's description from the dataclass source: comment lines above the field + the comment on the same line."""
    docs: dict[str, list[str]] = {}
    pending: list[str] = []
    names = {f.name for f in dataclasses.fields(cls)}
    for line in inspect.getsource(cls).splitlines()[1:]:
        s = line.strip()
        if s.startswith("#"):
            pending.append(s.lstrip("#").strip())
            continue
        m = _FIELD.match(line)
        if m and m.group(1) in names:
            docs[m.group(1)] = pending + ([m.group(3).strip()] if m.group(3) else [])
            pending = []
        elif s and not s.startswith(("@", '"""', "'")):
            pending = []
    return docs


def template() -> str:
    """Every parameter (commented out) + default + its description from the
    code → copy the line you need and remove the # to make an override."""
    out = ["# opbridge settings: every tunable, commented out, with its built-in default.",
           "# Uncomment a line to override it. Files: configs/opbridge.toml (shared), configs/opbridge.local.toml",
           "# (yours, not committed). run.py reloads both while driving. See docs/CONFIG.md.",
           "# Generated by: uv run python -m opbridge.settings template", ""]
    for name, cls in SECTIONS.items():
        out.append(f"# [{name}]  ({cls.__module__}.{cls.__name__})")
        docs = field_docs(cls)
        inst = cls()
        for f in dataclasses.fields(cls):
            for d in docs.get(f.name, []):
                out.append(f"#   # {d}")
            tag = "  # restart" if f"{name}.{f.name}" in RESTART_ONLY else ""
            out.append(f"# {f.name} = {_toml(getattr(inst, f.name))}{tag}")
        out.append("")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description="Inspect and check opbridge settings (configs/opbridge*.toml).")
    ap.add_argument("cmd", choices=["show", "template", "check"])
    ap.add_argument("--all", action="store_true", help="show: every field, not only the changed ones")
    ap.add_argument("--settings", action="append", default=[], metavar="FILE", help="extra settings file (layer 5)")
    ap.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE", help="override (layer 6)")
    a = ap.parse_args()
    if a.cmd == "template":
        print(template())
        return
    try:
        s = Settings(files=[*DEFAULT_FILES, *a.settings], sets=a.set)
    except SettingsError as e:
        sys.exit(f"[settings] {e}")
    if a.cmd == "check":
        n = sum(len(v) for k, v in s.merged.items() if k != "run")
        print(f"[settings] OK: {n} overrides, {len(s.run)} run.py defaults "
              f"from {', '.join(s._label(p) for p in s.files if p.exists()) or 'no files'}"
              + (f" + {len(s.sets)} --set" if s.sets else ""))
        return
    d = s.dump()
    for name, kv in d["sections"].items():
        rows = [(k, v) for k, v in kv.items() if a.all or v["source"] != "default"]
        if rows:
            print(f"[{name}]")
            for k, v in rows:
                print(f"  {k} = {_toml(v['value'])}    # {v['source']}")
    if s.run:
        print("[run]")
        for k, v in s.run.items():
            print(f"  {k} = {_toml(v)}")
    if not a.all and not any(v["source"] != "default" for kv in d["sections"].values() for v in kv.values()) \
            and not s.run:
        print("(all defaults; --all lists every field)")


if __name__ == "__main__":
    main()
