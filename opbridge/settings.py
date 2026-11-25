#!/usr/bin/env python3
"""opbridge 的參數：所有元件設定的單一入口（疊加、嚴格檢查、熱重載、重現）。

每個元件（AEB、脫困、循線……）都有自己的 XxxConfig dataclass，程式碼裡的預設值附著說明與量測紀錄。
這裡把它們集中成一份可以用 TOML 覆寫的設定，疊加順序（後面的蓋前面的）：

  1. 程式碼預設值（各模組的 XxxConfig）
  2. profile 的 opgta6 設定檔裡對應的段（目前只有 [recovery]，configs/default.toml）
  3. configs/opbridge.toml          團隊共用的覆寫（進版控）
  4. configs/opbridge.local.toml    個人覆寫（不進版控）
  5. --settings FILE                額外的一層（A/B：每組參數一個檔）
  6. --set section.key=value        命令列（可重複）
  7. 明確的命令列旗標（--throttle-max、--speed-gains…）：固定，熱重載不會蓋掉

[run] 段是 run.py 命令列旗標的預設值（旗標名稱的 - 換成 _），一樣被命令列覆蓋。

嚴格：未知的段／欄位、型別不符 → 報錯並建議最接近的名稱（打錯字不會安靜地沒作用）。

熱重載：run.py 每秒呼叫 poll()。設定檔改了 → 重新讀、檢查；通過就把「有變的欄位」就地寫進正在用的
設定實例（元件在下一個控制週期就讀到），印出 舊值 -> 新值；讀檔或檢查失敗 → 保留舊值、印錯誤。
只比對檔案裡的值：執行中學到、寫回設定的值（例如轉向辨識的 follow.predict_s）不會被沒改到的檔案蓋掉。
RESTART_ONLY 的欄位與 [run] 只提示要重啟。

  uv run python -m opbridge.settings show                    # 實際值與來源（只列跟程式碼預設值不同的）
  uv run python -m opbridge.settings show --all
  uv run python -m opbridge.settings template > configs/opbridge.local.toml   # 所有參數（註解掉）＋說明
  uv run python -m opbridge.settings check                   # 只驗證設定檔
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
from opbridge.egocar import EgoFinderConfig  # noqa: E402
from opbridge.engage import EngageConfig  # noqa: E402
from opbridge.leadveto import LeadVetoConfig  # noqa: E402
from opbridge.routeodo import CalibConfig  # noqa: E402
from opbridge.steerid import GainAdaptConfig, SteerIdConfig  # noqa: E402
from opbridge.supervisor import SupervisorConfig  # noqa: E402
from opbridge.turnassist import FollowConfig, KeepConfig, TurnConfig  # noqa: E402
from opbridge.wrongway import WrongWayConfig  # noqa: E402

# 段名 → 設定類別（段名就是 TOML 的 [段名]）
SECTIONS: dict[str, type] = {
    "aeb": AebConfig,  # 自己的 AEB（追尾畫面 YOLO）
    "recovery": RecoveryConfig,  # 卡住 → 按住 R3 倒車脫困
    "speed": SpeedTrackConfig,  # 車速追蹤（openpilot 的縱向計畫 → R2／L2）
    "pedals": PedalConfig,  # 加速度 → 扳機的前饋
    "follow": FollowConfig,  # 轉接層自己循 GPS 線
    "turn": TurnConfig,  # 導航轉彎輔助
    "keep": KeepConfig,  # 靠左／靠右（換車道）
    "lead_veto": LeadVetoConfig,  # 沒被 YOLO 確認的近距前車 → openpilot 忽略
    "autopitch": AutoPitchConfig,  # 虛擬相機的追尾鏡頭俯角線上校正
    "wrong_way": WrongWayConfig,  # 逆向偵測（黃線在右邊）
    "steer_id": SteerIdConfig,  # 循線時的轉向延遲／增益辨識
    "gain_adapt": GainAdaptConfig,  # openpilot 接合時的轉向增益校正
    "engage": EngageConfig,  # 按兩下 Create 接手／交還
    "ego_finder": EgoFinderConfig,  # YOLO 量自己的車框（虛擬相機遮擋）
    "route_calib": CalibConfig,
    "supervisor": SupervisorConfig,  # 決策時機：改用循線、等待、放棄、鏡頭 R3 重設  # GPS 路線距離 → 車速尺度校正
}
# 改了要重啟才生效（元件建構時就用掉了）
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
    """檔案裡的值 → 跟程式碼預設值同型別；不合就報錯（bool 不能當數字、數字不能是 NaN）。"""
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
    """'section.key=value' → (section, key, 值)。值照 TOML 解析（4.5、true、[1, 2]、"text"）；解析不了就當字串。"""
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
    """持有每一段的設定實例（元件建構時拿這些實例 → 熱重載就地修改，元件立刻讀到）。"""

    def __init__(self, files=DEFAULT_FILES, sets=(), run_keys=None, log: Callable[[str], None] | None = None) -> None:
        self.files = [Path(f) for f in files]
        self.sets = list(sets)
        self.run_keys = set(run_keys) if run_keys is not None else None
        self.log = log or (lambda s: print(s, flush=True))
        self.cfg: dict[str, Any] = {name: cls() for name, cls in SECTIONS.items()}
        self.baseline = {name: self._snap(inst) for name, inst in self.cfg.items()}
        self.base_src: dict[str, str] = {}  # 「段.欄位」→ 第 2 層（opgta6 設定檔）的來源
        self.pinned: dict[str, str] = {}  # 「段.欄位」→ 為什麼固定（命令列旗標）
        self.source: dict[str, str] = {}  # 「段.欄位」→ 實際值的來源
        self.run: dict[str, Any] = {}  # [run]：命令列旗標的預設值
        self.changes: list[dict] = []  # 執行中套用的熱重載（寫進紀錄）
        self.notice = ("", 0.0)  # 給 HUD：(訊息, time.monotonic())
        self._mtimes = self._stat()
        self.merged = self._load()
        self._apply(self.merged, initial=True)

    # ------------------------------------------------------------ 讀檔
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
        """所有層疊起來並檢查 → {段: {欄位: (值, 來源)}}（"run" 段放命令列旗標預設值）。"""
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

    # ------------------------------------------------------------ 套用
    def _apply(self, merged: dict, initial: bool) -> list[str]:
        """把 merged 寫進設定實例。熱重載時只動「這次檔案裡有變」的欄位；從檔案拿掉的欄位回到預設值。"""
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
                continue  # 檔案裡這個值沒變：保留執行中的值（可能是線上學到的）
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
        """第 2 層：改用別處已經載入的實例（例如 opgta6 設定檔的 cfg.recovery）當這一段的基準，再疊上 opbridge 的層。"""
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
        """命令列旗標決定的值：寫進去，熱重載不再動它。"""
        sec, key = full.split(".", 1)
        setattr(self.cfg[sec], key, value)
        self.pinned[full] = why
        self.source[full] = why

    def configured(self, sec: str, key: str) -> Any:
        """設定檔（或預設）給的值，不含執行中學到的修改：線上學習「重來」時用。"""
        hit = self.merged.get(sec, {}).get(key)
        return copy.deepcopy(hit[0] if hit is not None else self.baseline[sec][key])

    def __getitem__(self, name: str) -> Any:
        return self.cfg[name]

    # ------------------------------------------------------------ 熱重載
    def poll(self, now: float | None = None) -> list[str]:
        """設定檔有改 → 重新載入並套用；回傳訊息（空 = 沒變）。讀檔／檢查失敗 → 保留舊值。"""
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

    # ------------------------------------------------------------ 輸出
    def dump(self) -> dict:
        """每段的實際值＋來源（寫進紀錄的 config.json，可重現）。"""
        out: dict[str, Any] = {"files": [self._label(p) for p in self.files if p.exists()], "set": self.sets,
                               "run": self.run, "sections": {}}
        for name, inst in self.cfg.items():
            out["sections"][name] = {
                k: {"value": list(v) if isinstance(v, tuple) else v, "source": self.source.get(f"{name}.{k}", "default")}
                for k, v in self._snap(inst).items()}
        return out


# ---------------------------------------------------------------- TOML 輸出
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
    """dataclass 原始碼裡每個欄位的說明：欄位上方的註解列＋同一行的註解。"""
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
    """所有參數（註解掉）＋預設值＋程式碼裡的說明 → 複製需要的那一行、拿掉 #，就是一個覆寫。"""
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
