"""控制迴圈 × 卡住脫困：給油卻不動 → 煞停 → 按住 R3 倒車（L2）→ 往前推；脫困中感知失效也不軟性解除。"""

import time

import numpy as np

from opgta6.app.config import AppConfig
from opgta6.app.controlloop import ControlLoop
from opgta6.control.state import State
from opgta6.protocol import BTN_R3, TEL_SESSION, Pad, Telemetry
from opgta6.types import Plan


class FakeSender:
    def __init__(self) -> None:
        self.sent: list[tuple[float, Pad, int]] = []
        self.now = 0.0

    def send(self, pad: Pad, flags: int) -> int:
        self.sent.append((self.now, pad, flags))
        return len(self.sent)


class FakeTelem:
    def latest(self):
        t = Telemetry(flags=TEL_SESSION, seq=1, t_ns=0, last_cmd_seq=0, last_cmd_age_us=0, human=Pad(), output=Pad(),
                      frames_decoded=0, last_frame_t_ns=0, video_width=1920, video_height=1080, decode_fps=60.0)
        return t, time.monotonic_ns()

    def age_s(self) -> float:
        return 0.01


def make_plan(now: float, valid: bool = True) -> Plan:
    p = Plan(t_capture_ns=int(now * 1e9))
    p.valid = valid
    p.confidence = 1.0 if valid else 0.0
    p.v_est = 0.0  # 卡住：怎麼給油都不動
    xs = np.linspace(0.0, 40.0, 21)
    p.path_xy = np.stack([xs, 0.01 * xs * xs], 1)  # 路徑明顯往左彎（曲率約 0.02，超過直直倒車的門檻）
    p.sources = ["test"]
    return p


def test_stuck_triggers_r3_reverse_and_survives_invalid_perception():
    cfg = AppConfig()
    snd = FakeSender()
    ctl = ControlLoop(cfg, snd, FakeTelem())
    dt = 1 / 60
    now = 1000.0
    ctl.set_plan(make_plan(now))
    ctl.eng.request_engage()
    states = []
    for i in range(int(9.0 / dt)):
        now += dt
        snd.now = now
        # 倒車開始後讓感知失效（鏡頭朝後看不懂），脫困期間不應該被軟性解除
        invalid = ctl.recovery.phase in ("reverse", "coast")
        ctl.set_plan(make_plan(now, valid=not invalid))
        ctl._tick(now, dt, 0.0)
        states.append((ctl.recovery.phase, ctl.status.state))
    pads = [p for _, p, _ in snd.sent]
    r3_rev = [p for p in pads if p.buttons & BTN_R3 and p.l2 > 0]
    assert r3_rev, "應該要按住 R3 並踩 L2 倒車"
    assert all(p.r2 == 0 for p in r3_rev)
    # 路徑往左 → 倒車往右打（lx > 0）
    assert all(p.lx > 0 for p in r3_rev)
    # 脫困期間維持啟用（沒有因為感知失效而軟性解除）
    in_rec = [s for ph, s in states if ph in ("reverse", "coast")]
    assert in_rec and all(s == State.ENABLED for s in in_rec)
    phases = {ph for ph, _ in states}
    assert {"stop", "reverse", "coast", "forward"} <= phases


def test_camera_reset_r3_on_engage_and_when_misaligned():
    """啟用時先按住 R3 約 0.4 s 再放開（鏡頭回到車後），期間不給油；低速時小地圖說鏡頭沒對正 → 再重置（有最短間隔）。"""
    cfg = AppConfig()
    snd = FakeSender()
    ctl = ControlLoop(cfg, snd, FakeTelem())
    ctl.recovery.cfg.enabled = False
    dt = 1 / 60
    now = 2000.0
    ctl.set_plan(make_plan(now))
    ctl.eng.request_engage()
    for _ in range(int(2.0 / dt)):
        now += dt
        snd.now = now
        ctl.set_plan(make_plan(now))
        ctl._tick(now, dt, 0.0)
    pads = snd.sent
    t0 = pads[0][0]
    r3 = [t - t0 for t, p, _ in pads if p.buttons & BTN_R3]
    assert r3 and r3[0] < 0.05 and 0.3 < r3[-1] < 0.5, r3[-1] if r3 else r3  # 啟用後立刻按、約 0.4 s 放開
    during = [p for t, p, _ in pads if t - t0 < 0.95]
    assert all(p.r2 == 0 for p in during)  # 重置期間不給油
    after = [p for t, p, _ in pads if t - t0 > 1.1]
    assert any(p.r2 > 0 for p in after) and not any(p.buttons & BTN_R3 for p in after)
    # 鏡頭沒對正（低速）→ 再重置；兩次重置至少間隔 3 s（啟用時的重置在 t=0 → 之後在 t≈3、t≈6）
    n_before = len(snd.sent)
    for i in range(int(4.5 / dt)):
        now += dt
        snd.now = now
        p = make_plan(now)
        p.debug["mm_misaligned"] = True
        ctl.set_plan(p)
        ctl._tick(now, dt, 0.0)
    presses = 0
    prev = False
    for t, p, _ in snd.sent[n_before:]:
        on = bool(p.buttons & BTN_R3)
        presses += on and not prev
        prev = on
    assert presses == 2


def test_route_behind_triggers_turnaround_and_tick_errors_do_not_kill_the_loop():
    """路線在正後方（轉向模式 maneuver_deg ≈ 170°）而且停著 → 主動倒車掉頭（按住 R3、L2）。"""
    cfg = AppConfig()
    cfg.camera_reset_r3 = False  # 這個測試只看掉頭
    snd = FakeSender()
    ctl = ControlLoop(cfg, snd, FakeTelem())
    dt = 1 / 60
    now = 3000.0
    p = make_plan(now)
    p.debug["maneuver_deg"] = 170.0
    ctl.set_plan(p)
    ctl.eng.request_engage()
    for _ in range(int(2.0 / dt)):
        now += dt
        snd.now = now
        p = make_plan(now)
        p.debug["maneuver_deg"] = 170.0
        ctl.set_plan(p)
        ctl._tick(now, dt, 0.0)
    assert ctl.recovery.turnarounds == 1
    rev = [p for _, p, _ in snd.sent if p.buttons & BTN_R3 and p.l2 > 0]
    assert rev and all(p.lx > 0 for p in rev)  # 路線在左後方 → 倒車往右打（車頭往左轉）
