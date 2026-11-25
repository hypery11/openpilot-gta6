"""校準用探測：方向盤擺正、輕踩油門直線開一小段再煞停，錄下每張「新內容」原始影格＋送出的指令。

  uv run python tools/probe_drive.py --throttle 0.3 --drive-s 4
前提：rpbridge 在跑、車停在筆直的路上、前方約 50 m 淨空。
接在 Mac 上的手把一動（bridge 回報人類接管）就立刻中止、交還控制。
開始前會先輕推右搖桿，把閒置時的電影視角叫回來（自動駕駛不按任何按鈕）。

輸出 logs/probe_YYYYmmdd_HHMMSS/：
  frames.nv12   新內容影格（NV12、緊密排列、依序串接）
  frames.jsonl  每張：idx、seq、t_capture_ns、t_source_ns
  cmds.jsonl    每個控制 tick：t_ns、phase、steer、throttle、brake、override
  meta.json     解析度、參數、各階段時間
離線分析：uv run python tools/probe_analyze.py logs/probe_…
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from opgta6.ipc.shm import FrameRingReader  # noqa: E402
from opgta6.ipc.udp import CommandSender, TelemetryReceiver  # noqa: E402
from opgta6.protocol import CMD_AUTOPILOT, FMT_NV12, SHM_DEFAULT_NAME, Pad, stick_from_float, trigger_from_float  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class FrameDump(threading.Thread):
    """背景執行緒：把每張新內容影格附加寫進 frames.nv12。"""

    def __init__(self, reader: FrameRingReader, out: Path) -> None:
        super().__init__(name="probe-dump", daemon=True)
        self.reader = reader
        self.out = out
        self.stop_evt = threading.Event()
        self.n = 0
        self.wh: tuple[int, int] | None = None
        self.last_src = None

    def run(self) -> None:
        with open(self.out / "frames.nv12", "wb") as fb, open(self.out / "frames.jsonl", "w") as fj:
            while not self.stop_evt.is_set():
                f = self.reader.wait(timeout_s=0.05)
                if f is None or f.fmt != FMT_NV12:
                    continue
                src = f.t_source_ns or f.t_capture_ns
                if src == self.last_src:
                    continue  # 重複內容（30 fps 遊戲以 60 fps 串流）
                self.last_src = src
                if self.wh is None:
                    self.wh = (f.width, f.height)
                elif self.wh != (f.width, f.height):
                    continue  # 串流中途換解析度：只保留第一種
                fb.write(f.data.tobytes())
                fj.write(json.dumps({"idx": self.n, "seq": f.seq, "t_capture_ns": f.t_capture_ns, "t_source_ns": src}) + "\n")
                self.n += 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shm", default=SHM_DEFAULT_NAME)
    ap.add_argument("--throttle", type=float, default=0.3)
    ap.add_argument("--drive-s", type=float, default=4.0)
    ap.add_argument("--coast-s", type=float, default=1.0)
    ap.add_argument("--brake", type=float, default=0.5)
    ap.add_argument("--brake-s", type=float, default=1.5)
    ap.add_argument("--steer", type=float, default=0.0, help="固定方向盤（-1 左 … +1 右）；預設擺正")
    ap.add_argument("--no-wake", action="store_true", help="不先推右搖桿叫回鏡頭")
    args = ap.parse_args()

    out = ROOT / "logs" / time.strftime("probe_%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=False)
    rd = FrameRingReader(args.shm)
    if not rd.open(wait_s=3.0):
        sys.exit("沒有影格：rpbridge 有在跑嗎？")
    tx = CommandSender(claim="probe_drive")
    tr = TelemetryReceiver(takeover=True).start()

    def send(pad: Pad) -> None:
        tx.send(pad, CMD_AUTOPILOT)

    def hold(pad: Pad, seconds: float, phase: str, log, t_abort: list) -> bool:
        t_end = time.monotonic() + seconds
        while time.monotonic() < t_end:
            tel, _ = tr.latest()
            ov = bool(tel and tel.override)
            if ov and phase not in ("wake", "settle"):
                t_abort.append(phase)
                return False
            send(pad)
            if log is not None:
                log.write(json.dumps({"t_ns": time.monotonic_ns(), "phase": phase, "lx": pad.lx, "r2": pad.r2,
                                      "l2": pad.l2, "override": ov}) + "\n")
            time.sleep(1 / 60)
        return True

    abort: list = []
    phases: dict[str, float] = {}
    with open(out / "cmds.jsonl", "w") as log:
        if not args.no_wake:
            # 電影視角 → 任何輸入都會回到一般鏡頭；右搖桿來回推一下，鏡頭方向大致不變
            hold(Pad(rx=stick_from_float(0.5)), 0.15, "wake", log, abort)
            hold(Pad(rx=stick_from_float(-0.5)), 0.15, "wake", log, abort)
            hold(Pad(), 1.0, "settle", log, abort)
        dump = FrameDump(rd, out)
        dump.start()
        steer = stick_from_float(args.steer)
        plan = [
            ("idle", Pad(lx=steer), 1.0),
            ("drive", Pad(lx=steer, r2=trigger_from_float(args.throttle)), args.drive_s),
            ("coast", Pad(lx=steer), args.coast_s),
            ("brake", Pad(lx=steer, l2=trigger_from_float(args.brake)), args.brake_s),
            ("stop", Pad(), 1.0),
        ]
        for name, pad, sec in plan:
            phases[name] = time.monotonic_ns()
            if not hold(pad, sec, name, log, abort):
                print(f"人類接管（{abort[0]} 階段）→ 中止，交還控制")
                break
    # 停止送指令：bridge 100 ms 後 watchdog 回到人類／中立
    time.sleep(0.3)
    dump.stop_evt.set()
    dump.join(timeout=3.0)
    meta = {
        "width": dump.wh[0] if dump.wh else 0, "height": dump.wh[1] if dump.wh else 0, "frames": dump.n,
        "args": vars(args), "phases_ns": phases, "aborted": abort[0] if abort else None,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    tr.stop()
    rd.close()
    print(f"錄了 {dump.n} 張新內容影格 → {out}")


if __name__ == "__main__":
    main()
