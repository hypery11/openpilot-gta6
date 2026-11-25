"""行車記錄：原始影格影片＋每張影格的時間戳記＋每個控制 tick 的 JSONL。

輸出到 logs/drive_YYYYmmdd_HHMMSS/：
  frames.mkv        原始畫面（感知頻率；Matroska：程式被硬砍也讀得出已寫入的部分）
  frames.jsonl      每張影格：seq、t_capture_ns、寫入時間
  control.jsonl     每個控制 tick：狀態、操作量、遙測
  plan.jsonl        每張影格的感知結果摘要
這些資料就是 sysid 與之後行為複製訓練的原料。只在自己電腦上用，不要公開散布遊戲畫面資料集。
"""

from __future__ import annotations

import json
import os
import queue
import threading
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path

import cv2
import numpy as np

from ..protocol import Pad, Telemetry


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.round(3).tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if is_dataclass(o):
        return asdict(o)
    if hasattr(o, "value"):
        return o.value
    return str(o)


class Recorder:
    def __init__(self, root: str | Path, fourcc: str = "avc1", record_video: bool = True) -> None:
        # 同一秒啟動多個行程（例如平行評估）時不能共用資料夾 → 名稱加上 PID
        self.dir = Path(root) / (time.strftime("drive_%Y%m%d_%H%M%S") + f"_{os.getpid()}")
        self.dir.mkdir(parents=True, exist_ok=False)
        self.fourcc = fourcc
        self.record_video = record_video
        self._writer: cv2.VideoWriter | None = None
        self._q: queue.Queue = queue.Queue(maxsize=240)
        self._files = {n: open(self.dir / f"{n}.jsonl", "w") for n in ("frames", "control", "plan")}
        self._stop = threading.Event()
        self.dropped = 0
        self._thread = threading.Thread(target=self._run, name="recorder", daemon=True)
        self._thread.start()

    # ---- 生產者（任何執行緒） ----
    def log_frame(self, frame_bgr: np.ndarray, seq: int, t_capture_ns: int) -> None:
        self._put(("frame", frame_bgr, {"seq": seq, "t_capture_ns": t_capture_ns, "t_log_ns": time.monotonic_ns()}))

    def log_plan(self, plan_summary: dict) -> None:
        self._put(("plan", None, plan_summary))

    def log_control(self, now: float, seq: int, st, pad: Pad, flags: int, telem: Telemetry | None) -> None:
        rec = {
            "t": now, "seq": seq, "state": st.state.value, "steer": st.steer, "throttle": st.throttle,
            "brake": st.brake, "v_est": st.v_est, "v_target": st.v_target, "lat_mode": st.lat_mode,
            "k_target": st.k_target, "k_cmd": st.k_cmd, "frame_age_ms": st.frame_age_ms, "flags": flags,
            "pad": asdict(pad),
        }
        if telem is not None:
            rec["telem"] = {"flags": telem.flags, "human": asdict(telem.human), "output": asdict(telem.output),
                            "last_cmd_age_us": telem.last_cmd_age_us}
        self._put(("control", None, rec))

    def _put(self, item) -> None:
        try:
            self._q.put_nowait(item)
        except queue.Full:
            self.dropped += 1

    # ---- 消費者 ----
    def _run(self) -> None:
        while not self._stop.is_set() or not self._q.empty():
            try:
                kind, img, rec = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            if kind == "frame":
                if self.record_video:
                    self._write_video(img)
                self._files["frames"].write(json.dumps(rec) + "\n")
            else:
                self._files[kind].write(json.dumps(rec, default=_jsonable, ensure_ascii=False) + "\n")

    def _write_video(self, img: np.ndarray) -> None:
        if self._writer is None:
            h, w = img.shape[:2]
            path = str(self.dir / "frames.mkv")  # mp4 要收尾才寫索引，被硬砍就整檔讀不出來；mkv 沒這個問題
            for cc in (self.fourcc, "mp4v"):
                wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*cc), 20.0, (w, h))
                if wr.isOpened():
                    self._writer = wr
                    break
            if self._writer is None:
                self.record_video = False
                return
        self._writer.write(img)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5.0)
        if self._writer is not None:
            self._writer.release()
        for f in self._files.values():
            f.close()
