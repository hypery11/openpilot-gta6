"""遊戲畫面上的文字（繁中＋英文）：macOS Vision 文字辨識（tools/ocr_text.swift）的常駐包裝。

GTA6 的互動提示是繁中（「□ 破窗」「△ 複製鑰匙」…），tesseract 沒有中文資料；Vision 內建、離線，
1080p 整張約 30 ms（第一次載入模型較久）。

  from tools.ocr import Ocr
  ocr = Ocr()
  for t in ocr.read(bgr, roi=(0.2, 0.25, 0.8, 0.85)):   # roi：正規化 (x0, y0, x1, y1)
      print(t.text, t.conf, t.box)                       # box：整張畫面的正規化座標、左上原點

  uv run python tools/ocr.py a.jpg b.jpg      # 印出每張讀到的文字
"""

from __future__ import annotations

import os
import select
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tools" / "ocr_text.swift"
BIN = ROOT / "tools" / "bin" / "ocr_text"


@dataclass
class Text:
    text: str
    conf: float
    box: tuple[float, float, float, float]  # 整張畫面的正規化座標 (x0, y0, x1, y1)，左上原點

    @property
    def cx(self) -> float:
        return 0.5 * (self.box[0] + self.box[2])

    @property
    def cy(self) -> float:
        return 0.5 * (self.box[1] + self.box[3])


def ensure_binary() -> Path:
    """沒有編好的執行檔（或 .swift 比較新）就用 swiftc 編一次。"""
    if not BIN.exists() or BIN.stat().st_mtime < SRC.stat().st_mtime:
        BIN.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["swiftc", "-O", str(SRC), "-o", str(BIN)], check=True, capture_output=True)
    return BIN


class Ocr:
    def __init__(self, timeout_s: float = 3.0, cold_timeout_s: float = 40.0) -> None:
        """timeout_s：暖機後每次的上限；cold_timeout_s：剛啟動（Vision 模型載入）的第一次。
        冷啟動有時要 14 s（2026-11-22：另一個大模型佔了 10 GB 記憶體之後）；以前固定 3 s 逾時 → 殺掉重開 → 又是冷啟動，
        永遠讀不到字（get_car 走到車門都說「沒有破窗提示」）。"""
        import json  # noqa: F401  （先確定可用）

        self.timeout_s = timeout_s
        self.cold_timeout_s = cold_timeout_s
        self.tmp = Path(tempfile.mkdtemp(prefix="opgta6_ocr_"))
        self.n = 0
        self.proc: subprocess.Popen | None = None
        self.cold = True
        self._start()
        self.read(np.zeros((64, 64, 3), np.uint8))  # 暖機（載入 Vision 模型）

    def _start(self) -> None:
        self.proc = subprocess.Popen([str(ensure_binary()), "--serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.cold = True

    def close(self) -> None:
        if self.proc is not None:
            try:
                self.proc.stdin.close()
                self.proc.wait(timeout=1.0)
            except Exception:  # noqa: BLE001
                self.proc.kill()
            self.proc = None
        for p in self.tmp.glob("*"):
            p.unlink(missing_ok=True)
        try:
            self.tmp.rmdir()
        except OSError:
            pass

    def __del__(self) -> None:
        self.close()

    def read(self, bgr: np.ndarray, roi: tuple[float, float, float, float] | None = None) -> list[Text]:
        """bgr 的 roi 區域裡讀到的文字（失敗、逾時 → []，並重開辨識程序）。"""
        import json

        import cv2

        h, w = bgr.shape[:2]
        x0, y0, x1, y1 = roi or (0.0, 0.0, 1.0, 1.0)
        c0, r0, c1, r1 = int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)
        crop = bgr[r0:r1, c0:c1]
        self.n += 1
        path = self.tmp / f"f{self.n % 4}.png"  # PNG：JPEG 的壓縮雜訊會讓細字讀錯
        cv2.imwrite(str(path), crop)
        if self.proc is None or self.proc.poll() is not None:
            self._start()
        try:
            self.proc.stdin.write(f"{path}\n")
            self.proc.stdin.flush()
            r, _, _ = select.select([self.proc.stdout], [], [], self.cold_timeout_s if self.cold else self.timeout_s)
            if not r:
                raise TimeoutError
            line = self.proc.stdout.readline()
            arr = json.loads(line)
            self.cold = False
        except (OSError, ValueError, TimeoutError):
            if self.proc is not None:
                self.proc.kill()
            self.proc = None
            return []
        if not isinstance(arr, list):
            return []
        cw, ch = (c1 - c0) / w, (r1 - r0) / h
        out = []
        for o in arr:
            bx = o.get("box") or [0, 0, 0, 0]
            out.append(Text(str(o.get("text", "")), float(o.get("conf", 0.0)),
                            (x0 + bx[0] * cw, y0 + bx[1] * ch, x0 + bx[2] * cw, y0 + bx[3] * ch)))
        return out


def find(texts: list[Text], *keys: str) -> Text | None:
    """第一個包含任一關鍵字的文字。"""
    for t in texts:
        if any(k in t.text for k in keys):
            return t
    return None


if __name__ == "__main__":
    import cv2

    o = Ocr()
    for p in sys.argv[1:]:
        im = cv2.imread(p)
        if im is None:
            print(p, "unreadable")
            continue
        t0 = time.perf_counter()
        ts = o.read(im)
        ms = (time.perf_counter() - t0) * 1000
        print(f"{os.path.basename(p)} ({ms:.0f} ms): " + " | ".join(f"{t.text} @({t.cx:.2f},{t.cy:.2f})" for t in ts))
    o.close()
