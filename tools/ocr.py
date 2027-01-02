"""Text on the game screen (Traditional Chinese + English): a long-running wrapper around macOS Vision text recognition (tools/ocr_text.swift).

GTA6's interaction prompts are in Traditional Chinese ("□ break window", "△ copy key"…), and tesseract has no Chinese data; Vision is built in and offline,
about 30 ms for a full 1080p frame (the first load of the model takes longer).

  from tools.ocr import Ocr
  ocr = Ocr()
  for t in ocr.read(bgr, roi=(0.2, 0.25, 0.8, 0.85)):   # roi: normalized (x0, y0, x1, y1)
      print(t.text, t.conf, t.box)                       # box: normalized full-frame coordinates, top-left origin

  uv run python tools/ocr.py a.jpg b.jpg      # print the text read from each image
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
    box: tuple[float, float, float, float]  # normalized full-frame coordinates (x0, y0, x1, y1), top-left origin

    @property
    def cx(self) -> float:
        return 0.5 * (self.box[0] + self.box[2])

    @property
    def cy(self) -> float:
        return 0.5 * (self.box[1] + self.box[3])


def ensure_binary() -> Path:
    """Build the binary with swiftc once if there is none (or the .swift is newer)."""
    if not BIN.exists() or BIN.stat().st_mtime < SRC.stat().st_mtime:
        BIN.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["swiftc", "-O", str(SRC), "-o", str(BIN)], check=True, capture_output=True)
    return BIN


def _warm_up_picture() -> np.ndarray:
    import cv2

    img = np.zeros((120, 480, 3), np.uint8)
    cv2.putText(img, "MAP 123", (30, 85), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (255, 255, 255), 6, cv2.LINE_AA)
    return img


class Ocr:
    def __init__(self, timeout_s: float = 3.0, cold_timeout_s: float = 40.0) -> None:
        """timeout_s: limit per call after warm-up; cold_timeout_s: the first call right after start (Vision model loading).
        A cold start sometimes takes 14 s (2026-11-22: after another large model took 10 GB of memory); a fixed 3 s timeout used to → kill and restart → cold start again,
        so no text was ever read (get_car walked up to the car door and kept saying "no break-window prompt")."""
        import json  # noqa: F401  (make sure it is available first)

        self.timeout_s = timeout_s
        self.cold_timeout_s = cold_timeout_s
        self.tmp = Path(tempfile.mkdtemp(prefix="opgta6_ocr_"))
        self.n = 0
        self.proc: subprocess.Popen | None = None
        self.cold = True
        # 2027-01-02: after 17 days without a restart macOS could not load the current model any more (neural engine; its own photo analysis
        # failed the same way): 15 s for the first picture, then an error for every other one. The older model still worked, and it reads
        # the game's menus as well (94 of 99 stored map pictures, the current one 164 of 174).
        self.revision2 = os.environ.get("OPGTA6_OCR_REVISION") == "2"
        self._start()
        for _ in range(2):  # load the Vision model; two pictures: the broken one still read the first
            self.read(_warm_up_picture())

    def _start(self) -> None:
        self.proc = subprocess.Popen([str(ensure_binary()), "--serve", *(["--revision2"] if self.revision2 else [])], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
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
        """Text read in the roi region of bgr (failure or timeout → [], and the recognizer process is restarted)."""
        import json

        import cv2

        h, w = bgr.shape[:2]
        x0, y0, x1, y1 = roi or (0.0, 0.0, 1.0, 1.0)
        c0, r0, c1, r1 = int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)
        crop = bgr[r0:r1, c0:c1]
        self.n += 1
        path = self.tmp / f"f{self.n % 4}.png"  # PNG: JPEG compression noise causes misreads of thin text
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
            # Only text proves that the recognizer is loaded. 2026-12-20: warmed up with a black picture, the first real one took
            # more than 3 s -> killed -> cold again, and a crop without text ended "cold" each time: nothing was read for good
            self.cold = self.cold and not (isinstance(arr, list) and arr)
        except (OSError, ValueError, TimeoutError):
            if self.proc is not None:
                self.proc.kill()
            self.proc = None
            return []
        if not isinstance(arr, list):  # {"error": ...}: not the same as "no text there"
            if self.revision2:
                return []
            print(f"[ocr] {arr.get('error')} -> older recognition model from here on", file=sys.stderr, flush=True)
            self.revision2 = True
            self.proc.kill()
            self._start()
            return self.read(bgr, roi)
        cw, ch = (c1 - c0) / w, (r1 - r0) / h
        out = []
        for o in arr:
            bx = o.get("box") or [0, 0, 0, 0]
            out.append(Text(str(o.get("text", "")), float(o.get("conf", 0.0)),
                            (x0 + bx[0] * cw, y0 + bx[1] * ch, x0 + bx[2] * cw, y0 + bx[3] * ch)))
        return out


def find(texts: list[Text], *keys: str) -> Text | None:
    """First text that contains any of the keywords."""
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
