#!/usr/bin/env python3
"""用遊戲小地圖上的「導航剩餘距離」當里程表，線上校正光流車速的比例（speed_scale）。

為什麼：光流車速的尺度取決於追尾鏡頭的高度與俯角，而每台車的追尾鏡頭都不一樣。2026-11-20 白天實測一台皮卡：
導航距離算出的真實車速 46.4 km/h，估計值只有約 39.7 → 低估 14%，車子一直比設定速度快。
導航距離（GTA6：「X.XX 公里」或「NNN 公尺」，小地圖左上角）是遊戲自己算的，沿著路線開時，每秒減少的量就是真實車速。

  read_route_distance(bgr) → (公尺, "km"|"m") 或 None（需要 tesseract）
  SpeedScaleCalibrator：每 12 s 一個窗口，比較「導航距離減少量」和「估計車速積分」→ 慢慢修正比例

導航重算路線（距離跳）、OCR 讀錯、沒照路線開（距離沒有穩定減少）的窗口都丟掉。
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from collections import deque
from dataclasses import dataclass

import numpy as np

from opgta6.paths import config_dir

LABEL_BOX = (36, 886, 240, 922)  # 1920x1080 上導航距離文字的位置（小地圖左上角）
STATE = config_dir() / "speed_scale.json"


def _tesseract(img: np.ndarray) -> str:
    import cv2

    fd, path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    try:
        cv2.imwrite(path, img)
        return subprocess.run(["tesseract", path, "-", "--psm", "7", "-c", "tessedit_char_whitelist=0123456789."],
                              capture_output=True, text=True, timeout=3).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""
    finally:
        os.unlink(path)


def ocr_digits(gray: np.ndarray, thr: int = 215, patterns: tuple[str, ...] = (r"\d+(\.\d+)?",)) -> str | None:
    """一行白字（灰階）的開頭數字部分 → 第一個符合 patterns 的 tesseract 結果；讀不到 → None。

    數字範圍：白色（>= thr）欄位，到第一個寬度 >= 6 px 的空白為止（後面是「公里／公尺」）。
    三種前處理各讀一次再多數決（平手取軟門檻）：軟門檻（白天淺色小地圖也行）、灰階反相＋Otsu（夜間最準、
    白天只剩描邊）、對比拉伸。（硬門檻＋最近鄰放大只有 4/11：8、5 常被讀成 3、9。）"""
    import cv2

    # 先用 HUD 字型的模板比對（opbridge/hudocr.py：32/32、< 2 ms）；沒把握才退回 tesseract
    try:
        from opbridge.hudocr import read_number

        r = read_number(gray, thr)
        if r is not None and r[1] >= 0.7 and any(re.fullmatch(p, r[0]) for p in patterns):
            return r[0]
    except (OSError, KeyError, ValueError):
        pass  # 沒有模板檔
    cols = (gray >= thr).sum(axis=0)
    xs = np.where(cols > 0)[0]
    if len(xs) < 5:
        return None
    end, run = None, 0
    for x in range(int(xs[0]), int(xs[-1]) + 1):
        run = run + 1 if cols[x] == 0 else 0
        if run >= 6:
            end = x - run + 1
            break
    if end is None:
        return None
    c8 = gray[:, max(0, int(xs[0]) - 3): end + 2]
    c = c8.astype(np.float32)

    def pad(img: np.ndarray, k: int, b: int) -> np.ndarray:
        return cv2.copyMakeBorder(cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC), b, b, b, b,
                                  cv2.BORDER_CONSTANT, value=255)

    # (1) 軟門檻：只有很亮的（字）變黑，背景與字的深色描邊變白，保留抗鋸齒（白天淺色小地圖也行）
    soft = (255.0 * (1.0 - np.clip((c - (float(thr) - 45.0)) / 80.0, 0.0, 1.0))).astype(np.uint8)
    _, v1 = cv2.threshold(pad(soft, 4, 20), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # (2) 灰階反相＋Otsu（夜間深色背景最準；白天會只剩描邊）
    _, v2 = cv2.threshold(pad(255 - c8, 4, 20), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # (3) 對比拉伸
    lo, hi = np.percentile(c, 5), np.percentile(c, 99.5)
    v3 = pad((255 - np.clip((c - lo) / max(1.0, hi - lo) * 255, 0, 255)).astype(np.uint8), 5, 30)
    outs = []
    for img in (v1, v2, v3):
        out = _tesseract(img)
        if out and any(re.fullmatch(p, out) for p in patterns):
            outs.append(out)
    if not outs:
        return None
    best = max(set(outs), key=lambda o: (outs.count(o), -outs.index(o)))  # 多數決；平手取優先順序在前的
    return best


def read_route_distance(bgr: np.ndarray, thr: int = 215) -> tuple[float, str] | None:
    """小地圖左上角的導航剩餘距離 → (公尺, 單位)。"""
    import cv2

    if bgr.shape[:2] != (1080, 1920):
        bgr = cv2.resize(bgr, (1920, 1080), interpolation=cv2.INTER_AREA)
    x0, y0, x1, y1 = LABEL_BOX
    out = ocr_digits(cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), thr, (r"\d+\.\d{2}", r"\d{1,3}"))
    if out is None:
        return None
    if re.fullmatch(r"\d+\.\d{2}", out):
        return float(out) * 1000.0, "km"
    if re.fullmatch(r"\d{1,3}", out):
        return float(out), "m"
    return None


@dataclass
class CalibConfig:
    window_s: float = 12.0  # 一個窗口多久
    min_samples: int = 12  # 窗口內至少幾筆導航距離
    min_est_m: float = 60.0  # 估計走了至少這麼遠才算（km 顯示 10 m 一格 → 60 m 以上誤差 < 17%）
    max_resid_m: float = 12.0  # 線性回歸殘差（距離跳 = 導航重算）
    # 單一窗口的「真實／估計」比值合理範圍。2026-11-20：接近目的地時導航距離減得比實際行駛慢（路線要繞到標記點），
    # 量到 0.64 → 比例從 1.0 掉到 0.85、而且存檔 → 之後每趟都低估車速 15%。收窄，並且終點前不學
    ratio_range: tuple[float, float] = (0.8, 1.25)
    min_dist_m: float = 150.0  # 窗口內導航距離低於這個（快到目的地）→ 不學
    gain: float = 0.35  # 每個窗口往比值移動多少（對數空間）
    scale_range: tuple[float, float] = (0.7, 1.6)
    jump_m: float = 60.0  # 單筆讀數離預期超過這麼多 → 當作讀錯


class SpeedScaleCalibrator:
    def __init__(self, scale: float = 1.0, cfg: CalibConfig | None = None) -> None:
        self.cfg = cfg or CalibConfig()
        self.scale = scale
        self.gt: deque[tuple[float, float, float]] = deque()  # (時間, 導航距離, 當時的估計里程)
        self.est_total = 0.0  # 估計車速的積分（一直累加；窗口取頭尾相減）
        self.t0: float | None = None
        self._last: tuple[float, float] | None = None  # 上一筆估計車速（積分用）
        self.updates = 0
        self.outliers = 0
        self.last_info = ""

    def reset_window(self, t: float) -> None:
        self.gt.clear()
        self.t0 = t

    def add_est(self, t: float, v: float) -> None:
        """估計車速（已乘上目前的 scale）→ 積分成估計距離。"""
        if self._last is not None and 0 < t - self._last[0] < 0.5:
            self.est_total += 0.5 * (self._last[1] + max(0.0, v)) * (t - self._last[0])
        self._last = (t, max(0.0, v))
        if self.t0 is None:
            self.t0 = t

    def add_gt(self, t: float, dist_m: float) -> float | None:
        """一筆導航距離。窗口滿了就評估；有更新時回傳新的 scale。"""
        c = self.cfg
        if self.t0 is None:
            self.t0 = t
        if self.gt:
            tp, dp, ep = self.gt[-1]
            pred = dp - (self.est_total - ep)  # 上一筆減掉之後估計開了多遠
            if abs(dist_m - pred) > c.jump_m + 0.3 * (self.est_total - ep):
                # OCR 偶爾讀錯（約一成：5→9、小數點掉了）→ 只丟這一筆；連續 3 筆都對不上才是導航重算 → 窗口重來
                self.outliers += 1
                if self.outliers < 3:
                    return None
                self.reset_window(t)
        self.outliers = 0
        self.gt.append((t, dist_m, self.est_total))
        if t - self.t0 < c.window_s:
            return None
        out = self._evaluate()
        self.reset_window(t)
        return out

    def _evaluate(self) -> float | None:
        c = self.cfg
        a = np.array(self.gt) if self.gt else np.zeros((0, 3))
        est_m = float(a[-1, 2] - a[0, 2]) if len(a) else 0.0  # 同一段時間的估計里程
        if len(a) < c.min_samples or est_m < c.min_est_m:
            self.last_info = f"skip (n={len(a)}, est {est_m:.0f} m)"
            return None
        if float(a[:, 1].min()) < c.min_dist_m:
            self.last_info = f"skip (near the destination: {float(a[:, 1].min()):.0f} m)"
            return None
        coef = np.polyfit(a[:, 0], a[:, 1], 1)
        resid = float(np.std(a[:, 1] - np.polyval(coef, a[:, 0])))
        span = float(a[-1, 0] - a[0, 0])
        gt_m = -coef[0] * span
        if resid > c.max_resid_m or gt_m <= 0:
            self.last_info = f"skip (resid {resid:.0f} m, gt {gt_m:.0f} m)"
            return None
        ratio = gt_m / max(1e-3, est_m)
        if not c.ratio_range[0] <= ratio <= c.ratio_range[1]:
            self.last_info = f"skip (ratio {ratio:.2f})"
            return None
        new = float(np.clip(self.scale * ratio ** c.gain, *c.scale_range))
        self.last_info = f"gt {gt_m:.0f} m vs est {est_m:.0f} m (ratio {ratio:.2f})"
        self.scale = new
        self.updates += 1
        return new


def _read_state() -> dict:
    try:
        d = json.loads(STATE.read_text())
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def load_scale(default: float = 1.0, profile: str = "gta-vcam") -> float:
    """這個 profile 上一趟學到的比例。每個 profile 分開存：模擬器和 GTA 的光流尺度不同，共用一個值會互相污染
    （2026-11-21：模擬器回歸測試讀到 GTA 學的 0.966，車速估計低了 6%）。舊格式 {"scale": x} 是在 GTA 學的。"""
    d = _read_state()
    v = d.get(profile)
    if v is None and profile == "gta-vcam":
        v = d.get("scale")
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    return v if 0.5 < v < 2.0 else default


def save_scale(scale: float, profile: str = "gta-vcam") -> None:
    try:
        d = _read_state()
        if "scale" in d and "gta-vcam" not in d:
            d["gta-vcam"] = d["scale"]
        d.pop("scale", None)
        d[profile] = round(scale, 4)
        STATE.parent.mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps(d))
    except OSError:
        pass
