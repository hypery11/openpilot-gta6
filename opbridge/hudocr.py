#!/usr/bin/env python3
"""GTA6 HUD 數字的模板比對 OCR（導航剩餘距離「5.97 公里」、轉彎指示「51 公尺」）。

tesseract 對這個字型的 5 常讀錯（51 → 1、56 → 96、5.97 → 9.97），而且一次要 70–120 ms。遊戲 HUD 字型固定，
所以直接比對模板：只取很亮的字（白色填色）→ 欄投影切字 → 小方塊 = 小數點、其餘縮成固定大小和 0–9 的平均模板
做相關比對 → 比不上任何數字（例如「公」）就停。一次 < 2 ms。

模板：opbridge/hud_digits.npz，由 tests/data/hud_digits/ 標好的裁切建立：
  uv run python -m opbridge.hudocr build      # 重建模板＋留一法評估
  uv run python -m opbridge.hudocr eval       # 只評估
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = Path(__file__).resolve().parent / "hud_digits.npz"
DATA = ROOT / "tests/data/hud_digits"
GH, GW = 24, 22  # 正規化後的字大小（最寬的數字 0、4 寬高比約 0.78；中文字 ≥ 1.0 → 放不下 = 不是數字）
MIN_SCORE = 0.55  # 和最像的數字模板的相關係數低於這個 → 不是數字（停）
LONGER_MIN_SCORE = 0.7  # 兩個門檻讀出「1」和「124」：長的那個每個字都至少這麼像才採用
_templates: dict[str, np.ndarray] | None = None


def _ink(gray: np.ndarray, thr: int) -> np.ndarray:
    return gray >= thr


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    cols = mask.any(axis=0)
    runs, x = [], 0
    n = len(cols)
    while x < n:
        if cols[x]:
            x0 = x
            while x < n and cols[x]:
                x += 1
            runs.append((x0, x))
        else:
            x += 1
    # 間隔只有 1 px 的兩段併成一個字（模糊的白天畫面裡 6、0 的白色填色中間會斷）；數字間距本來就有 2–3 px
    merged: list[tuple[int, int]] = []
    for r in runs:
        if merged and r[0] - merged[-1][1] <= 1:
            merged[-1] = (merged[-1][0], r[1])
        else:
            merged.append(r)
    return merged


def _norm(sub: np.ndarray) -> np.ndarray | None:
    """一個字的 mask（已裁到上下邊界）→ GH×GW 浮點圖（等比縮到高度 GH，左右置中補零）；太寬 → None。"""
    import cv2

    h, w = sub.shape
    if h < 4:
        return None
    nw = max(1, int(round(w * GH / h)))
    if nw > GW:
        return None
    g = cv2.resize(sub.astype(np.float32), (nw, GH), interpolation=cv2.INTER_AREA)
    out = np.zeros((GH, GW), np.float32)
    x0 = (GW - nw) // 2
    out[:, x0:x0 + nw] = g
    return out


def glyphs(gray: np.ndarray, thr: int = 200) -> list[tuple[str, np.ndarray | None, tuple[int, int, int, int]]]:
    """→ [(種類, 正規化圖, 框)]：種類 "dot"（小數點）、"glyph"（候選數字）、"wide"（太寬：中文字或黏在一起的數字）。"""
    mask = _ink(gray, thr)
    runs = _runs(mask)
    if not runs:
        return []
    boxes = []
    for x0, x1 in runs:
        rows = np.where(mask[:, x0:x1].any(axis=1))[0]
        boxes.append((x0, int(rows[0]), x1, int(rows[-1]) + 1))
    hd = max(b[3] - b[1] for b in boxes[:4])  # 數字高度（前幾個字裡最高的）
    base = max(b[3] for b in boxes[:4])
    out = []
    for x0, y0, x1, y1 in boxes:
        h, w = y1 - y0, x1 - x0
        if h < 0.4 * hd and y1 >= base - 0.25 * hd and w < 0.5 * hd:
            out.append(("dot", None, (x0, y0, x1, y1)))
            continue
        if h < 0.6 * hd:
            out.append(("small", None, (x0, y0, x1, y1)))
            continue
        g = _norm(mask[y0:y1, x0:x1])
        out.append(("glyph" if g is not None else "wide", g, (x0, y0, x1, y1)))
    return out


def _score(g: np.ndarray, t: np.ndarray) -> float:
    a, b = g - g.mean(), t - t.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 0 else 0.0


def load_templates() -> dict[str, np.ndarray]:
    global _templates
    if _templates is None:
        z = np.load(TEMPLATES)
        _templates = {k: z[k] for k in z.files}
    return _templates


def _read_once(gray: np.ndarray, thr: int, tp: dict[str, np.ndarray]) -> tuple[str, float] | None:
    s, worst, prev_x1, gaps = "", 1.0, None, []
    for kind, g, box in glyphs(gray, thr):
        if kind == "dot":
            if s and "." not in s:
                s += "."
                prev_x1 = None
                continue
            break
        if kind != "glyph":
            break
        best, digit = max((_score(g, t), d) for d, t in tp.items())
        if best < MIN_SCORE:
            break
        if prev_x1 is not None:
            gap = box[0] - prev_x1
            # 小數點太暗沒被切出來：兩個數字之間的距離明顯比一般字距大 → 中間是小數點
            if "." not in s and gap >= 5 and (not gaps or gap >= 1.8 * float(np.median(gaps))):
                s += "."
            else:
                gaps.append(gap)
        s += digit
        worst = min(worst, best)
        prev_x1 = box[2]
    s = s.rstrip(".")
    return (s, worst) if s else None


def read_number(gray: np.ndarray, thr: int = 200, templates: dict[str, np.ndarray] | None = None) -> tuple[str, float] | None:
    """一行白字的開頭數字 → (字串, 最低的比對分數)；開頭不是數字 → None。門檻 thr 和 thr − 20 各讀一次，取比較有把握的。"""
    tp = templates or load_templates()
    cands = [r for r in (_read_once(gray, thr, tp), _read_once(gray, thr - 20, tp)) if r is not None]
    if not cands:
        return None
    # 低門檻時相鄰的字會黏成一個太寬的字 → 只讀到前面幾位（實測：「124 公尺」在 180 讀成「1」、分數 0.99 反而比較高）。
    # 一個結果是另一個的開頭、而長的那個每個字都比得夠像 → 用長的；否則取比較有把握的
    best = max(cands, key=lambda r: (round(r[1], 2), len(r[0])))
    for r in cands:
        if r is not best and len(r[0]) > len(best[0]) and r[0].startswith(best[0]) and r[1] >= LONGER_MIN_SCORE:
            best = r
    return best


# ---------------- 建模板／評估 ----------------
def _samples() -> list[tuple[str, str, np.ndarray]]:
    import cv2

    out = []
    for p in sorted(DATA.glob("*.png")):
        kind, label, _ = p.stem.split("_")
        out.append((kind, label, cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)))
    return out


def _thr(kind: str) -> int:
    return 200 if kind == "turn" else 215


def _collect(samples) -> dict[str, list[np.ndarray]]:
    per: dict[str, list[np.ndarray]] = {}
    for kind, label, gray in samples:
        gl = [x for x in glyphs(gray, _thr(kind))]
        chars = [c for c in label]
        i = 0
        for c in chars:
            if i >= len(gl):
                break
            k, g, _ = gl[i]
            if c == ".":
                if k != "dot":
                    break
            else:
                if k != "glyph":
                    break
                per.setdefault(c, []).append(g)
            i += 1
    return per


def build(samples=None) -> dict[str, np.ndarray]:
    per = _collect(samples or _samples())
    return {d: np.mean(v, axis=0).astype(np.float32) for d, v in sorted(per.items())}


def evaluate(verbose: bool = True) -> tuple[int, int]:
    """留一法：每個樣本用「其他樣本」建的模板讀。"""
    samples = _samples()
    ok = 0
    for i, (kind, label, gray) in enumerate(samples):
        tp = build(samples[:i] + samples[i + 1:])
        r = read_number(gray, _thr(kind), tp)
        good = r is not None and r[0] == label
        ok += good
        if verbose and not good:
            print(f"  WRONG {kind} {label} -> {r}")
    if verbose:
        print(f"leave-one-out: {ok}/{len(samples)}")
    return ok, len(samples)


def main(argv: list[str]) -> None:
    cmd = argv[0] if argv else "eval"
    if cmd == "build":
        tp = build()
        np.savez_compressed(TEMPLATES, **tp)
        print(f"templates for digits {sorted(tp)} -> {TEMPLATES.relative_to(ROOT)}")
        evaluate()
    else:
        evaluate()


if __name__ == "__main__":
    main(sys.argv[1:])
