#!/usr/bin/env python3
"""Template-matching OCR for GTA6 HUD digits (remaining route distance "5.97 km", turn distance "51 m"; the zh-TW UI
shows the units as "公里"/"公尺").

tesseract often misreads this font's 5 (51 → 1, 56 → 96, 5.97 → 9.97) and takes 70–120 ms per call. The HUD font is fixed,
so we match templates directly: keep only very bright pixels (white fill) → split characters by column projection → a
small blob = decimal point, everything else is resized to a fixed size and correlated with mean templates of 0–9 → stop
at the first character that matches no digit (e.g. the unit's first character). < 2 ms per call.

Templates: opbridge/hud_digits.npz, built from the labelled crops in tests/data/hud_digits/:
  uv run python -m opbridge.hudocr build      # rebuild templates + leave-one-out evaluation
  uv run python -m opbridge.hudocr eval       # evaluate only
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = Path(__file__).resolve().parent / "hud_digits.npz"
DATA = ROOT / "tests/data/hud_digits"
# normalized glyph size (widest digits 0 and 4 have aspect ≈ 0.78; CJK characters ≥ 1.0 → don't fit = not a digit)
GH, GW = 24, 22
MIN_SCORE = 0.55  # correlation with the best digit template below this → not a digit (stop)
# the two thresholds read "1" and "124": take the longer one only if every character matches at least this well
LONGER_MIN_SCORE = 0.7
# Ink that is no digit closer than this to the last character read = the number is cut off (None), not ended. Digits are 3-5 px
# apart, the unit ("公尺") 9-10 px after the number. 2026-12-22: blurred frames read "885 公尺" as 8 (digits 2 and 3 merged into
# one too-wide glyph) and "111" as 11 (the last 1 split in two); the prefix came back with a high score, so the remaining
# distance jumped 885 -> 8 -> 881 -> 87 (no GPS speed for 12 s, D128) and the turn distance 111 -> 11 (early turn braking, D125).
END_GAP_PX: int | None = 7
# read_number's answer for a cut-off number: unreadable, and no other reader (tesseract) should guess it either. Only when every
# threshold that read something saw the cut: if one of them reads the whole number, that one is taken. Replayed on 8 drives
# (route speed from the remaining distance, 4 Hz): route speed available 56.0 -> 59.2 % of the time, off the speed estimate by
# > 5 m/s 5.8 -> 2.5 % (D127: median error 7.5 -> 1.6 m/s). CUT on either threshold: 56.9 % / 2.7 % and two labelled samples
# lost; tesseract for cut numbers: 58.3 % / 3.2 %.
CUT = ("", 1.0)
_templates: dict[str, np.ndarray] | None = None


def _ink(gray: np.ndarray, thr: int, clean_edges: bool = False) -> np.ndarray:
    """White fill pixels. clean_edges: drop bright blobs that touch the crop's top, bottom or left edge.
    2026-12-25 (D341/D332 arrivals missed): on the light daytime minimap the top row of the label box often holds bright map
    (road, minimap edge), and a "$" icon pokes in at the left. With column projection one bright row joins every column into
    one too-wide glyph, and a blob before the digits ends the read, so the label went unread for whole drives (D341: 1 %).
    The digits never touch these edges. Route-distance label only (routeodo.read_route_distance).
    The white fill of the daytime digits is 1-2 px wide and breaks at the threshold (the slant of a 7, the middle of a 3): a 2x2
    closing joins 1 px gaps first (2026-12-25, 6 recordings: read 85.5 -> 86.7 %, wrong 0 -> 0; templates built the same way)."""
    m = gray >= thr
    if not clean_edges:
        return m
    import cv2

    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8)).astype(bool)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    h = m.shape[0]
    drop = [k for k in range(1, n) if st[k, 1] == 0 or st[k, 1] + st[k, 3] >= h or st[k, 0] == 0]
    if drop:
        m &= ~np.isin(lab, drop)
    return m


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
    # merge two runs only 1 px apart into one character (in blurry daytime frames the
    # white fill of 6 and 0 breaks in the middle); digits are normally 2–3 px apart
    merged: list[tuple[int, int]] = []
    for r in runs:
        if merged and r[0] - merged[-1][1] <= 1:
            merged[-1] = (merged[-1][0], r[1])
        else:
            merged.append(r)
    return merged


def _norm(sub: np.ndarray) -> np.ndarray | None:
    """Mask of one character (already cropped to its top/bottom) → GH×GW
    float image (scaled to height GH, centred, zero-padded); too wide → None."""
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


def glyphs(gray: np.ndarray, thr: int = 200, clean_edges: bool = False) -> list[tuple[str, np.ndarray | None, tuple[int, int, int, int]]]:
    """→ [(kind, normalized image, box)]: kind "dot" (decimal point), "glyph"
    (candidate digit), "wide" (too wide: a CJK character or merged digits)."""
    mask = _ink(gray, thr, clean_edges)
    runs = _runs(mask)
    if not runs:
        return []
    boxes = []
    for x0, x1 in runs:
        rows = np.where(mask[:, x0:x1].any(axis=1))[0]
        boxes.append((x0, int(rows[0]), x1, int(rows[-1]) + 1))
    hd = max(b[3] - b[1] for b in boxes[:4])  # digit height (tallest of the first few characters)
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


def _speck(kind: str, box: tuple[int, int, int, int]) -> bool:
    """clean_edges (route label): a speck of at most 2x3 px is JPEG noise, not part of a cut-off digit (2026-12-25: a 2 px speck
    3 px after "65" made it CUT on the daytime minimap)."""
    return kind == "small" and box[2] - box[0] <= 2 and box[3] - box[1] <= 3


def _read_once(gray: np.ndarray, thr: int, tp: dict[str, np.ndarray], clean_edges: bool = False,
               ends: Callable[[int], bool] | None = None) -> tuple[str, float] | None:
    s, worst, prev_x1, gaps = "", 1.0, None, []
    end_x1: int | None = None  # right edge of the last character taken (digit or decimal point)

    def cut_off(box) -> bool:
        return END_GAP_PX is not None and bool(s) and end_x1 is not None and box[0] - end_x1 < END_GAP_PX

    for kind, g, box in glyphs(gray, thr, clean_edges):
        if clean_edges and _speck(kind, box):
            continue
        if kind == "dot":
            if s and "." not in s:
                s += "."
                prev_x1 = None
                end_x1 = box[2]
                continue
            break
        if kind != "glyph":
            if cut_off(box):
                return CUT
            break
        best, digit = max((_score(g, t), d) for d, t in tp.items())
        if best < MIN_SCORE:
            if cut_off(box):
                return CUT
            break
        if prev_x1 is not None:
            gap = box[0] - prev_x1
            # decimal point too dark to be segmented: the gap between two digits is
            # clearly wider than normal spacing → a decimal point sits between them
            if "." not in s and gap >= 5 and (not gaps or gap >= 1.8 * float(np.median(gaps))):
                s += "."
            else:
                gaps.append(gap)
        s += digit
        worst = min(worst, best)
        prev_x1 = end_x1 = box[2]
    s = s.rstrip(".")
    if s and ends is not None and not ends(prev_x1 if prev_x1 is not None else end_x1):
        return CUT
    return (s, worst) if s else None


def read_number(gray: np.ndarray, thr: int = 200, templates: dict[str, np.ndarray] | None = None,
                clean_edges: bool = False, ends: Callable[[int], bool] | None = None) -> tuple[str, float] | None:
    """ends: asked with the column where the number ends whether it really does (a digit too faint to be seen as ink); no = cut off.
    Leading digits of a line of white text → (string, lowest match score); not starting with a
    digit → None. Reads once at threshold thr and once at thr − 20 and keeps the more confident one.
    clean_edges: see _ink (route-distance label)."""
    tp = templates or load_templates()
    cands = [r for r in (_read_once(gray, q, tp, clean_edges, *(() if ends is None else (ends,))) for q in (thr, thr - 20)) if r is not None]
    if cands and all(r == CUT for r in cands):
        return CUT
    cands = [r for r in cands if r != CUT]
    if not cands:
        return None
    # At the low threshold neighbouring characters merge into one too-wide glyph → only the first digits are read
    # (measured: "124 m" read as "1" at 180, with a higher score of 0.99). If one result is a prefix of the other and
    # every character of the longer one matches well enough → use the longer one; otherwise take the more confident one
    best = max(cands, key=lambda r: (round(r[1], 2), len(r[0])))
    for r in cands:
        if r is not best and len(r[0]) > len(best[0]) and r[0].startswith(best[0]) and r[1] >= LONGER_MIN_SCORE:
            best = r
    return best


# ---------------- build templates / evaluate ----------------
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
        route = kind == "route"  # read with clean_edges in routeodo: build the templates the same way
        gl = [x for x in glyphs(gray, _thr(kind), route) if not (route and _speck(x[0], x[2]))]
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
    """Leave-one-out: read each sample with templates built from the other samples."""
    samples = _samples()
    ok = 0
    for i, (kind, label, gray) in enumerate(samples):
        tp = build(samples[:i] + samples[i + 1:])
        r = read_number(gray, _thr(kind), tp, clean_edges=kind == "route")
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
