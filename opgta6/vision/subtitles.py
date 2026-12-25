"""Subtitles that reach into the minimap.

GTA6 centres its subtitles at the bottom of the screen; a long line starts on top of the minimap, and the speaker's name is written
in nearly the colour of the GPS line. 2026-12-19, D22: "Lucia:" lay right of the arrow at a left turn; it was read as the route and
the bridge steered full right. The colours can't be told apart (hue 85 and 84), but the place can: text is centred, so its right end,
on the open road, gives its left end."""
from __future__ import annotations

import cv2
import numpy as np

# text rows at 1080p (bottom line, and the one above it when there are two), from recordings
ROWS = ((930, 984), (866, 920))
CELL = 54  # width of one Chinese character
WHITE, DARK = 200, 70  # letters, and their black outline


def subtitle_boxes(bgr: np.ndarray, reach: float = 0.178) -> list[tuple[int, int, int, int]]:
    """(x0, y0, x1, y1) in pixels of every subtitle line that starts left of reach (fraction of the width: right edge of the
    minimap plus margin). Shorter lines don't matter and are not reported."""
    h, w = bgr.shape[:2]
    k = h / 1080.0
    cell = max(4, int(round(CELL * k)))
    x_in, mid = int(reach * w) + cell, w // 2
    out = []
    for r0, r1 in ROWS:
        y0, y1 = int(r0 * k), min(h, int(r1 * k))
        band = bgr[y0:y1, x_in:]
        if band.size == 0:
            continue
        lo, hi = band.min(2), band.max(2)
        white = (lo >= WHITE) & (hi.astype(np.int16) - lo < 40)
        dark = hi <= DARK
        # letters are outlined in black; bright planks or sand are not
        near = cv2.dilate(dark.astype(np.uint8), np.ones((max(3, int(7 * k)),) * 2, np.uint8)) > 0
        white &= near
        n = band.shape[1] // cell
        fw = white[:, : n * cell].reshape(y1 - y0, n, cell).mean((0, 2))
        fd = dark[:, : n * cell].reshape(y1 - y0, n, cell).mean((0, 2))
        text = (fw >= 0.03) & (fw <= 0.55) & (fd >= 0.08)
        # a line that starts on the minimap covers everything from there to the mirrored place on the right
        need = int((w - 2 * x_in) / cell)
        if need < 4 or n < need or text[:need].mean() < 0.8:
            continue
        cols = np.nonzero(white[:, (mid - x_in):].sum(0) >= 2)[0]
        if not len(cols):
            continue
        gap = np.nonzero(np.diff(cols) > 2.2 * cell)[0]
        right = mid + int(cols[gap[0]] if len(gap) else cols[-1])
        # full-width punctuation leaves part of its cell empty: the text starts up to 24 px earlier (46 lines measured)
        left = w - right - int(0.48 * cell)
        if left < reach * w:
            out.append((max(0, left), y0, min(w, right + cell), y1))
    return out


def route_coloured(bgr: np.ndarray, box: tuple[int, int, int, int]) -> tuple[int, int, int, int] | None:
    """The speaker's name at the start of a subtitle line, if it has the colour of the GPS line (Lucia; Jason is yellow, strangers are
    pink, a second line has no name): its box, else None."""
    k = bgr.shape[0] / 1080.0
    x0, y0, _, y1 = box
    x1 = x0 + int(3.9 * CELL * k)
    part = bgr[y0:y1, x0:x1]
    hue, sat, val = cv2.split(cv2.cvtColor(part, cv2.COLOR_BGR2HSV))
    bright = (sat >= 60) & (val >= 215)
    cyan, yellow, pink = (int((bright & (hue >= a) & (hue <= b)).sum()) for a, b in ((70, 96), (18, 45), (135, 175)))
    white = int((part.min(2) >= 215).sum())
    few = 150 * k * k
    return (x0, y0, x1, y1) if cyan >= 2 * few and yellow < few and pink < few and cyan > 1.5 * white else None
