#!/usr/bin/env python3
"""Generate printable screen calibration markers (A4 PDF + PNG): four ArUco markers TL/TR/BR/BL, crop lines, a scale bar.

Usage (from the project root):
    uv run python tools/make_markers.py                     # 60 mm black border, output to build/markers/
    uv run python tools/make_markers.py --size-mm 75        # 70–80 mm recommended for a 65-inch TV
    uv run python tools/make_markers.py --dpi 600 --out-dir build/markers

Printing: use the PDF, choose "actual size / 100%", not "fit to page"; measure the 50 mm scale bar on the page with a ruler after printing.
Each marker has a white border one module wide (= black border side / 6); cut along the dashed line. The white border is required for detection; do not cut it off.
Markers must be upright (label text facing up), with the inner corner toward the corner of the TV picture: TL's inner corner is its bottom-right, and so on.
"""

from __future__ import annotations

import argparse
import math
import struct
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from opgta6.vision.rectify import ROLE_NAMES, aruco_dictionary, marker_modules  # noqa: E402

A4_MM = (210.0, 297.0)
MARGIN_MM = 10.0
CROP_MM = 6.0  # crop-mark area outside the card's corners
LABEL_MM = 11.0  # label area below the card
GAP_MM = 4.0
HEADER_MM = 26.0
FOOTER_MM = 24.0
ROLE_EN = {"TL": "top-left", "TR": "top-right", "BR": "bottom-right", "BL": "bottom-left"}
INNER_EN = {"TL": "bottom-right", "TR": "bottom-left", "BR": "top-left", "BL": "top-right"}


# ---------------------------------------------------------------------------
# Output: PNG (with DPI) and a minimal PDF
# ---------------------------------------------------------------------------


def png_bytes_with_dpi(img: np.ndarray, dpi: float) -> bytes:
    """Encode a PNG and add pHYs (pixel density), which previewers use to compute the physical size."""
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    data = buf.tobytes()
    if b"pHYs" in data[:4096]:
        return data
    ppm = int(round(dpi / 0.0254))
    body = struct.pack(">IIB", ppm, ppm, 1)
    chunk = struct.pack(">I", len(body)) + b"pHYs" + body + struct.pack(">I", zlib.crc32(b"pHYs" + body) & 0xFFFFFFFF)
    return data[:33] + chunk + data[33:]  # right after IHDR (8 + 25 bytes)


def write_pdf(pages: list[np.ndarray], path: Path, dpi: float, page_mm: tuple[float, float]) -> None:
    """PDF with one grayscale image per page; each image is scaled to physical size by dpi and aligned to the page's top-left corner."""
    objs: dict[int, bytes] = {}
    page_ids: list[int] = []
    nid = 3
    for img in pages:
        h, w = img.shape[:2]
        pw, ph = (page_mm[1], page_mm[0]) if w > h else page_mm
        pw_pt, ph_pt = pw / 25.4 * 72, ph / 25.4 * 72
        iw_pt, ih_pt = w / dpi * 72, h / dpi * 72
        pid, iid, cid = nid, nid + 1, nid + 2
        nid += 3
        data = zlib.compress(np.ascontiguousarray(img).tobytes(), 9)
        objs[iid] = (b"<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /DeviceGray "
                     b"/BitsPerComponent 8 /Interpolate false /Filter /FlateDecode /Length %d >>\nstream\n"
                     % (w, h, len(data))) + data + b"\nendstream"
        content = b"q %.4f 0 0 %.4f 0 %.4f cm /Im0 Do Q" % (iw_pt, ih_pt, ph_pt - ih_pt)
        objs[cid] = b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream"
        objs[pid] = (b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %.4f %.4f] "
                     b"/Resources << /XObject << /Im0 %d 0 R >> >> /Contents %d 0 R >>" % (pw_pt, ph_pt, iid, cid))
        page_ids.append(pid)
    objs[1] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objs[2] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (b" ".join(b"%d 0 R" % i for i in page_ids), len(page_ids))
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = {}
    for i in range(1, nid):
        offsets[i] = len(out)
        out += b"%d 0 obj\n" % i + objs[i] + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % nid
    for i in range(1, nid):
        out += b"%010d 00000 n \n" % offsets[i]
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (nid, xref)
    path.write_bytes(bytes(out))


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------


def draw_text(img: np.ndarray, s: str, org: tuple[int, int], height_px: int, gray: int = 0,
              max_w_px: int | None = None) -> None:
    """Hershey simplex text (ASCII only); org = left end of the text baseline. Shrinks to fit max_w_px."""
    scale = height_px / 22.0
    for _ in range(4 if max_w_px is not None else 0):  # per-glyph rounding makes width not quite linear in scale
        w = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, int(scale * 2)))[0][0]
        if w <= max_w_px:
            break
        scale *= max_w_px / w * 0.99
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, gray, max(1, int(scale * 2)), cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------


@dataclass
class Layout:
    page_mm: tuple[float, float]
    cols: int
    rows: int

    @property
    def per_page(self) -> int:
        return min(4, self.cols * self.rows)


def choose_layout(card_mm: float) -> Layout:
    cell_w = card_mm + 2 * CROP_MM
    cell_h = card_mm + 2 * CROP_MM + LABEL_MM
    best: Layout | None = None
    for page in (A4_MM, (A4_MM[1], A4_MM[0])):
        uw = page[0] - 2 * MARGIN_MM
        uh = page[1] - 2 * MARGIN_MM - HEADER_MM - FOOTER_MM
        cols = int((uw + GAP_MM) // (cell_w + GAP_MM))
        rows = int((uh + GAP_MM) // (cell_h + GAP_MM))
        if cols < 1 or rows < 1:
            continue
        lay = Layout(page, cols, rows)
        if best is None or lay.per_page > best.per_page:
            best = lay
    if best is None:
        raise ValueError(f"card {card_mm:.0f} mm does not fit on A4")
    return best


class Page:
    def __init__(self, page_mm: tuple[float, float], dpi: float) -> None:
        self.dpi = dpi
        self.mm = page_mm
        self.img = np.full((self.px(page_mm[1]), self.px(page_mm[0])), 255, np.uint8)

    def px(self, mm: float) -> int:
        return int(round(mm / 25.4 * self.dpi))

    def line(self, a: tuple[float, float], b: tuple[float, float], gray: int, width_mm: float) -> None:
        cv2.line(self.img, (self.px(a[0]), self.px(a[1])), (self.px(b[0]), self.px(b[1])), gray,
                 max(1, self.px(width_mm)), cv2.LINE_AA)

    def dashed_rect(self, x: float, y: float, w: float, h: float, gray: int = 150) -> None:
        dash = 2.0
        for (x0, y0, x1, y1) in ((x, y, x + w, y), (x + w, y, x + w, y + h), (x + w, y + h, x, y + h), (x, y + h, x, y)):
            length = math.hypot(x1 - x0, y1 - y0)
            n = int(length // (2 * dash))
            for k in range(n + 1):
                t0, t1 = 2 * k * dash / length, min(1.0, (2 * k + 1) * dash / length)
                if t0 >= 1.0:
                    break
                self.line((x0 + (x1 - x0) * t0, y0 + (y1 - y0) * t0), (x0 + (x1 - x0) * t1, y0 + (y1 - y0) * t1),
                          gray, 0.15)


def draw_card(page: Page, x: float, y: float, role: str, marker_id: int, dictionary,
              size_mm: float, quiet_mm: float) -> float:
    """Draw one card at (x, y) mm (card's top-left corner); return the actual black border side (mm)."""
    card = size_mm + 2 * quiet_mm
    side_px = page.px(size_mm)
    mk = cv2.aruco.generateImageMarker(dictionary, marker_id, side_px, borderBits=1)
    x0, y0 = page.px(x + quiet_mm), page.px(y + quiet_mm)
    page.img[y0:y0 + side_px, x0:x0 + side_px] = mk
    # dashed crop line (exactly on the card edge) and corner crop marks (outside the card)
    page.dashed_rect(x, y, card, card)
    for cx, sx in ((x, -1), (x + card, 1)):
        for cy, sy in ((y, -1), (y + card, 1)):
            page.line((cx + sx * 1.0, cy), (cx + sx * (CROP_MM - 0.5), cy), 0, 0.2)
            page.line((cx, cy + sy * 1.0), (cx, cy + sy * (CROP_MM - 0.5)), 0, 0.2)
    # tiny light-gray role letters at the card's outer corner (farthest from the picture) so it is still recognizable after cutting; far enough from the black border not to affect detection
    h = min(3.0, quiet_mm * 0.3)  # text height in mm
    w = 1.7 * h  # approximate width of two capital letters
    left, right = x + 1.0, x + card - 1.0 - w
    top, bottom = y + 1.0 + h, y + card - 1.0
    ox, oy = {"TL": (left, top), "TR": (right, top), "BR": (right, bottom), "BL": (left, bottom)}[role]
    scale = page.px(h) / 22.0  # Hershey simplex text is about 22 px tall at scale 1
    cv2.putText(page.img, role, (page.px(ox), page.px(oy)), cv2.FONT_HERSHEY_SIMPLEX, scale, 170,
                max(1, int(scale * 1.5)), cv2.LINE_AA)
    # label (below the card; fine to cut off)
    ly = y + card + CROP_MM + 4.5
    max_w = page.px(card + CROP_MM)
    draw_text(page.img, f"{role}  ID {marker_id}: outside the {ROLE_EN[role]} corner of the picture",
              (page.px(x), page.px(ly)), page.px(3.4), max_w_px=max_w)
    draw_text(page.img, f"text upright; inner corner ({INNER_EN[role]}) faces the picture corner",
              (page.px(x), page.px(ly + 5.0)), page.px(3.0), 90, max_w)
    return side_px / page.dpi * 25.4


def make_sheets(size_mm: float, dpi: float, dict_name: str, ids: list[int]) -> tuple[list[np.ndarray], dict]:
    dictionary = aruco_dictionary(dict_name)
    modules = marker_modules(dictionary)
    quiet = size_mm / modules  # white border one module wide (rectify.QUIET_ZONE_MODULES = 1)
    card = size_mm + 2 * quiet
    lay = choose_layout(card)
    pages: list[np.ndarray] = []
    actual = size_mm
    n_pages = math.ceil(4 / lay.per_page)
    cell_w = card + 2 * CROP_MM
    cell_h = card + 2 * CROP_MM + LABEL_MM
    for pi in range(n_pages):
        page = Page(lay.page_mm, dpi)
        pw, ph = lay.page_mm
        text_w = page.px(pw - 2 * MARGIN_MM)
        draw_text(page.img, f"openpilot-gta6 screen markers {dict_name}  black border {size_mm:.1f} mm  "
                  f"white border {quiet:.1f} mm  (page {pi + 1}/{n_pages})",
                  (page.px(MARGIN_MM), page.px(MARGIN_MM + 5)), page.px(4.2), max_w_px=text_w)
        draw_text(page.img, "Print the PDF at 'actual size / 100%', not 'fit to page'. Then measure the 50 mm scale bar "
                  "on the right with a ruler.", (page.px(MARGIN_MM), page.px(MARGIN_MM + 11)), page.px(3.2), 60, text_w)
        # 50 mm scale bar
        bx, by = pw - MARGIN_MM - 52, MARGIN_MM + 17
        page.line((bx, by), (bx + 50, by), 0, 0.4)
        for k in range(6):
            page.line((bx + 10 * k, by - (2.5 if k in (0, 5) else 1.5)), (bx + 10 * k, by), 0, 0.3)
        draw_text(page.img, "50 mm", (page.px(bx + 19), page.px(by + 4.5)), page.px(3.0))
        # cards
        grid_w = lay.cols * cell_w + (lay.cols - 1) * GAP_MM
        ox = (pw - grid_w) / 2
        oy = MARGIN_MM + HEADER_MM
        for k in range(lay.per_page):
            idx = pi * lay.per_page + k
            if idx >= 4:
                break
            r, c = divmod(k, lay.cols)
            x = ox + c * (cell_w + GAP_MM) + CROP_MM
            y = oy + r * (cell_h + GAP_MM) + CROP_MM
            actual = draw_card(page, x, y, ROLE_NAMES[idx], ids[idx], dictionary, size_mm, quiet)
        # footer notes
        fy = ph - MARGIN_MM - FOOTER_MM + 6
        lines = [
            f"corner layout: card's inner corner touches the picture corner, card sits diagonally outside it "
            f"-> --layout corner (offset {quiet:.1f}, {quiet:.1f} mm)",
            f"side layout: cards left and right of the picture, top/bottom edges flush with the picture's "
            f"-> --layout side (offset {quiet:.1f}, {-(size_mm + quiet):.1f} mm)",
            "Keep all markers in the screen plane (mount them on card stock); a 4-point calibration "
            "(press m in camera_preview) then gives the exact offsets.",
        ]
        for i, line in enumerate(lines):
            draw_text(page.img, line, (page.px(MARGIN_MM), page.px(fy + 5.5 * i)), page.px(3.1), 40, text_w)
        pages.append(page.img)
    info = {"marker_mm": actual, "quiet_mm": quiet, "card_mm": card, "pages": n_pages,
            "per_page": lay.per_page, "orientation": "landscape" if lay.page_mm[0] > lay.page_mm[1] else "portrait",
            "marker_px": int(round(size_mm / 25.4 * dpi))}
    return pages, info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="generate printable ArUco screen calibration markers (A4 PDF + PNG)")
    ap.add_argument("--size-mm", type=float, default=60.0, help="black border side in mm (50–80, default 60)")
    ap.add_argument("--dpi", type=int, default=300, help="output resolution (default 300)")
    ap.add_argument("--dict", default="DICT_4X4_50", help="ArUco dictionary (default DICT_4X4_50)")
    ap.add_argument("--ids", type=int, nargs=4, default=[0, 1, 2, 3], metavar=("TL", "TR", "BR", "BL"))
    ap.add_argument("--out-dir", default="build/markers", help="output folder (default build/markers)")
    ap.add_argument("--name", default="markers_a4", help="file name prefix")
    args = ap.parse_args(argv)
    if not 50.0 <= args.size_mm <= 80.0:
        ap.error("--size-mm must be between 50–80 mm")
    if not 150 <= args.dpi <= 1200:
        ap.error("--dpi must be between 150–1200")
    if len(set(args.ids)) != 4:
        ap.error("--ids must be 4 distinct IDs")
    pages, info = make_sheets(args.size_mm, float(args.dpi), args.dict, args.ids)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pdf = out / f"{args.name}.pdf"
    write_pdf(pages, pdf, float(args.dpi), A4_MM)
    pngs = []
    for i, img in enumerate(pages, 1):
        p = out / f"{args.name}_p{i}.png"
        p.write_bytes(png_bytes_with_dpi(img, args.dpi))
        pngs.append(p)
    q = info["quiet_mm"]
    print(f"wrote: {pdf}")
    for p in pngs:
        print(f"        {p}")
    print(f"black border {info['marker_mm']:.2f} mm ({info['marker_px']} px @ {args.dpi} dpi), white border {q:.2f} mm, "
          f"card {info['card_mm']:.1f} mm; {info['pages']} page(s) ({info['orientation']})")
    print("matching calibration settings:")
    print(f"  corner layout: --marker-mm {args.size_mm:g} --layout corner   (offset = {q:.2f}, {q:.2f} mm)")
    print(f"  side layout:   --marker-mm {args.size_mm:g} --layout side     (offset = {q:.2f}, {-(args.size_mm + q):.2f} mm)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
