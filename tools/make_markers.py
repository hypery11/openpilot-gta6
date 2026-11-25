#!/usr/bin/env python3
"""產生可列印的螢幕校正標記（A4 PDF + PNG）：四個 ArUco 標記 TL/TR/BR/BL、裁切線、比例尺。

用法（在專案根目錄）：
    uv run python tools/make_markers.py                     # 黑框 60 mm，輸出到 build/markers/
    uv run python tools/make_markers.py --size-mm 75        # 65 吋電視建議 70–80 mm
    uv run python tools/make_markers.py --dpi 600 --out-dir build/markers

列印：用 PDF，選「實際大小／100%」，不要「符合頁面」；印好用尺量頁面上的 50 mm 比例尺。
每個標記外圍留一格模組寬的白邊（= 黑框邊長 / 6），沿虛線剪下；白邊是偵測必需的，不要剪掉。
標記方向要正（標籤文字朝上），內角朝向電視畫面的角落：TL 的內角是右下角，依此類推。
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
CROP_MM = 6.0  # 卡紙四角外的裁切標記區
LABEL_MM = 11.0  # 卡紙下方的標籤區
GAP_MM = 4.0
HEADER_MM = 26.0
FOOTER_MM = 24.0
ROLE_ZH = {"TL": "左上", "TR": "右上", "BR": "右下", "BL": "左下"}
INNER_ZH = {"TL": "右下角", "TR": "左下角", "BR": "左上角", "BL": "右上角"}
ROLE_EN = {"TL": "top-left", "TR": "top-right", "BR": "bottom-right", "BL": "bottom-left"}
INNER_EN = {"TL": "bottom-right", "TR": "bottom-left", "BR": "top-left", "BL": "top-right"}
CJK_FONTS = (
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
)


# ---------------------------------------------------------------------------
# 輸出：PNG（含 DPI）與最小 PDF
# ---------------------------------------------------------------------------


def png_bytes_with_dpi(img: np.ndarray, dpi: float) -> bytes:
    """PNG 編碼並加上 pHYs（像素密度），預覽程式會用它換算實際尺寸。"""
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("PNG 編碼失敗")
    data = buf.tobytes()
    if b"pHYs" in data[:4096]:
        return data
    ppm = int(round(dpi / 0.0254))
    body = struct.pack(">IIB", ppm, ppm, 1)
    chunk = struct.pack(">I", len(body)) + b"pHYs" + body + struct.pack(">I", zlib.crc32(b"pHYs" + body) & 0xFFFFFFFF)
    return data[:33] + chunk + data[33:]  # 緊接在 IHDR（8 + 25 bytes）之後


def write_pdf(pages: list[np.ndarray], path: Path, dpi: float, page_mm: tuple[float, float]) -> None:
    """每頁一張灰階影像的 PDF；影像依 dpi 換算成實際大小，貼齊頁面左上角。"""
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
# 文字
# ---------------------------------------------------------------------------


class Text:
    """有中文字型就用 OpenCV 5 的 FontFace 畫中文，否則退回 Hershey 英文。"""

    def __init__(self) -> None:
        self.face = None
        if hasattr(cv2, "FontFace"):
            for p in CJK_FONTS:
                if Path(p).exists():
                    try:
                        self.face = cv2.FontFace(p)
                        break
                    except cv2.error:
                        continue

    @property
    def cjk(self) -> bool:
        return self.face is not None

    def draw(self, img: np.ndarray, zh: str, en: str, org: tuple[int, int], height_px: int, gray: int = 0) -> None:
        """org = 文字基線左端。"""
        if self.face is not None:
            cv2.putText(img, zh, org, (gray, gray, gray), self.face, int(height_px))
        else:
            scale = height_px / 22.0
            cv2.putText(img, en, org, cv2.FONT_HERSHEY_SIMPLEX, scale, gray, max(1, int(scale * 2)), cv2.LINE_AA)


# ---------------------------------------------------------------------------
# 版面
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
        raise ValueError(f"卡紙 {card_mm:.0f} mm 放不進 A4")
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


def draw_card(page: Page, text: Text, x: float, y: float, role: str, marker_id: int, dictionary,
              size_mm: float, quiet_mm: float) -> float:
    """在 (x, y) mm（卡紙左上角）畫一張卡紙；回傳實際的黑框邊長（mm）。"""
    card = size_mm + 2 * quiet_mm
    side_px = page.px(size_mm)
    mk = cv2.aruco.generateImageMarker(dictionary, marker_id, side_px, borderBits=1)
    x0, y0 = page.px(x + quiet_mm), page.px(y + quiet_mm)
    page.img[y0:y0 + side_px, x0:x0 + side_px] = mk
    # 裁切虛線（剛好在卡紙邊）與四角裁切標記（在卡紙外）
    page.dashed_rect(x, y, card, card)
    for cx, sx in ((x, -1), (x + card, 1)):
        for cy, sy in ((y, -1), (y + card, 1)):
            page.line((cx + sx * 1.0, cy), (cx + sx * (CROP_MM - 0.5), cy), 0, 0.2)
            page.line((cx, cy + sy * 1.0), (cx, cy + sy * (CROP_MM - 0.5)), 0, 0.2)
    # 卡紙外角（離畫面最遠的角）印很小的淡灰角色字，剪下後還認得出來；離黑框夠遠，不影響偵測
    h = min(3.0, quiet_mm * 0.3)  # 字高 mm
    w = 1.7 * h  # 兩個大寫字母的寬度約略值
    left, right = x + 1.0, x + card - 1.0 - w
    top, bottom = y + 1.0 + h, y + card - 1.0
    ox, oy = {"TL": (left, top), "TR": (right, top), "BR": (right, bottom), "BL": (left, bottom)}[role]
    scale = page.px(h) / 22.0  # Hershey simplex 在 scale 1 時字高約 22 px
    cv2.putText(page.img, role, (page.px(ox), page.px(oy)), cv2.FONT_HERSHEY_SIMPLEX, scale, 170,
                max(1, int(scale * 1.5)), cv2.LINE_AA)
    # 標籤（卡紙下方，剪掉也沒關係）
    ly = y + card + CROP_MM + 4.5
    text.draw(page.img, f"{role} · ID {marker_id} · 貼在畫面{ROLE_ZH[role]}角外側",
              f"{role}  ID {marker_id}  - outside the {ROLE_EN[role]} corner of the picture",
              (page.px(x), page.px(ly)), page.px(3.4))
    text.draw(page.img, f"文字朝上；內角＝{INNER_ZH[role]}（朝向畫面角落）",
              f"text upright; inner corner = {INNER_EN[role]} (faces the picture corner)",
              (page.px(x), page.px(ly + 5.0)), page.px(3.0), 90)
    return side_px / page.dpi * 25.4


def make_sheets(size_mm: float, dpi: float, dict_name: str, ids: list[int]) -> tuple[list[np.ndarray], dict]:
    dictionary = aruco_dictionary(dict_name)
    modules = marker_modules(dictionary)
    quiet = size_mm / modules  # 一格模組寬的白邊（rectify.QUIET_ZONE_MODULES = 1）
    card = size_mm + 2 * quiet
    lay = choose_layout(card)
    text = Text()
    pages: list[np.ndarray] = []
    actual = size_mm
    n_pages = math.ceil(4 / lay.per_page)
    cell_w = card + 2 * CROP_MM
    cell_h = card + 2 * CROP_MM + LABEL_MM
    for pi in range(n_pages):
        page = Page(lay.page_mm, dpi)
        pw, ph = lay.page_mm
        text.draw(page.img, f"openpilot-gta6 螢幕校正標記 {dict_name}　黑框邊長 {size_mm:.1f} mm　白邊 {quiet:.1f} mm　（第 {pi + 1}/{n_pages} 頁）",
                  f"openpilot-gta6 screen markers {dict_name}  marker {size_mm:.1f} mm  quiet zone {quiet:.1f} mm  (page {pi + 1}/{n_pages})",
                  (page.px(MARGIN_MM), page.px(MARGIN_MM + 5)), page.px(4.2))
        text.draw(page.img, "用 PDF 以「實際大小／100%」列印，不要「符合頁面」。印好用尺量右邊的 50 mm 比例尺。",
                  "Print the PDF at 100% / actual size (not 'fit to page'). Check the 50 mm scale bar.",
                  (page.px(MARGIN_MM), page.px(MARGIN_MM + 11)), page.px(3.2), 60)
        # 50 mm 比例尺
        bx, by = pw - MARGIN_MM - 52, MARGIN_MM + 17
        page.line((bx, by), (bx + 50, by), 0, 0.4)
        for k in range(6):
            page.line((bx + 10 * k, by - (2.5 if k in (0, 5) else 1.5)), (bx + 10 * k, by), 0, 0.3)
        text.draw(page.img, "50 mm", "50 mm", (page.px(bx + 19), page.px(by + 4.5)), page.px(3.0))
        # 卡紙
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
            actual = draw_card(page, text, x, y, ROLE_NAMES[idx], ids[idx], dictionary, size_mm, quiet)
        # 頁尾說明
        fy = ph - MARGIN_MM - FOOTER_MM + 6
        lines = [
            (f"貼法 corner：紙片內角頂住畫面角落、斜放在角落外 → --layout corner（偏移 {quiet:.1f}, {quiet:.1f} mm）",
             f"corner layout: card's inner corner touches the picture corner -> offset ({quiet:.1f}, {quiet:.1f}) mm"),
            (f"貼法 side：紙片在畫面左右兩側，上／下緣與畫面上／下緣切齊 → --layout side（偏移 {quiet:.1f}, {-(size_mm + quiet):.1f} mm）",
             f"side layout: cards beside the picture, flush with its top/bottom edge -> offset ({quiet:.1f}, {-(size_mm + quiet):.1f}) mm"),
            ("所有標記要跟螢幕在同一個平面（貼在硬紙板上）；之後在 camera_preview 按 m 做 4 點校正可求得精確偏移。",
             "Keep markers in the screen plane (mount on card stock); press m in camera_preview for an exact 4-click calibration."),
        ]
        for i, (zh, en) in enumerate(lines):
            text.draw(page.img, zh, en, (page.px(MARGIN_MM), page.px(fy + 5.5 * i)), page.px(3.1), 40)
        pages.append(page.img)
    info = {"marker_mm": actual, "quiet_mm": quiet, "card_mm": card, "pages": n_pages,
            "per_page": lay.per_page, "orientation": "landscape" if lay.page_mm[0] > lay.page_mm[1] else "portrait",
            "cjk_text": text.cjk, "marker_px": int(round(size_mm / 25.4 * dpi))}
    return pages, info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="產生可列印的 ArUco 螢幕校正標記（A4 PDF + PNG）")
    ap.add_argument("--size-mm", type=float, default=60.0, help="黑框邊長 mm（50–80，預設 60）")
    ap.add_argument("--dpi", type=int, default=300, help="輸出解析度（預設 300）")
    ap.add_argument("--dict", default="DICT_4X4_50", help="ArUco 字典（預設 DICT_4X4_50）")
    ap.add_argument("--ids", type=int, nargs=4, default=[0, 1, 2, 3], metavar=("TL", "TR", "BR", "BL"))
    ap.add_argument("--out-dir", default="build/markers", help="輸出資料夾（預設 build/markers）")
    ap.add_argument("--name", default="markers_a4", help="檔名開頭")
    args = ap.parse_args(argv)
    if not 50.0 <= args.size_mm <= 80.0:
        ap.error("--size-mm 必須在 50–80 mm 之間")
    if not 150 <= args.dpi <= 1200:
        ap.error("--dpi 必須在 150–1200 之間")
    if len(set(args.ids)) != 4:
        ap.error("--ids 必須是 4 個不同的 ID")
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
    print(f"已輸出：{pdf}")
    for p in pngs:
        print(f"        {p}")
    print(f"黑框 {info['marker_mm']:.2f} mm（{info['marker_px']} px @ {args.dpi} dpi），白邊 {q:.2f} mm，"
          f"卡紙 {info['card_mm']:.1f} mm；{info['pages']} 頁（{info['orientation']}）")
    print("對應的校正設定：")
    print(f"  corner 貼法：--marker-mm {args.size_mm:g} --layout corner   （偏移 = {q:.2f}, {q:.2f} mm）")
    print(f"  side   貼法：--marker-mm {args.size_mm:g} --layout side     （偏移 = {q:.2f}, {-(args.size_mm + q):.2f} mm）")
    if not info["cjk_text"]:
        print("（找不到中文字型，頁面上的說明改用英文）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
