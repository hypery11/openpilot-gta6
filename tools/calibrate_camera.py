#!/usr/bin/env python3
"""棋盤格內參校正（MacBook 鏡頭）→ JSON（`opgta6.vision.rectify.LensIntrinsics` 格式）。

用法（在專案根目錄）：
    uv run python tools/calibrate_camera.py --make-board build/board_a4.pdf   # 先印一張棋盤格（A4 橫式）
    uv run python tools/calibrate_camera.py --camera 0                        # 即時：空白鍵擷取、c 校正、q 離開
    uv run python tools/calibrate_camera.py --camera FaceTime --auto          # 自動擷取（板子靜止且姿態夠不同）
    uv run python tools/calibrate_camera.py --images captures/                # 從圖片資料夾
    uv run python tools/calibrate_camera.py --video board.mov --auto --headless

拍法：把棋盤格貼在硬板上，距離鏡頭 40–80 cm，傾斜 ±30°、移到畫面四角與邊緣，15–25 張。
--board 是「內角點」數（9x6 = 10×7 個方格）。--square-mm 只影響外部參數，不影響內參 K 與畸變。
輸出的 JSON 給 tools/camera_preview.py --intrinsics 或 ScreenRectifier(intrinsics=...) 使用。
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from opgta6.sources.camera import CameraError, CameraSource  # noqa: E402
from opgta6.sources.video import VideoFileSource  # noqa: E402
from opgta6.vision.rectify import LensIntrinsics  # noqa: E402

WINDOW = "opgta6 calibrate_camera"


def parse_board(s: str) -> tuple[int, int]:
    try:
        c, r = (int(v) for v in s.lower().split("x"))
    except ValueError as e:
        raise argparse.ArgumentTypeError("--board 格式是 COLSxROWS，例如 9x6") from e
    if c < 3 or r < 3:
        raise argparse.ArgumentTypeError("棋盤格內角點至少 3x3")
    return c, r


def board_object_points(board: tuple[int, int], square_mm: float) -> np.ndarray:
    cols, rows = board
    g = np.zeros((rows * cols, 3), np.float32)
    g[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_mm
    return g


def find_corners(gray: np.ndarray, board: tuple[int, int], thorough: bool = True) -> np.ndarray | None:
    """找棋盤格內角點（N, 2）；先用 findChessboardCornersSB，失敗再用傳統方法 + cornerSubPix。"""
    flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_ACCURACY
    if thorough:
        flags |= cv2.CALIB_CB_EXHAUSTIVE
    ok, corners = cv2.findChessboardCornersSB(gray, board, flags=flags)
    if ok and corners is not None:
        return corners.reshape(-1, 2).astype(np.float64)
    ok, corners = cv2.findChessboardCorners(
        gray, board, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK)
    if not ok or corners is None:
        return None
    corners = cv2.cornerSubPix(gray, corners.astype(np.float32), (5, 5), (-1, -1),
                               (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-3))
    return corners.reshape(-1, 2).astype(np.float64)


def pose_descriptor(corners: np.ndarray, board: tuple[int, int], size: tuple[int, int]) -> np.ndarray:
    """粗略描述板子在畫面中的位置、大小、傾斜，用來判斷新的一張是否「夠不一樣」。"""
    cols, rows = board
    w, h = size
    g = corners.reshape(rows, cols, 2)
    tl, tr, br, bl = g[0, 0], g[0, -1], g[-1, -1], g[-1, 0]
    c = g.reshape(-1, 2).mean(axis=0)
    d1, d2 = br - tl, bl - tr
    area = 0.5 * abs(float(d1[0] * d2[1] - d1[1] * d2[0]))
    top, bottom = np.linalg.norm(tr - tl), np.linalg.norm(br - bl)
    left, right = np.linalg.norm(bl - tl), np.linalg.norm(br - tr)
    return np.array([c[0] / w, c[1] / h, math.sqrt(area / (w * h)),
                     2.0 * math.log(top / max(bottom, 1e-6)), 2.0 * math.log(left / max(right, 1e-6))])


def coverage(views: list[np.ndarray], size: tuple[int, int], grid: tuple[int, int] = (8, 6)) -> float:
    """所有視角的角點涵蓋了畫面幾成（8×6 格）。四角沒拍到時畸變估不準。"""
    w, h = size
    hit = np.zeros((grid[1], grid[0]), bool)
    for v in views:
        ix = np.clip((v[:, 0] / w * grid[0]).astype(int), 0, grid[0] - 1)
        iy = np.clip((v[:, 1] / h * grid[1]).astype(int), 0, grid[1] - 1)
        hit[iy, ix] = True
    return float(hit.mean())


def calibrate(views: list[np.ndarray], board: tuple[int, int], square_mm: float, size: tuple[int, int],
              *, k3: bool = False, rational: bool = False) -> dict:
    """calibrateCamera；剔除重投影誤差特別大的視角後再算一次。"""
    if len(views) < 4:
        raise ValueError(f"至少要 4 張有效視角（目前 {len(views)}）")
    obj = board_object_points(board, square_mm)
    flags = 0
    if rational:
        flags |= cv2.CALIB_RATIONAL_MODEL
    elif not k3:
        flags |= cv2.CALIB_FIX_K3  # 一般鏡頭固定 k3 比較不會過擬合
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 200, 1e-12)

    def run(idx: list[int]) -> tuple[float, np.ndarray, np.ndarray, list[float]]:
        objp = [obj for _ in idx]
        imgp = [views[i].reshape(-1, 1, 2).astype(np.float32) for i in idx]
        rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(objp, imgp, size, None, None, flags=flags, criteria=criteria)
        per = []
        for o, ip, rv, tv in zip(objp, imgp, rvecs, tvecs, strict=True):
            proj, _ = cv2.projectPoints(o, rv, tv, K, dist)
            per.append(float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - ip.reshape(-1, 2)) ** 2, axis=1)))))
        return float(rms), K, dist.reshape(-1), per

    idx = list(range(len(views)))
    rms, K, dist, per = run(idx)
    med = float(np.median(per))
    keep = [i for i, e in zip(idx, per, strict=True) if e <= max(3.0 * med, 1.0)]
    dropped = sorted(set(idx) - set(keep))
    if dropped and len(keep) >= 4:
        rms, K, dist, per = run(keep)
        idx = keep
    else:
        dropped = []
    return {"rms": rms, "K": K, "dist": dist, "per_view": per, "used": idx, "dropped": dropped,
            "coverage": coverage([views[i] for i in idx], size)}


def summarize(res: dict, size: tuple[int, int]) -> LensIntrinsics:
    intr = LensIntrinsics(res["K"], res["dist"], size, rms_px=round(res["rms"], 4))
    hf, vf = intr.fov_deg
    K = res["K"]
    print(f"校正完成：{len(res['used'])} 張（剔除 {len(res['dropped'])} 張），RMS 重投影誤差 {res['rms']:.3f} px")
    print(f"  fx={K[0, 0]:.1f} fy={K[1, 1]:.1f} cx={K[0, 2]:.1f} cy={K[1, 2]:.1f}  影像 {size[0]}x{size[1]}")
    print(f"  畸變 {np.array2string(res['dist'], precision=5, suppress_small=True)}")
    print(f"  水平視角 {hf:.1f}°，垂直視角 {vf:.1f}°；畫面涵蓋 {res['coverage'] * 100:.0f}%")
    if res["rms"] > 1.0:
        print("  注意：RMS > 1 px，可能有模糊或板子不平；多拍幾張、光線亮一點。")
    if res["coverage"] < 0.6:
        print("  注意：畫面邊角涵蓋不足，畸變係數可能不準；把板子移到四個角落多拍幾張。")
    return intr


# ---------------------------------------------------------------------------
# 產生棋盤格
# ---------------------------------------------------------------------------


def make_board(path: Path, board: tuple[int, int], square_mm: float, dpi: int = 300) -> None:
    from make_markers import png_bytes_with_dpi, write_pdf  # 同一個 tools/ 資料夾

    cols, rows = board
    page_w, page_h = 297.0, 210.0  # A4 橫式
    bw, bh = (cols + 1) * square_mm, (rows + 1) * square_mm
    if bw > page_w - 16 or bh > page_h - 22:
        raise SystemExit(f"{cols + 1}×{rows + 1} 格 × {square_mm} mm 放不進 A4（{bw:.0f}×{bh:.0f} mm）")

    def px(mm: float) -> int:
        return int(round(mm / 25.4 * dpi))

    img = np.full((px(page_h), px(page_w)), 255, np.uint8)
    x0, y0 = (page_w - bw) / 2, (page_h - bh) / 2 + 3
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 0:
                img[px(y0 + r * square_mm):px(y0 + (r + 1) * square_mm),
                    px(x0 + c * square_mm):px(x0 + (c + 1) * square_mm)] = 0
    note = f"chessboard {cols}x{rows} inner corners, square {square_mm:g} mm - print at 100%, mount flat"
    cv2.putText(img, note, (px(8), px(9)), cv2.FONT_HERSHEY_SIMPLEX, px(3.2) / 22.0, 90, 2, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf = path.with_suffix(".pdf")
    write_pdf([img], pdf, float(dpi), (210.0, 297.0))
    pdf.with_suffix(".png").write_bytes(png_bytes_with_dpi(img, dpi))
    print(f"已輸出：{pdf}（與同名 .png）。--board {cols}x{rows} --square-mm {square_mm:g}")


# ---------------------------------------------------------------------------
# 擷取
# ---------------------------------------------------------------------------


def views_from_images(directory: Path, board: tuple[int, int]) -> tuple[list[np.ndarray], tuple[int, int]]:
    from opgta6.sources.video import list_image_files

    views: list[np.ndarray] = []
    size: tuple[int, int] | None = None
    files = list_image_files(directory)
    if not files:
        raise SystemExit(f"{directory} 裡沒有圖片")
    for p in files:
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        s = (gray.shape[1], gray.shape[0])
        if size is None:
            size = s
        elif s != size:
            print(f"  跳過 {p.name}：大小 {s} 跟第一張 {size} 不同")
            continue
        c = find_corners(gray, board, thorough=True)
        print(f"  {p.name}: {'找到' if c is not None else '沒找到'}棋盤格")
        if c is not None:
            views.append(c)
    assert size is not None
    return views, size


def live_capture(src, board: tuple[int, int], args: argparse.Namespace) -> tuple[list[np.ndarray], tuple[int, int]]:
    """即時擷取：空白鍵手動、--auto 自動（連續 3 張幾乎不動且姿態夠新）。"""
    views: list[np.ndarray] = []
    descs: list[np.ndarray] = []
    last: np.ndarray | None = None
    stable = 0
    size: tuple[int, int] | None = None
    save_dir = Path(args.save_views) if args.save_views else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
    t_end = time.monotonic() + args.seconds if args.seconds else None
    if not args.headless:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    flash = 0
    while len(views) < args.max_views:
        if t_end and time.monotonic() > t_end:
            break
        f = src.read(0.5)
        if f is None:
            if getattr(src, "finished", False):
                break
            continue
        img = f.bgr()
        size = (img.shape[1], img.shape[0])
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        corners = find_corners(gray, board, thorough=False)
        capture = False
        if corners is not None:
            motion = float(np.abs(corners - last).mean()) if last is not None else 1e9
            stable = stable + 1 if motion < 0.8 else 0
            last = corners
            d = pose_descriptor(corners, board, size)
            novel = not descs or min(float(np.linalg.norm(d - e)) for e in descs) > args.novelty
            if args.auto and stable >= 3 and novel:
                capture = True
        else:
            stable, last = 0, None
        key = -1
        if not args.headless:
            vis = img.copy()
            for v in views:  # 已擷取的板子外框（涵蓋範圍）
                g = v.reshape(board[1], board[0], 2)
                q = np.array([g[0, 0], g[0, -1], g[-1, -1], g[-1, 0]], np.int32)
                cv2.polylines(vis, [q], True, (255, 160, 0), 1, cv2.LINE_AA)
            if corners is not None:
                cv2.drawChessboardCorners(vis, board, corners.astype(np.float32).reshape(-1, 1, 2), True)
            if flash:
                cv2.rectangle(vis, (0, 0), (size[0] - 1, size[1] - 1), (255, 255, 255), 12)
                flash -= 1
            msg = (f"views {len(views)}/{args.min_views}+  cover {coverage(views, size) * 100:.0f}%  "
                   f"[space] grab  [u] undo  [c] calibrate  [q] quit" + ("  AUTO" if args.auto else ""))
            cv2.putText(vis, msg, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(vis, msg, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(WINDOW, vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" ") and corners is not None:
                capture = True
            elif key == ord("u") and views:
                views.pop()
                descs.pop()
                print(f"  撤銷，剩 {len(views)} 張")
            elif key == ord("c"):
                if len(views) >= args.min_views:
                    break
                print(f"  還不夠：{len(views)}/{args.min_views} 張")
            elif key in (ord("q"), 27):
                raise SystemExit("已取消")
        if capture and corners is not None:
            views.append(corners)
            descs.append(pose_descriptor(corners, board, size))
            stable, flash = 0, 3
            print(f"  擷取第 {len(views)} 張（涵蓋 {coverage(views, size) * 100:.0f}%）")
            if save_dir:
                cv2.imwrite(str(save_dir / f"view_{len(views):03d}.png"), img)
    if not args.headless:
        cv2.destroyWindow(WINDOW)
    if size is None:
        raise SystemExit("沒有收到任何影像")
    return views, size


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="棋盤格鏡頭內參校正 → JSON")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--camera", metavar="DEVICE", help="鏡頭索引或名稱（例如 0 或 FaceTime）")
    src.add_argument("--images", metavar="DIR", help="圖片資料夾")
    src.add_argument("--video", metavar="FILE", help="錄好的影片")
    ap.add_argument("--board", type=parse_board, default=(9, 6), help="內角點 COLSxROWS（預設 9x6）")
    ap.add_argument("--square-mm", type=float, default=25.0, help="方格邊長 mm（預設 25）")
    ap.add_argument("--out", default="configs/camera_intrinsics.json", help="輸出 JSON")
    ap.add_argument("--min-views", type=int, default=12)
    ap.add_argument("--max-views", type=int, default=30)
    ap.add_argument("--auto", action="store_true", help="自動擷取（板子靜止且姿態夠不同）")
    ap.add_argument("--novelty", type=float, default=0.12, help="自動擷取的姿態差異門檻")
    ap.add_argument("--headless", action="store_true", help="不開視窗（搭配 --auto）")
    ap.add_argument("--seconds", type=float, default=0.0, help="即時擷取最多幾秒（0 = 不限）")
    ap.add_argument("--save-views", metavar="DIR", help="把擷取的影格存起來（之後可用 --images 重算）")
    ap.add_argument("--k3", action="store_true", help="也估計 k3（預設固定為 0）")
    ap.add_argument("--rational", action="store_true", help="8 係數有理模型（廣角鏡頭才需要）")
    ap.add_argument("--make-board", metavar="PATH", help="產生可列印的棋盤格（A4 橫式 PDF + PNG）後結束")
    args = ap.parse_args(argv)
    board = args.board

    if args.make_board:
        make_board(Path(args.make_board), board, args.square_mm)
        return 0
    if args.headless and not args.auto and not args.images:
        ap.error("--headless 需要 --auto")

    if args.images:
        views, size = views_from_images(Path(args.images), board)
        source_desc = f"images:{args.images}"
    else:
        if args.video:
            source = VideoFileSource(args.video, fast=args.headless)
            source_desc = f"video:{args.video}"
        else:
            source = CameraSource(args.camera if args.camera is not None else 0)
            source_desc = f"camera:{args.camera if args.camera is not None else 0}"
        try:
            source.start()
        except CameraError as e:
            print(e, file=sys.stderr)
            return 2
        try:
            views, size = live_capture(source, board, args)
        finally:
            source.stop()

    print(f"有效視角 {len(views)} 張")
    if len(views) < 4:
        print("視角太少，無法校正", file=sys.stderr)
        return 1
    if len(views) < args.min_views:
        print(f"注意：只有 {len(views)} 張（建議 ≥ {args.min_views}）")
    res = calibrate(views, board, args.square_mm, size, k3=args.k3, rational=args.rational)
    intr = summarize(res, size)
    intr.meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "source": source_desc,
        "board": list(board),
        "square_mm": args.square_mm,
        "views": len(res["used"]),
        "dropped_views": res["dropped"],
        "per_view_rms_px": [round(e, 4) for e in res["per_view"]],
        "coverage": round(res["coverage"], 3),
        "model": "rational" if args.rational else ("k1k2p1p2k3" if args.k3 else "k1k2p1p2"),
    }
    intr.save(args.out)
    print(f"已寫入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
