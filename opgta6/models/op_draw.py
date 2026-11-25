"""comma 風格的 openpilot 模型疊圖（OpenCV）。

照 openpilot UI（selfdrive/ui/onroad/model_renderer.py）的畫法：
- 路徑：沿 plan 左右各 0.9 m 的多邊形，畫在路面（相機軌跡往下 height_m）；
  "stock" 樣式是綠色漸層（STOCK_PATH_GRADIENT），"accel" 樣式依 plan 加速度上色
  （openpilot 縱向控制時的樣式：綠 = 加速、黃 = 定速、紅 = 減速）。
- 車道線：白色，透明度 = clip(prob, 0, 0.7)；路緣：紅色，透明度 = clip(1 - std, 0, 1)。
- 最遠畫到 clip(路徑長度, 10, 100) m；有前車時路徑停在前車前面。
- 前車：黃框紅底的 V 形標記，越近 / 接近越快越不透明。
另外加上：文字 HUD、曲率條（左轉往左長）、模型兩個視角的取景框與地平線（調 FOV / pitch 用）。
"""

from __future__ import annotations

import colorsys
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from .op_geometry import CameraModel, ego_to_calib, horizon_line, model_view_outline, project_calib

if TYPE_CHECKING:
    from .openpilot import OPResult

MIN_DRAW_DISTANCE = 10.0
MAX_DRAW_DISTANCE = 100.0
PATH_HALF_WIDTH = 0.9

# STOCK_PATH_GRADIENT（RGBA, stops 0 / 0.5 / 1；t = 從畫面底部往上的比例）
_STOCK_STOPS = np.array([0.0, 0.5, 1.0])
_STOCK_RGBA = np.array([[13, 248, 122, 102], [114, 255, 92, 89], [114, 255, 92, 0]], dtype=np.float32)


def _path_length_idx(xs: np.ndarray, dist: float) -> int:
    idx = np.where(xs <= dist)[0]
    return int(idx[-1]) if idx.size else 0


def _line_polygon(
    cam: CameraModel, line_calib: np.ndarray, half_width: float, z_off: float, max_idx: int, max_dist: float,
    allow_invert: bool = True, clip: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    """openpilot ModelRenderer._map_line_to_polygon：3D 線 → 2D 多邊形（左邊往前、右邊往回）。"""
    if line_calib.shape[0] == 0:
        return np.empty((0, 2), np.float32)
    pts = line_calib[: max_idx + 1]
    if 0 < max_idx < line_calib.shape[0] - 1:
        p0, p1 = line_calib[max_idx], line_calib[max_idx + 1]
        iy = np.interp(max_dist, [p0[0], p1[0]], [p0[1], p1[1]])
        iz = np.interp(max_dist, [p0[0], p1[0]], [p0[2], p1[2]])
        pts = np.concatenate([pts, [[max_dist, iy, iz]]], 0)
    pts = pts[pts[:, 0] >= 0]
    if pts.shape[0] == 0:
        return np.empty((0, 2), np.float32)
    left = pts + np.array([0.0, -half_width, z_off])
    right = pts + np.array([0.0, half_width, z_off])
    lp, rp = project_calib(cam, left), project_calib(cam, right)
    ok = np.isfinite(lp).all(1) & np.isfinite(rp).all(1)
    if clip is not None:
        x0, y0, x1, y1 = clip
        for p in (lp, rp):
            ok &= (p[:, 0] >= x0) & (p[:, 0] <= x1) & (p[:, 1] >= y0) & (p[:, 1] <= y1)
    lp, rp = lp[ok], rp[ok]
    if lp.shape[0] < 2:
        return np.empty((0, 2), np.float32)
    if not allow_invert:  # 上坡時路徑在畫面上往回折，只留單調往上的部分
        keep = lp[:, 1] == np.minimum.accumulate(lp[:, 1])
        lp, rp = lp[keep], rp[keep]
        if lp.shape[0] < 2:
            return np.empty((0, 2), np.float32)
    return np.vstack([lp, rp[::-1]]).astype(np.float32)


def _blend_poly(img: np.ndarray, poly: np.ndarray, rgba_rows: np.ndarray | tuple, shift: int = 4) -> None:
    """在 img（BGR）上以 alpha 混色填多邊形。rgba_rows：固定 (r,g,b,a) 或每列 (H, 4)。"""
    if poly.shape[0] < 3:
        return
    H, W = img.shape[:2]
    x0 = max(int(np.floor(poly[:, 0].min())), 0)
    x1 = min(int(np.ceil(poly[:, 0].max())) + 1, W)
    y0 = max(int(np.floor(poly[:, 1].min())), 0)
    y1 = min(int(np.ceil(poly[:, 1].max())) + 1, H)
    if x1 <= x0 or y1 <= y0:
        return
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    pts = np.round((poly - [x0, y0]) * (1 << shift)).astype(np.int32)
    cv2.fillPoly(mask, [pts], 255, lineType=cv2.LINE_AA, shift=shift)
    region = img[y0:y1, x0:x1].astype(np.float32)
    m = mask.astype(np.float32) / 255.0
    rgba = np.asarray(rgba_rows, dtype=np.float32)
    if rgba.ndim == 1:
        a = m * (rgba[3] / 255.0)
        bgr = rgba[[2, 1, 0]][None, None, :]
    else:
        rows = rgba[y0:y1]
        a = m * (rows[:, 3:4] / 255.0)
        bgr = rows[:, None, [2, 1, 0]]
    region += (bgr - region) * a[..., None]
    img[y0:y1, x0:x1] = np.clip(region, 0, 255).astype(np.uint8)


def _stock_gradient(H: int) -> np.ndarray:
    t = 1.0 - (np.arange(H) + 0.5) / H
    return np.stack([np.interp(t, _STOCK_STOPS, _STOCK_RGBA[:, k]) for k in range(4)], 1)


def _accel_gradient(H: int, path_poly: np.ndarray, n_left: int, accel_x: np.ndarray) -> np.ndarray | None:
    """openpilot _update_path_gradient：沿路徑依加速度決定色相（HSL），透明度依畫面高度。"""
    ys = path_poly[:n_left, 1]
    n = min(len(ys), len(accel_x))
    if n < 2:
        return None
    ts, cols = [], []
    for i in range(n):
        t = 1.0 - ys[i] / H
        hue = np.clip(60 + accel_x[i] * 35, 0, 120) / 360.0
        sat = min(abs(accel_x[i] * 1.5), 1.0)
        light = np.interp(sat, [0.0, 1.0], [0.95, 0.62])
        alpha = np.interp(t, [0.75 / 2.0, 0.75], [0.4, 0.0])
        r, g, b = colorsys.hls_to_rgb(hue, light, sat)
        ts.append(t)
        cols.append([r * 255, g * 255, b * 255, alpha * 255])
    ts, cols = np.array(ts), np.array(cols)
    order = np.argsort(ts)
    ts, cols = ts[order], cols[order]
    trow = 1.0 - (np.arange(H) + 0.5) / H
    return np.stack([np.interp(trow, ts, cols[:, k]) for k in range(4)], 1)


def _chevron(img: np.ndarray, pt: tuple[float, float], d_rel: float, v_rel: float, scale: float) -> None:
    """openpilot _update_lead_vehicle / _draw_lead_indicator。"""
    H, W = img.shape[:2]
    fill_alpha = 0.0
    if d_rel < 40.0:
        fill_alpha = 255 * (1.0 - d_rel / 40.0)
        if v_rel < 0:
            fill_alpha += 255 * (-v_rel / 10.0)
        fill_alpha = min(fill_alpha, 255)
    sz = float(np.clip((25 * 30) / (d_rel / 3 + 30), 15.0, 30.0)) * 2.35 * scale
    x = float(np.clip(pt[0], 0.0, W - sz / 2))
    y = min(float(pt[1]), H - sz * 0.6)
    g_xo, g_yo = sz / 5, sz / 10
    glow = np.array([[x + sz * 1.35 + g_xo, y + sz + g_yo], [x, y - g_yo], [x - sz * 1.35 - g_xo, y + sz + g_yo]])
    chev = np.array([[x + sz * 1.25, y + sz], [x, y], [x - sz * 1.25, y + sz]])
    _blend_poly(img, glow, (218, 202, 37, 255))
    _blend_poly(img, chev, (201, 34, 49, fill_alpha))


def _text(img: np.ndarray, lines: list[str], org: tuple[int, int], scale: float) -> None:
    fs = 0.5 * scale
    th = max(1, int(round(scale)))
    lh = int(22 * scale)
    w = max(cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, fs, th)[0][0] for s in lines) + int(12 * scale)
    x, y = org
    y1 = y + lh * len(lines) + 8 * scale
    _blend_poly(img, np.array([[x, y], [x + w, y], [x + w, y1], [x, y1]], dtype=np.float32), (0, 0, 0, 140))
    for i, s in enumerate(lines):
        cv2.putText(img, s, (x + int(6 * scale), y + lh * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th,
                    cv2.LINE_AA)


def _curvature_bar(img: np.ndarray, curvature: float, scale: float, full_scale: float = 0.02) -> None:
    """畫面下方的曲率條：左轉往左長、右轉往右長（滿格 = full_scale 1/m，即半徑 50 m）。"""
    H, W = img.shape[:2]
    cx, y = W // 2, H - int(18 * scale)
    half = int(W * 0.18)
    hh = max(3, int(5 * scale))
    cv2.rectangle(img, (cx - half, y - hh), (cx + half, y + hh), (40, 40, 40), -1)
    frac = float(np.clip(curvature / full_scale, -1, 1))
    end = int(cx - frac * half)  # 左正 → 往左（畫面 u 減少）
    color = (80, 220, 80) if abs(frac) < 0.99 else (60, 60, 255)
    cv2.rectangle(img, (min(cx, end), y - hh), (max(cx, end), y + hh), color, -1)
    cv2.line(img, (cx, y - 2 * hh), (cx, y + 2 * hh), (255, 255, 255), max(1, int(scale)))
    label = f"{'L' if curvature > 0 else 'R'} {abs(curvature):.4f}/m"
    cv2.putText(img, label, (cx + half + int(8 * scale), y + hh), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * scale,
                (255, 255, 255), max(1, int(scale)), cv2.LINE_AA)


def draw_overlay(
    img_bgr: np.ndarray,
    result: "OPResult",
    cam: CameraModel,
    *,
    path_style: str = "accel",
    lane_half_width_m: float = 0.05,
    show_hud: bool = True,
    show_views: bool = False,
    show_horizon: bool = False,
    hud_extra: list[str] | None = None,
    hud_org: tuple[float, float] = (10.0, 10.0),
) -> np.ndarray:
    """把 OPResult 畫在 img_bgr（來源影格，任何解析度）上，回傳同一個陣列。

    show_views：畫出模型 narrow（青）/ wide（黃）視角在原圖上的取景框；show_horizon：calib 地平線。
    """
    H, W = img_bgr.shape[:2]
    cam_img = cam.scaled(W, H)
    scale = H / 720.0
    h = cam.height_m
    clip = (-500.0 * scale, -500.0 * scale, W + 500.0 * scale, H + 500.0 * scale)

    # ego → calib（openpilot UI 直接用 calib 座標畫）
    path_c = ego_to_calib(result.plan_xyz, 0.0)  # 路徑：相機軌跡（z_off = height 再往下畫到路面）
    lanes_c = ego_to_calib(np.concatenate([result.lane_lines, result.lane_lines_z[..., None]], -1), h)
    edges_c = ego_to_calib(np.concatenate([result.road_edges, result.road_edges_z[..., None]], -1), h)

    path_x = path_c[:, 0]
    max_dist = float(np.clip(path_x[-1], MIN_DRAW_DISTANCE, MAX_DRAW_DISTANCE))
    max_idx = _path_length_idx(lanes_c[0, :, 0], max_dist)

    if show_views:
        for v, color in ((1, (0, 220, 255)), (0, (255, 220, 0))):
            pts = model_view_outline(cam_img, v)
            if np.isfinite(pts).all():
                cv2.polylines(img_bgr, [np.round(pts).astype(np.int32)], True, color, max(1, int(scale)), cv2.LINE_AA)
    if show_horizon:
        hz = horizon_line(cam_img)
        hz = hz[np.isfinite(hz).all(1)]
        if len(hz) >= 2:
            cv2.polylines(img_bgr, [np.round(hz).astype(np.int32)], False, (255, 0, 255), max(1, int(scale)), cv2.LINE_AA)

    # 車道線與路緣
    for i in range(lanes_c.shape[0]):
        prob = float(result.lane_line_probs[i])
        poly = _line_polygon(cam_img, lanes_c[i], lane_half_width_m * max(prob, 0.2), 0.0, max_idx, max_dist, clip=clip)
        _blend_poly(img_bgr, poly, (255, 255, 255, 255 * float(np.clip(prob, 0.0, 0.7))))
    for i in range(edges_c.shape[0]):
        alpha = float(np.clip(1.0 - result.road_edge_stds[i], 0.0, 1.0))
        poly = _line_polygon(cam_img, edges_c[i], lane_half_width_m, 0.0, max_idx, max_dist, clip=clip)
        _blend_poly(img_bgr, poly, (255, 0, 0, 255 * alpha))

    # 路徑（有前車就停在前車前）
    lead = result.lead
    pmax = max_dist
    if lead is not None:
        lead_d = float(lead.x[0]) * 2.0
        pmax = float(np.clip(lead_d - min(lead_d * 0.35, 10.0), 0.0, max_dist))
    pidx = _path_length_idx(path_x, pmax)
    poly = _line_polygon(cam_img, path_c, PATH_HALF_WIDTH, h, pidx, pmax, allow_invert=False, clip=clip)
    if poly.shape[0] >= 4:
        grad = None
        if path_style == "accel":
            grad = _accel_gradient(H, poly, poly.shape[0] // 2, result.plan_a[:, 0])
        _blend_poly(img_bgr, poly, grad if grad is not None else _stock_gradient(H))

    # 前車
    if lead is not None:
        d = float(lead.x[0])
        idx = _path_length_idx(path_x, d)
        z = path_c[idx, 2] if idx < len(path_c) else 0.0
        pt = project_calib(cam_img, np.array([[d, -float(lead.y[0]), z + h]]))[0]
        if np.isfinite(pt).all():
            _chevron(img_bgr, (pt[0], pt[1]), d, float(lead.v[0]) - result.v_ego, scale)

    if show_hud:
        lr = "L" if result.desired_curvature > 0 else "R"
        lanes = " ".join(f"{p:.2f}" for p in result.lane_line_probs)
        line1 = f"curv {result.desired_curvature:+.4f}/m ({lr})  a {result.desired_accel:+.2f} m/s2"
        if result.should_stop:
            line1 += "  STOP"
        line2 = (f"v {result.v_ego * 3.6:5.1f} km/h ({result.v_ego_source})  pose_v {result.pose_v[0] * 3.6:5.1f}"
                 f"  yaw {np.degrees(result.pose_w[2]):+5.1f} deg/s")
        line3 = f"conf {result.confidence_class} {result.confidence:.2f}  lanes {lanes}"
        if lead is not None:
            line3 += f"  lead {lead.x[0]:.0f} m"
        line4 = f"pre {result.preprocess_ms:.1f} ms  model {result.inference_ms:.1f} ms"
        if result.warming_up:
            line4 += "  WARMUP"
        lines = [line1, line2, line3, line4]
        if hud_extra:
            lines += hud_extra
        # hud_org 以 720p 為基準（左上角）；drive.py 的 HUD 左上角有狀態文字 → 由呼叫端往下挪
        _text(img_bgr, lines, (int(hud_org[0] * scale), int(hud_org[1] * scale)), scale)
        _curvature_bar(img_bgr, result.desired_curvature, scale)
    return img_bgr


def draw_model_inputs(new_img: np.ndarray) -> np.ndarray:
    """把 new_img (2, 6, 128, 256) 還原成兩張 512×256 BGR 並排（除錯用：看模型實際看到什麼）。"""
    outs = []
    for v in range(new_img.shape[0]):
        c = new_img[v]
        y = np.empty((256, 512), np.uint8)
        y[0::2, 0::2], y[1::2, 0::2], y[0::2, 1::2], y[1::2, 1::2] = c[0], c[1], c[2], c[3]
        i420 = np.concatenate([y.reshape(-1), c[4].reshape(-1), c[5].reshape(-1)]).reshape(384, 512)
        outs.append(cv2.cvtColor(i420, cv2.COLOR_YUV2BGR_I420))
    return np.concatenate(outs, axis=0)


def summarize(result: "OPResult") -> dict[str, Any]:
    """單行記錄用的摘要。"""
    return {
        "step": result.step,
        "curv": round(result.desired_curvature, 5),
        "accel": round(result.desired_accel, 3),
        "v": round(result.v_ego, 2),
        "pose_v": round(float(result.pose_v[0]), 2),
        "yaw_rate": round(float(result.pose_w[2]), 4),
        "conf": result.confidence_class,
        "conf_score": round(result.confidence_score, 4),
        "lanes": [round(float(p), 2) for p in result.lane_line_probs],
        "ms": round(result.inference_ms, 2),
    }
