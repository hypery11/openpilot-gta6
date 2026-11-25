#!/usr/bin/env python3
"""opbridge 的 HUD：把 openpilot 看到的東西畫回遊戲畫面（追尾鏡頭），給人監看。

run.py 每 0.1 s 用 UDP（127.0.0.1:HUD_PORT）送一包 JSON 狀態：模型的車道線／路緣／行駛路徑、前車、AEB、
接合狀態、原因；tools/rp_view.py 收到就畫在畫面上（沒收到 = 只顯示原畫面）。畫面文字一律英文。

座標：模型輸出在虛擬相機的 device frame（x 前、y 右、z 下，原點 = 虛擬相機）→ 車身 → 追尾鏡頭（俯角 = 線上校正值）。
"""

from __future__ import annotations

import json
import math
import socket
import threading
import time

import cv2
import numpy as np

HUD_PORT = 47110
VIEW_PORT = 47111  # openpilot 實際看到的畫面（虛擬相機）的縮圖 JPEG
ADVISOR_PORT = 47112  # 同一包 HUD 狀態給外接的顧問程式（選用，不在公開版本裡）
ADVICE_PORT = 47113  # 外接顧問 → tools/rp_view.py：最新的建議（文字＋軌跡）
GREEN, WHITE, GRAY, RED, ORANGE, YELLOW = (80, 220, 80), (240, 240, 240), (160, 160, 160), (60, 60, 230), (0, 150, 255), (0, 220, 255)


def _udp(send: bool) -> socket.socket:
    """macOS 的 UDP 預設單包上限 9216 bytes（net.inet.udp.maxdgram／預設 buffer）：加大 buffer 才送得出 > 9 KB 的包。"""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF if send else socket.SO_RCVBUF, 1 << 20)
    return s


class HudSender:
    def __init__(self, port: int = HUD_PORT) -> None:
        self.sock = _udp(True)
        self.addr = ("127.0.0.1", port)

    def send(self, pkt: dict) -> None:
        try:
            self.sock.sendto(json.dumps(pkt, separators=(",", ":")).encode(), self.addr)
        except OSError:
            pass  # 沒人在看：無所謂


class HudReceiver:
    """背景收最新一包；stale_s 內沒新包 → latest() 回 None（openpilot 沒在跑）。"""

    def __init__(self, port: int = HUD_PORT, stale_s: float = 0.6) -> None:
        self.sock = _udp(False)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", port))
        self.sock.settimeout(0.5)
        self.stale_s = stale_s
        self._pkt: dict | None = None
        self._t = 0.0
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self) -> None:
        while True:
            try:
                data, _ = self.sock.recvfrom(65536)
                self._pkt, self._t = json.loads(data), time.monotonic()
            except (OSError, ValueError):
                continue

    def latest(self) -> dict | None:
        return self._pkt if self._pkt is not None and time.monotonic() - self._t < self.stale_s else None


class ViewSender:
    """run.py → 虛擬相機縮圖（JPEG，一包 < 60 KB）。"""

    def __init__(self, port: int = VIEW_PORT) -> None:
        self.sock = _udp(True)
        self.addr = ("127.0.0.1", port)

    def send(self, bgr: np.ndarray) -> None:
        # 樹叢、草地細節多的畫面 JPEG 很大：品質一路降，還是太大就縮小一半（UDP 一包上限約 64 KB）
        small = cv2.resize(bgr, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)
        for img, q in ((bgr, 70), (bgr, 50), (bgr, 35), (small, 50), (small, 30)):
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
            if ok and len(buf) < 60000:
                try:
                    self.sock.sendto(buf.tobytes(), self.addr)
                except OSError:
                    pass
                return


class ViewReceiver:
    """背景收最新一張縮圖；stale_s 內沒有新的 → None（openpilot 沒在跑或不是虛擬相機）。"""

    def __init__(self, port: int = VIEW_PORT, stale_s: float = 1.0) -> None:
        self.sock = _udp(False)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", port))
        self.sock.settimeout(0.5)
        self.stale_s = stale_s
        self._jpg: bytes | None = None
        self._t = 0.0
        self._img: np.ndarray | None = None
        self._img_of: bytes | None = None
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self) -> None:
        while True:
            try:
                data, _ = self.sock.recvfrom(65536)
                self._jpg, self._t = data, time.monotonic()
            except OSError:
                continue

    def latest(self) -> np.ndarray | None:
        jpg = self._jpg
        if jpg is None or time.monotonic() - self._t > self.stale_s:
            return None
        if jpg is not self._img_of:
            self._img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            self._img_of = jpg
        return self._img


def view_thumbnail(y: np.ndarray, uv: np.ndarray, rows: slice, cols: slice, width: int = 640) -> np.ndarray:
    """虛擬相機（NV12 的 Y、交錯 UV 平面）→ 縮圖 BGR，並框出 openpilot 模型實際取用的範圍。"""
    bgr = cv2.cvtColor(np.vstack([y, uv]), cv2.COLOR_YUV2BGR_NV12)
    h, w = bgr.shape[:2]
    k = width / w
    small = cv2.resize(bgr, (width, int(round(h * k))), interpolation=cv2.INTER_AREA)
    cv2.rectangle(small, (int(cols.start * k), int(rows.start * k)), (int(cols.stop * k), int(rows.stop * k)),
                  (255, 220, 0), 1, cv2.LINE_AA)
    return small


def draw_view(img: np.ndarray, view: np.ndarray, frac: float = 0.34, alpha: float = 0.82) -> np.ndarray:
    """把 openpilot 看到的畫面半透明疊在右下角。"""
    h, w = img.shape[:2]
    s = w / 1280.0
    vw = int(w * frac)
    vh = int(vw * view.shape[0] / view.shape[1])
    m = int(10 * s)
    x0, y0 = w - vw - m, h - vh - m
    if x0 < 0 or y0 < 0:
        return img
    small = cv2.resize(view, (vw, vh), interpolation=cv2.INTER_AREA)
    roi = img[y0:y0 + vh, x0:x0 + vw]
    cv2.addWeighted(small, alpha, roi, 1.0 - alpha, 0, roi)
    cv2.rectangle(img, (x0, y0), (x0 + vw, y0 + vh), (230, 230, 230), 1, cv2.LINE_AA)
    _text(img, "openpilot view (virtual windshield camera)", (x0 + int(6 * s), y0 + int(16 * s)), 0.42 * s, WHITE, 1)
    return img


def project(pts: np.ndarray, pkt: dict, w: int, h: int) -> np.ndarray:
    """device frame 點（N×3：x 前、y 右、z 下，原點 = 虛擬相機）→ 追尾鏡頭影像座標（N×2，像素；鏡頭後方 → nan）。"""
    ch, vc = pkt["chase"], pkt["vcam"]
    p = math.radians(pkt["pitch"])
    f = 0.5 * w / math.tan(math.radians(ch["hfov"]) / 2)
    xc = pts[:, 0] + vc["x"] - ch["x"]
    yc = pts[:, 1]
    dc = (ch["h"] - vc["h"]) + pts[:, 2]
    fwd = xc * math.cos(p) + dc * math.sin(p)
    down = -xc * math.sin(p) + dc * math.cos(p)
    out = np.full((len(pts), 2), np.nan)
    ok = fwd > 0.5
    out[ok, 0] = w / 2 + f * yc[ok] / fwd[ok]
    out[ok, 1] = h / 2 + f * down[ok] / fwd[ok]
    return out


def _poly(img, pts, color, thick, alpha=1.0) -> None:
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < 2:
        return
    if alpha >= 0.99:
        cv2.polylines(img, [pts.astype(np.int32)], False, color, thick, cv2.LINE_AA)
        return
    ov = img.copy()
    cv2.polylines(ov, [pts.astype(np.int32)], False, color, thick, cv2.LINE_AA)
    cv2.addWeighted(ov, alpha, img, 1 - alpha, 0, img)


def _text(img, s, org, scale, color, thick=2) -> None:
    """有黑色描邊的字。描邊用「同線寬、上下左右偏一點」畫：OpenCV 的 Hershey 字型每個字的間距會隨線寬變大，
    用比較粗的線畫描邊，長字串的描邊會越來越往右偏（看起來像重影）。"""
    o = 1 if scale < 0.6 else 2
    for dx, dy in ((-o, 0), (o, 0), (0, -o), (0, o)):
        cv2.putText(img, s, (org[0] + dx, org[1] + dy), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw(img: np.ndarray, pkt: dict, debug: bool = True) -> np.ndarray:
    """在追尾鏡頭畫面（任意縮放）上畫 openpilot 的視野與狀態。就地修改並回傳 img。
    debug=False（示範影片）：不畫 YOLO 偵測框與最下面一列校正小字。"""
    h, w = img.shape[:2]
    s = w / 1280.0
    engaged = pkt.get("state") == "engaged"
    xmax = 80.0
    # 從自己的車頭開始畫（device frame 原點在車頂上的虛擬相機：從 0 畫會蓋在自己的車上）
    xmin = max(0.0, float(pkt.get("r2c", 0.0)))
    # 自己的車在路面圖層的前面：先存下自車框（追尾畫面的正規化座標），畫完路徑／車道線／前車再半透明貼回去
    car = None
    er = pkt.get("ego_rect")
    if er and len(er) == 4:
        ex0, ey0, ex1, ey1 = (int(round(er[0] * w)), int(round(er[1] * h)), int(round(er[2] * w)), int(round(er[3] * h)))
        if 0 <= ex0 < ex1 <= w and 0 <= ey0 < ey1 <= h:
            car = (ex0, ey0, img[ey0:ey1, ex0:ex1].copy())
    # 行駛路徑（模型計畫）：車寬的帶狀區域。modelV2.position 是相機原點的軌跡（z ≈ 0 = 相機高度），
    # 跟 openpilot 的 UI 一樣加上相機離地高度才會貼在路面上（model_renderer.py 的 _path_offset_z）
    path = pkt.get("path")
    if path:
        xs, ys, zs = (np.asarray(a, float) for a in path)
        zs = zs + float(pkt["vcam"]["h"])
        keep = (xs > xmin) & (xs < xmax)
        if keep.sum() >= 2:
            xs, ys, zs = xs[keep], ys[keep], zs[keep]
            left = project(np.c_[xs, ys - 0.9, zs], pkt, w, h)
            right = project(np.c_[xs, ys + 0.9, zs], pkt, w, h)
            poly = np.vstack([left, right[::-1]])
            poly = poly[np.isfinite(poly).all(axis=1)]
            if len(poly) >= 3:
                ov = img.copy()
                cv2.fillPoly(ov, [poly.astype(np.int32)], GREEN if engaged else GRAY)
                cv2.addWeighted(ov, 0.30, img, 0.70, 0, img)
    # 車道線（機率 → 透明度）與路緣
    for ln, prob in zip(pkt.get("lanes") or [], pkt.get("lane_probs") or []):
        if prob < 0.15:
            continue
        xs, ys, zs = (np.asarray(a, float) for a in ln)
        keep = (xs > xmin) & (xs < xmax)
        _poly(img, project(np.c_[xs[keep], ys[keep], zs[keep]], pkt, w, h), WHITE, max(2, int(4 * s)), min(1.0, 0.3 + prob))
    for ed, std in zip(pkt.get("edges") or [], pkt.get("edge_stds") or []):
        if std > 1.0:
            continue
        xs, ys, zs = (np.asarray(a, float) for a in ed)
        keep = (xs > xmin) & (xs < xmax)
        _poly(img, project(np.c_[xs[keep], ys[keep], zs[keep]], pkt, w, h), RED, max(2, int(3 * s)), 0.8)
    # 前車（openpilot 的 leadOne：雷達座標 → device frame 要加 radar_to_camera；yRel 左正 = −device y，
    # 跟 openpilot UI 的 _map_to_screen(d_rel, -y_rel, ...) 一樣）
    lead = pkt.get("lead")
    if lead:
        d, y = lead[0], lead[1]
        p = project(np.array([[d + pkt.get("r2c", 1.65), -y, pkt["vcam"]["h"]]]), pkt, w, h)[0]
        if np.isfinite(p).all():
            u, v = int(p[0]), int(p[1])
            sz = int(max(10, 28 * s * min(1.0, 25.0 / max(d, 5.0))))
            col = RED if d < 15 else YELLOW
            cv2.fillPoly(img, [np.array([[u, v], [u - sz, v + sz // 2], [u + sz, v + sz // 2]], np.int32)], col, cv2.LINE_AA)
            _text(img, f"{d:.0f} m", (u + sz + 4, v + sz // 2), 0.6 * s, col, 1)
    if car is not None:  # 框內的疊圖只留 45%：路徑淡淡穿過車身，車頭前方才是實的
        ex0, ey0, patch = car
        roi = img[ey0:ey0 + patch.shape[0], ex0:ex0 + patch.shape[1]]
        cv2.addWeighted(roi, 0.45, patch, 0.55, 0, roi)
    # YOLO 看到的東西（自己的車除外）：細框＋英文標籤
    for name, conf, (bx0, by0, bx1, by1) in (pkt.get("dets") or []) if debug else []:
        p0, p1 = (int(bx0 * w), int(by0 * h)), (int(bx1 * w), int(by1 * h))
        cv2.rectangle(img, p0, p1, (200, 200, 200), 1, cv2.LINE_AA)
        _text(img, f"{name} {conf:.2f}", (p0[0], max(12, p0[1] - 4)), 0.38 * s, (220, 220, 220), 1)
    # AEB 偵測框
    aeb = pkt.get("aeb")
    if aeb and aeb.get("box"):
        x0, y0, x1, y1 = aeb["box"]
        col = RED if aeb.get("mode") == "brake" else ORANGE if aeb.get("mode") == "cut" else YELLOW
        cv2.rectangle(img, (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h)), col, max(2, int(3 * s)))
        _text(img, f"{aeb.get('name', '')} {aeb.get('gap', 0):.1f} m", (int(x0 * w), max(20, int(y0 * h) - 8)), 0.6 * s, col, 1)
    # 狀態列（上方中央：左上角是 GTA 的血條、右上角是 PS5 通知、左下角是小地圖）
    st = pkt.get("state", "not_ready")
    # comma 的用語：openpilot ENGAGED／DISENGAGED（車上是綠框／灰框）；按兩下 Create 之後、openpilot 真的接上之前是 ENGAGING
    chip, ccol = {"engaged": ("openpilot ENGAGED", GREEN), "ready": ("openpilot READY", WHITE)}.get(
        st, ("openpilot NOT READY", GRAY))
    if pkt.get("assist") == "off":
        chip, ccol = "openpilot DISENGAGED", GRAY
    elif pkt.get("assist") == "on" and st != "engaged":
        chip, ccol = "openpilot ENGAGING", YELLOW
    if pkt.get("rec"):
        ph = {"rear_wait": "obstacle behind, waiting", "rear_stop": "obstacle behind, stopping"}.get(pkt["rec"], pkt["rec"])
        chip, ccol = f"RECOVERY: {ph}", ORANGE
    elif aeb and aeb.get("mode") == "brake":
        chip, ccol = "AEB BRAKE", RED
    line2 = f"{pkt.get('v_kph', 0):.0f} km/h   set {pkt.get('set_kph', 0):.0f}"
    if lead:
        line2 += f"   lead {lead[0]:.0f} m"
    keep = pkt.get("keep")
    if keep and keep.get("phase"):
        line2 += f"   |   keep {str(keep.get('side', '')).upper()}" + (" (changing lane)" if keep["phase"] in ("signal", "changing") else "")
    nav = pkt.get("nav")
    if nav:
        d = nav.get("dist")
        ph = nav.get("phase")
        if ph == "exit":
            line2 += "   |   FOLLOWING GPS ROUTE (no lane yet)"
        else:
            label = {"turn": "TURN", "manual": "DRIVER TURN"}.get(ph, "turn")
            line2 += f"   |   {label} {str(nav.get('side', '')).upper()}" + (f" {d:.0f} m" if d is not None else "")
    reason = pkt.get("alert") or pkt.get("guard") or pkt.get("hold") or ""
    if aeb and aeb.get("mode"):
        reason = reason or f"AEB {aeb['mode']}: {aeb.get('name', '')} {aeb.get('gap', 0):.1f} m"
    foot = (f"cam pitch {pkt.get('pitch', 0):.1f} deg  |  ego mask {pkt.get('ego', '-')}  |  "
            f"speed scale {pkt.get('spd_scale', 1.0):.2f}")
    # 一列一件事，不重疊：狀態 → 車速 → 原因（有才顯示）→ 小字
    rows = [(chip, 0.8, ccol, 2, 30), (line2, 0.65, WHITE, 1, 28)]
    if reason:
        rows.append((reason[:46], 0.55, ORANGE, 1, 26))
    if pkt.get("notice"):  # 設定檔熱重載（opbridge/settings.py）：顯示幾秒
        rows.append((pkt["notice"][:60], 0.5, (255, 210, 120), 1, 24))
    if debug:
        rows.append((foot, 0.42, GRAY, 1, 20))
    pw = int(500 * s)
    ph = int((sum(r[4] for r in rows) + 12) * s)
    x0, y0 = (w - pw) // 2, int(8 * s)
    ov = img.copy()
    cv2.rectangle(ov, (x0, y0), (x0 + pw, y0 + ph), (0, 0, 0), -1)
    cv2.addWeighted(ov, 0.45, img, 0.55, 0, img)
    y = y0
    for txt, sc, col, th, dy in rows:
        y += int(dy * s)
        _text(img, txt, (x0 + int(12 * s), y), sc * s, col, th)
    return img


def draw_advice(img: np.ndarray, adv: dict, age_s: float) -> np.ndarray:
    """外接顧問最新的建議：畫面上方一條橫幅（英文）。舊的（> 30 s）不畫。"""
    if age_s > 30.0:
        return img
    h, w = img.shape[:2]
    s = w / 1280.0
    text = str(adv.get("cot") or "").replace("<NOMINAL>", "normal driving, nothing to note")
    head = f"Advisor ({age_s:.0f} s ago, nav: {adv.get('nav', '')}): "
    y0, hh = int(8 * s), int(34 * s)
    overlay = img.copy()
    cv2.rectangle(overlay, (int(8 * s), y0), (w - int(8 * s), y0 + hh), (40, 20, 0), -1)
    a = 0.7 if age_s < 10 else 0.4
    cv2.addWeighted(overlay, a, img, 1 - a, 0, img)
    msg = (head + text)[:150]
    cv2.putText(img, msg, (int(16 * s), y0 + int(23 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * s, (120, 255, 120), max(1, int(s)),
                cv2.LINE_AA)
    return img
