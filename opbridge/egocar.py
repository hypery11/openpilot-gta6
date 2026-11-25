#!/usr/bin/env python3
"""在追尾鏡頭畫面裡找自己的車（YOLO）→ 虛擬相機的自車遮擋框。

GTA6 的追尾鏡頭依車型決定高度、距離，車身大小也不同：固定的 3D 盒子（VirtualCamera.EGO_BOXES）
對高的車（廂型車、貨車）會漏掉車頂 → 車頂被投影成前方路面上的一大塊「障礙物」；對矮的車又遮太多
→ 車頭前 7–18 m 的真實路面（和近距前車的下半部）被歷史畫面取代。
自己的車 = 畫面下方正中間、一直在那裡的那台大車：取最近幾秒偵測框的分位數，再留一點邊。
只在往前開（> 2 m/s）時取樣：停著的時候鏡頭可能甩到車頭前方（框會錯），R3 倒車時鏡頭朝後也不算。

  python -m opbridge.egocar logs/opbridge_XXXX [...]   # 對錄影跑一遍，印出每台車量到的框
"""

from __future__ import annotations

import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

Rect = tuple[float, float, float, float]  # 正規化 (x0, y0, x1, y1)
VEHICLES = ("car", "truck", "bus")


@dataclass
class EgoFinderConfig:
    window: int = 12  # 保留幾個偵測框（每 0.5 s 一次 ≈ 6 s：換車後幾秒內跟上）
    min_n: int = 4  # 至少幾個一致的框才給答案
    max_age_s: float = 20.0
    conf: float = 0.25
    cx_tol: float = 0.12  # 框中心離畫面中線多遠以內（轉彎時鏡頭會甩一點）
    bottom_min: float = 0.68  # 框底至少到畫面這麼下面（前車、對向車的框底都在地平線附近）
    width_range: tuple[float, float] = (0.07, 0.45)
    top_min: float = 0.30  # 框頂不會高過這裡（地平線在 0.29 附近；再高就是合併到別的東西了）
    agree_iou: float = 0.5  # 和中位數框的 IoU 低於這個當離群值（例：跟旁邊車道的車框在一起）
    q_lo: float = 0.2  # 外緣取分位數（偏保守：轉彎時鏡頭甩動的框也要蓋到）
    margin_x: float = 0.02  # 再往外留的邊（後照鏡、天線、偵測框誤差）
    margin_top: float = 0.03
    margin_bottom: float = 0.02
    change_min: float = 0.008  # 任一邊動超過這麼多才重建虛擬相機的表
    v_min: float = 2.0  # 往前開才取樣（m/s）


def iou(a: Rect, b: Rect) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def pick_ego(dets, w: int, h: int, cfg: EgoFinderConfig) -> Rect | None:
    """偵測結果裡最像自己車的框（正規化）；沒有則 None。"""
    best: Rect | None = None
    for d in dets:
        if d.name not in VEHICLES or d.conf < cfg.conf:
            continue
        x0, y0, x1, y1 = (float(v) for v in d.xyxy)
        r = (x0 / w, y0 / h, x1 / w, y1 / h)
        bw = r[2] - r[0]
        if abs(0.5 * (r[0] + r[2]) - 0.5) > cfg.cx_tol or r[3] < cfg.bottom_min or r[1] < cfg.top_min:
            continue
        if not cfg.width_range[0] <= bw <= cfg.width_range[1]:
            continue
        if best is None or bw * (r[3] - r[1]) > (best[2] - best[0]) * (best[3] - best[1]):
            best = r
    return best


def _riding(persons: list, bikes: list) -> bool:
    """騎機車／腳踏車：人的正下方有一台跟人水平重疊、車底比腳低的兩輪車（2026-11-22 跨海大橋：騎機車被當成步行，
    機車的框只有畫面寬 6%，不算「車」）。persons：(腳 y1, x0, x1)；bikes：(x0, y0, x1, y1)，都是正規化座標。"""
    for py1, px0, px1 in persons:
        for bx0, by0, bx1, by1 in bikes:
            overlap = min(px1, bx1) - max(px0, bx0)
            if overlap > 0.5 * min(px1 - px0, bx1 - bx0) and by1 >= py1 - 0.02 and by0 < py1:
                return True
    return False


def riding(dets, w: int, h: int) -> bool:
    """玩家騎在機車／腳踏車上（畫面中央的人＋正下方的兩輪車）。機車太窄，pick_ego 找不到「自己的車」，
    run.py 從步行回到車上要靠這個。"""
    persons, bikes = [], []
    for d in dets:
        x0, y0, x1, y1 = (float(v) for v in d.xyxy)
        cx, cy = 0.5 * (x0 + x1) / w, 0.5 * (y0 + y1) / h
        if d.name == "person" and 0.25 < cx < 0.78 and 0.35 < cy < 0.95 and (y1 - y0) / h > 0.2 and d.conf > 0.5:
            persons.append((y1 / h, x0 / w, x1 / w))
        if d.name in ("motorcycle", "bicycle") and d.conf > 0.3:
            bikes.append((x0 / w, y0 / h, x1 / w, y1 / h))
    return _riding(persons, bikes)


def near_traffic(dets, w: int, h: int, ego: Rect | None = None, conf: float = 0.35) -> int:
    """追尾鏡頭裡、自己的車以外，近處（框寬 > 12% 畫面或框底低於 62%，大約 15 m 內）有幾台車。
    用途：K 字迴轉前確認旁邊沒車（2026-11-22 第九十三輪：吊橋上排隊時導航改道、路線跑到車後 → 在車流裡
    K 字迴轉，倒車撞到旁邊的廂型車，司機下車把主角拖出來打）。"""
    n = 0
    for d in dets:
        if d.name not in VEHICLES or d.conf < conf:
            continue
        x0, y0, x1, y1 = (float(v) for v in d.xyxy)
        r = (x0 / w, y0 / h, x1 / w, y1 / h)
        if ego is not None and iou(r, ego) > 0.4:
            continue
        if r[2] - r[0] > 0.12 or r[3] > 0.62:
            n += 1
    return n


def on_foot(dets, w: int, h: int) -> bool:
    """追尾鏡頭下玩家在畫面中央：中間有一個大的「人」、而且沒有一台大車蓋住中央 → 玩家在車外（步行）。
    （同 tools/get_car.py；2026-11-20 實測：被原車主搶回車後 run.py 還在送方向、按 R3（步行時 = 蹲下））
    人站在車子前面（腳比車底更靠近鏡頭）也算步行：重生點常常就停著車（2026-11-21 第七十七輪：死亡重生在一台
    大貨車前面，中間有人也有車 → 一直當成在車上）。步行時鏡頭會把人放在中間偏右（cx 到 0.75），範圍放寬。
    在車上時看得到的「人」是後車窗裡的駕駛：框在自己的車框裡面，腳（框底）比車底高。"""
    persons, cars, bikes = [], [], []
    for d in dets:
        x0, y0, x1, y1 = (float(v) for v in d.xyxy)
        cx, cy = 0.5 * (x0 + x1) / w, 0.5 * (y0 + y1) / h
        if d.name == "person" and 0.25 < cx < 0.78 and 0.35 < cy < 0.95 and (y1 - y0) / h > 0.25 and d.conf > 0.5:
            persons.append((y1 / h, x0 / w, x1 / w))
        if d.name in VEHICLES and 0.3 < cx < 0.7 and 0.35 < cy < 0.95 and (x1 - x0) / w > 0.2:
            cars.append(y1 / h)
        if d.name in ("motorcycle", "bicycle") and d.conf > 0.3:
            bikes.append((x0 / w, y0 / h, x1 / w, y1 / h))
    if not persons:
        return False
    if _riding(persons, bikes):
        return False
    if not cars:
        return True
    return max(p[0] for p in persons) > max(cars) + 0.03  # 人的腳比車底更靠近鏡頭：人在車前面


class EgoCarFinder:
    def __init__(self, cfg: EgoFinderConfig | None = None, detector=None) -> None:
        self.cfg = cfg or EgoFinderConfig()
        self._det = detector
        self.boxes: deque[tuple[float, Rect]] = deque(maxlen=self.cfg.window)
        self.n_seen = 0
        self.n_miss = 0

    @property
    def detector(self):
        if self._det is None:
            from opgta6.vision.detector import ObjectDetector

            self._det = ObjectDetector(conf=min(0.3, self.cfg.conf))
        return self._det

    def observe(self, t: float, bgr: np.ndarray) -> Rect | None:
        h, w = bgr.shape[:2]
        r = pick_ego(self.detector.detect(bgr), w, h, self.cfg)
        self.add(t, r)
        return r

    def add(self, t: float, r: Rect | None) -> None:
        if r is None:
            self.n_miss += 1
            return
        self.n_seen += 1
        self.boxes.append((t, r))

    def estimate(self, now: float) -> Rect | None:
        """最近的框 → 遮擋框（含邊）；不夠多或不一致則 None（維持目前的遮擋）。"""
        c = self.cfg
        rs = [r for t, r in self.boxes if now - t <= c.max_age_s]
        if len(rs) < c.min_n:
            return None
        a = np.array(rs)
        med = tuple(float(x) for x in np.median(a, axis=0))
        keep = np.array([iou(r, med) >= c.agree_iou for r in rs])
        if keep.sum() < c.min_n:
            return None
        a = a[keep]
        x0, y0 = (float(np.quantile(a[:, i], c.q_lo)) for i in (0, 1))
        x1, y1 = (float(np.quantile(a[:, i], 1.0 - c.q_lo)) for i in (2, 3))
        return (max(0.0, x0 - c.margin_x), max(0.0, y0 - c.margin_top), min(1.0, x1 + c.margin_x),
                min(1.0, y1 + c.margin_bottom))

    def changed(self, new: Rect | None, cur: Rect | None) -> bool:
        if new is None:
            return False
        if cur is None:
            return True
        return max(abs(a - b) for a, b in zip(new, cur)) > self.cfg.change_min


def fmt(r: Rect | None) -> str:
    return "boxes" if r is None else f"x {r[0]:.3f}-{r[2]:.3f} y {r[1]:.3f}-{r[3]:.3f}"


def main(argv: list[str]) -> None:
    import cv2

    finder = EgoCarFinder()
    for d in argv:
        p = Path(d)
        f = next((p / n for n in ("frames.mp4", "frames.mkv") if (p / n).exists()), None)
        if f is None:
            print(f"{d}: no frames.mp4/mkv")
            continue
        finder.boxes.clear()
        finder.n_seen = finder.n_miss = 0
        import json

        meta = [json.loads(line) for line in open(p / "frames.jsonl")] if (p / "frames.jsonl").exists() else []
        cap = cv2.VideoCapture(str(f))
        i, rect = 0, None
        while True:
            ok = cap.grab()
            if not ok:
                break
            v = (meta[i].get("v") if i < len(meta) else None) if meta else finder.cfg.v_min
            if i % 10 == 0 and v is not None and v >= finder.cfg.v_min:  # 20 fps → 每 0.5 s（同 run.py）
                ok, bgr = cap.retrieve()
                if ok:
                    finder.observe(i / 20.0, bgr)
                    rect = finder.estimate(i / 20.0) or rect
            i += 1
        print(f"{p.name}: frames {i}, ego seen {finder.n_seen}/{finder.n_seen + finder.n_miss} -> {fmt(rect)}")


if __name__ == "__main__":
    main(sys.argv[1:])
