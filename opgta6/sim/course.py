"""賽道幾何：由直線與圓弧組成的封閉路線，含車道配置、取樣與座標投影。

座標系：世界座標 x 向東、y 向北（公尺），航向角逆時針為正（rad）。
路線座標 (s, d)：s 為沿中心線（雙黃線）的距離，d 為相對中心線的橫向位移（左正）。
右側通行：我方（s 增加方向）的兩條車道在中心線右側（d < 0），對向車道在左側。
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field

import numpy as np

TWO_PI = 2.0 * math.pi


def wrap_angle(a: float) -> float:
    """把角度包到 [-π, π)。"""
    return (a + math.pi) % TWO_PI - math.pi


@dataclass(frozen=True)
class RoadLayout:
    """道路橫斷面（全線相同）。橫向位置一律相對中心線，左正。"""

    lane_width: float = 3.5
    lanes_per_dir: int = 2
    shoulder: float = 0.5  # 白色邊線外的柏油路肩
    sidewalk_width: float = 2.0  # 路肩外的人行道（再往外是草地）
    line_width: float = 0.15  # 標線寬
    yellow_offset: float = 0.15  # 雙黃線：兩條黃線中心分別在 ±0.15 m
    dash_len: float = 3.0  # 白虛線：線段 3 m、間隔 9 m（約 MUTCD 10 ft／30 ft）
    dash_gap: float = 9.0

    @property
    def half_width(self) -> float:
        """白色邊線中心到中心線的距離（7.0 m）。"""
        return self.lane_width * self.lanes_per_dir

    @property
    def paved_half_width(self) -> float:
        """柏油邊緣（含路肩）到中心線的距離（7.5 m）。"""
        return self.half_width + self.shoulder

    @property
    def sidewalk_outer(self) -> float:
        return self.paved_half_width + self.sidewalk_width

    def lane_center(self, lane: int, direction: int = 1) -> float:
        """車道中心的橫向位置。lane 0 = 最右（外側）車道；direction=+1 我方、-1 對向。"""
        d = self.half_width - (lane + 0.5) * self.lane_width
        return -d if direction > 0 else d

    @property
    def right_lane_center(self) -> float:
        """我方最右車道中心（-5.25 m）：真值橫向偏移的基準。"""
        return self.lane_center(0, 1)

    @property
    def travel_center(self) -> float:
        """我方行車方向兩車道合起來的中心（-3.5 m）：小地圖 GPS 路線畫在這裡。"""
        return -0.5 * self.half_width

    def solid_white_offsets(self) -> list[float]:
        return [-self.half_width, self.half_width]

    def dashed_white_offsets(self) -> list[float]:
        """同向車道之間的白虛線（兩側各 lanes_per_dir-1 條）。"""
        out = []
        for k in range(1, self.lanes_per_dir):
            out += [-k * self.lane_width, k * self.lane_width]
        return out

    def yellow_offsets(self) -> list[float]:
        return [-self.yellow_offset, self.yellow_offset]


@dataclass(frozen=True)
class Segment:
    """一段直線（curvature == 0）或圓弧。所有欄位皆為起點值。"""

    s0: float
    length: float
    curvature: float
    x0: float
    y0: float
    psi0: float

    @property
    def s1(self) -> float:
        return self.s0 + self.length

    @property
    def is_arc(self) -> bool:
        return self.curvature != 0.0

    def pose(self, u: float) -> tuple[float, float, float]:
        """段內距離 u 處的中心線 (x, y, 航向)。"""
        k = self.curvature
        if k == 0.0:
            return self.x0 + u * math.cos(self.psi0), self.y0 + u * math.sin(self.psi0), self.psi0
        psi = self.psi0 + k * u
        return (
            self.x0 + (math.sin(psi) - math.sin(self.psi0)) / k,
            self.y0 - (math.cos(psi) - math.cos(self.psi0)) / k,
            psi,
        )

    def pose_array(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        k = self.curvature
        if k == 0.0:
            c, s = math.cos(self.psi0), math.sin(self.psi0)
            return self.x0 + u * c, self.y0 + u * s, np.full_like(u, self.psi0)
        psi = self.psi0 + k * u
        return (
            self.x0 + (np.sin(psi) - math.sin(self.psi0)) / k,
            self.y0 - (np.cos(psi) - math.cos(self.psi0)) / k,
            psi,
        )

    def nearest(self, x: float, y: float) -> tuple[float, float]:
        """點 (x, y) 在本段上的最近點：回傳（段內距離 u（已夾在 [0, length]），距離²）。"""
        k = self.curvature
        if k == 0.0:
            c, s = math.cos(self.psi0), math.sin(self.psi0)
            u = (x - self.x0) * c + (y - self.y0) * s
        else:
            r = 1.0 / k
            cx = self.x0 - r * math.sin(self.psi0)
            cy = self.y0 + r * math.cos(self.psi0)
            # 繞圓心的極角 α(u) = ψ(u) - sign(k)·π/2，且 dα/du = k
            alpha = math.atan2(y - cy, x - cx)
            umid = 0.5 * self.length
            alpha_mid = self.psi0 + k * umid - math.copysign(0.5 * math.pi, k)
            u = umid + wrap_angle(alpha - alpha_mid) / k
        u = min(max(u, 0.0), self.length)
        px, py, _ = self.pose(u)
        return u, (x - px) ** 2 + (y - py) ** 2


@dataclass
class CourseSamples:
    """沿中心線等距取樣（封閉，最後一點不重複第一點）。"""

    s: np.ndarray
    x: np.ndarray
    y: np.ndarray
    psi: np.ndarray
    kappa: np.ndarray

    @property
    def nx(self) -> np.ndarray:
        """左法向量 x 分量。"""
        return -np.sin(self.psi)

    @property
    def ny(self) -> np.ndarray:
        return np.cos(self.psi)

    def offset(self, d: float) -> tuple[np.ndarray, np.ndarray]:
        """橫向位移 d（左正）的平行線。"""
        return self.x - d * np.sin(self.psi), self.y + d * np.cos(self.psi)


# 預設賽道設計：("line", 長度 | None) 或 ("arc", 半徑, 轉角°（左正）)。
# 兩段 None 直線的長度由封閉條件自動求解（主直線約 1003 m、北向直線約 153 m）。
# 總轉角 +360°（逆時針一圈），全長約 4.6 km，半徑 30–300 m，左右彎都有，含三組 S 彎與一組市區連續彎。
DEFAULT_DESIGN: list[tuple] = [
    ("line", None),  # 0 起點主直線（向東）
    ("arc", 300.0, 40.0),  # 1 高速緩左彎
    ("line", 250.0),
    ("arc", 120.0, -35.0),  # 3 S 彎 #1（右→左）
    ("arc", 120.0, 35.0),
    ("line", 150.0),
    ("arc", 60.0, 50.0),  # 6 中速左彎
    ("line", None),  # 7 北向直線
    ("arc", 30.0, 90.0),  # 8 市區急左彎（R=30）
    ("line", 200.0),
    ("arc", 40.0, -90.0),  # 10 急右彎
    ("line", 100.0),
    ("arc", 40.0, 90.0),  # 12 急左彎
    ("line", 500.0),  # 13 背直線（向西）
    ("arc", 300.0, -20.0),  # 14 高速 S 彎 #2（右→直線→左）
    ("line", 120.0),
    ("arc", 300.0, 20.0),
    ("line", 200.0),
    ("arc", 200.0, 60.0),  # 18 快速左彎
    ("arc", 80.0, -50.0),  # 19 S 彎 #3（右→左）
    ("arc", 80.0, 50.0),
    ("line", 250.0),
    ("arc", 150.0, 30.0),
    ("line", 300.0),  # 23 南向直線
    ("arc", 100.0, 90.0),  # 24 回到主直線
]

# 預設起點：主直線上、第一個彎前約 350 m
DEFAULT_START_S = 650.0


@dataclass
class Course:
    """封閉賽道。"""

    segments: list[Segment]
    layout: RoadLayout = field(default_factory=RoadLayout)
    name: str = "default"

    def __post_init__(self) -> None:
        self.length = self.segments[-1].s1
        self._s0 = [seg.s0 for seg in self.segments]
        self._samples: dict[float, CourseSamples] = {}

    # ---------------- 建構 ----------------
    @classmethod
    def from_design(
        cls,
        design: list[tuple],
        start: tuple[float, float, float] = (0.0, 0.0, 0.0),
        layout: RoadLayout | None = None,
        name: str = "custom",
        min_free_len: float = 20.0,
    ) -> "Course":
        """由設計清單建立；兩段長度為 None 的直線由封閉條件（回到起點）求解。"""
        layout = layout or RoadLayout()
        psi = start[2]
        items = []  # (kind, length, curvature, psi_start)
        free = []
        turn = 0.0
        for item in design:
            if item[0] == "line":
                if item[1] is None:
                    free.append(len(items))
                    items.append(["line", 0.0, 0.0, psi])
                else:
                    items.append(["line", float(item[1]), 0.0, psi])
            elif item[0] == "arc":
                r, ang = float(item[1]), math.radians(float(item[2]))
                if r <= 0 or ang == 0:
                    raise ValueError(f"圓弧參數錯誤：{item}")
                items.append(["arc", r * abs(ang), math.copysign(1.0 / r, ang), psi])
                psi += ang
                turn += ang
            else:
                raise ValueError(f"未知路段種類：{item}")
        if abs(abs(turn) - TWO_PI) > 1e-9:
            raise ValueError(f"總轉角必須為 ±360°，目前 {math.degrees(turn):.3f}°")
        if len(free) != 2:
            raise ValueError("設計必須恰有兩段長度為 None 的直線")

        def disp(kind: str, length: float, k: float, p: float) -> tuple[float, float]:
            if k == 0.0:
                return length * math.cos(p), length * math.sin(p)
            return (math.sin(p + k * length) - math.sin(p)) / k, -(math.cos(p + k * length) - math.cos(p)) / k

        dx = dy = 0.0
        for i, (kind, length, k, p) in enumerate(items):
            if i not in free:
                ex, ey = disp(kind, length, k, p)
                dx, dy = dx + ex, dy + ey
        a, b = free
        u1 = (math.cos(items[a][3]), math.sin(items[a][3]))
        u2 = (math.cos(items[b][3]), math.sin(items[b][3]))
        det = u1[0] * u2[1] - u1[1] * u2[0]
        if abs(det) < 1e-6:
            raise ValueError("兩段自由直線平行，無法求解封閉")
        l1 = (-dx * u2[1] + dy * u2[0]) / det
        l2 = (u1[0] * -dy - u1[1] * -dx) / det
        if l1 < min_free_len or l2 < min_free_len:
            raise ValueError(f"封閉解不合理：自由直線長度 {l1:.1f} m、{l2:.1f} m")
        items[a][1], items[b][1] = l1, l2

        segs = []
        x, y, s = start[0], start[1], 0.0
        for kind, length, k, p in items:
            seg = Segment(s, length, k, x, y, p)
            segs.append(seg)
            x, y, _ = seg.pose(length)
            s += length
        return cls(segs, layout, name)

    @classmethod
    def default(cls, layout: RoadLayout | None = None) -> "Course":
        return cls.from_design(DEFAULT_DESIGN, layout=layout, name="default")

    # ---------------- 查詢 ----------------
    def wrap_s(self, s: float) -> float:
        return s % self.length

    def segment_index(self, s: float) -> int:
        s = s % self.length
        return max(0, bisect.bisect_right(self._s0, s) - 1)

    def pose(self, s: float, d: float = 0.0) -> tuple[float, float, float]:
        """路線座標 (s, d) → 世界 (x, y, 道路航向)。"""
        s = s % self.length
        seg = self.segments[self.segment_index(s)]
        x, y, psi = seg.pose(s - seg.s0)
        if d:
            x -= d * math.sin(psi)
            y += d * math.cos(psi)
        return x, y, psi

    def heading(self, s: float) -> float:
        return self.pose(s)[2]

    def curvature(self, s: float) -> float:
        return self.segments[self.segment_index(s)].curvature

    def project(self, x: float, y: float, s_hint: float | None = None, search_m: float = 60.0) -> tuple[float, float]:
        """世界座標 → 路線座標 (s, d)。有 s_hint 時只搜尋附近路段（找不到合理解才全域搜尋）。"""
        n = len(self.segments)
        if s_hint is None:
            cand = range(n)
        else:
            i0 = self.segment_index(s_hint)
            lo = self.segment_index(s_hint - search_m)
            hi = self.segment_index(s_hint + search_m)
            cand = {i0, lo, hi, (i0 - 1) % n, (i0 + 1) % n}
            j = lo
            for _ in range(n):
                if j == hi:
                    break
                cand.add(j)
                j = (j + 1) % n
        best = None
        for i in cand:
            seg = self.segments[i]
            u, d2 = seg.nearest(x, y)
            if best is None or d2 < best[0]:
                best = (d2, i, u)
        if s_hint is not None and best[0] > 30.0**2:
            return self.project(x, y, None)
        _, i, u = best
        seg = self.segments[i]
        px, py, psi = seg.pose(u)
        d = -(x - px) * math.sin(psi) + (y - py) * math.cos(psi)
        return (seg.s0 + u) % self.length, d

    def samples(self, ds: float = 2.0) -> CourseSamples:
        """沿中心線等距取樣（實際間距 = length / round(length/ds)），結果快取。"""
        if ds in self._samples:
            return self._samples[ds]
        n = max(8, int(round(self.length / ds)))
        s = np.arange(n) * (self.length / n)
        x = np.empty(n)
        y = np.empty(n)
        psi = np.empty(n)
        kappa = np.empty(n)
        idx = np.searchsorted(np.asarray(self._s0), s, side="right") - 1
        for i, seg in enumerate(self.segments):
            m = idx == i
            if m.any():
                xs, ys, ps = seg.pose_array(s[m] - seg.s0)
                x[m], y[m], psi[m], kappa[m] = xs, ys, ps, seg.curvature
        cs = CourseSamples(s, x, y, psi, kappa)
        self._samples[ds] = cs
        return cs

    def bounds(self, margin: float = 0.0) -> tuple[float, float, float, float]:
        cs = self.samples(2.0)
        return cs.x.min() - margin, cs.y.min() - margin, cs.x.max() + margin, cs.y.max() + margin

    def describe(self) -> str:
        lines = [f"賽道 {self.name}：全長 {self.length:.0f} m、{len(self.segments)} 段"]
        for seg in self.segments:
            if seg.is_arc:
                lines.append(
                    f"  s={seg.s0:7.1f}  圓弧 R={1 / abs(seg.curvature):5.0f} m "
                    f"{'左' if seg.curvature > 0 else '右'} {math.degrees(seg.length * abs(seg.curvature)):5.1f}°"
                )
            else:
                lines.append(f"  s={seg.s0:7.1f}  直線 {seg.length:6.1f} m")
        return "\n".join(lines)
