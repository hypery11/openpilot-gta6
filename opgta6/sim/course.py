"""Course geometry: a closed route of straights and arcs, with lane layout, sampling and coordinate projection.

Coordinates: world x east, y north (meters); heading counterclockwise positive (rad).
Route coordinates (s, d): s is the distance along the center line (double yellow), d the lateral offset from it (left positive).
Right-hand traffic: our two lanes (direction of increasing s) are right of the center line (d < 0); oncoming lanes are on the left.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field

import numpy as np

TWO_PI = 2.0 * math.pi


def wrap_angle(a: float) -> float:
    """Wrap an angle into [-pi, pi)."""
    return (a + math.pi) % TWO_PI - math.pi


@dataclass(frozen=True)
class RoadLayout:
    """Road cross-section (same along the whole course). Lateral positions are always relative to the center line, left positive."""

    lane_width: float = 3.5
    lanes_per_dir: int = 2
    shoulder: float = 0.5  # asphalt shoulder outside the white edge line
    sidewalk_width: float = 2.0  # sidewalk outside the shoulder (grass beyond it)
    line_width: float = 0.15  # marking width
    yellow_offset: float = 0.15  # double yellow: the two yellow line centers at +/-0.15 m
    dash_len: float = 3.0  # white dashes: 3 m dash, 9 m gap (about MUTCD 10 ft / 30 ft)
    dash_gap: float = 9.0

    @property
    def half_width(self) -> float:
        """Distance from the white edge line center to the center line (7.0 m)."""
        return self.lane_width * self.lanes_per_dir

    @property
    def paved_half_width(self) -> float:
        """Distance from the asphalt edge (including shoulder) to the center line (7.5 m)."""
        return self.half_width + self.shoulder

    @property
    def sidewalk_outer(self) -> float:
        return self.paved_half_width + self.sidewalk_width

    def lane_center(self, lane: int, direction: int = 1) -> float:
        """Lateral position of a lane center. lane 0 = rightmost (outer) lane; direction=+1 ours, -1 oncoming."""
        d = self.half_width - (lane + 0.5) * self.lane_width
        return -d if direction > 0 else d

    @property
    def right_lane_center(self) -> float:
        """Center of our rightmost lane (-5.25 m): the reference for the ground-truth lateral offset."""
        return self.lane_center(0, 1)

    @property
    def travel_center(self) -> float:
        """Center of our two travel lanes combined (-3.5 m): where the minimap GPS route is drawn."""
        return -0.5 * self.half_width

    def solid_white_offsets(self) -> list[float]:
        return [-self.half_width, self.half_width]

    def dashed_white_offsets(self) -> list[float]:
        """White dashed lines between same-direction lanes (lanes_per_dir-1 on each side)."""
        out = []
        for k in range(1, self.lanes_per_dir):
            out += [-k * self.lane_width, k * self.lane_width]
        return out

    def yellow_offsets(self) -> list[float]:
        return [-self.yellow_offset, self.yellow_offset]


@dataclass(frozen=True)
class Segment:
    """One straight (curvature == 0) or arc segment. All fields are start values."""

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
        """Center line (x, y, heading) at distance u within the segment."""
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
        """Closest point on this segment to (x, y): returns (distance u within the segment (clamped to [0, length]), distance^2)."""
        k = self.curvature
        if k == 0.0:
            c, s = math.cos(self.psi0), math.sin(self.psi0)
            u = (x - self.x0) * c + (y - self.y0) * s
        else:
            r = 1.0 / k
            cx = self.x0 - r * math.sin(self.psi0)
            cy = self.y0 + r * math.cos(self.psi0)
            # Polar angle around the arc center alpha(u) = psi(u) - sign(k)*pi/2, and dalpha/du = k
            alpha = math.atan2(y - cy, x - cx)
            umid = 0.5 * self.length
            alpha_mid = self.psi0 + k * umid - math.copysign(0.5 * math.pi, k)
            u = umid + wrap_angle(alpha - alpha_mid) / k
        u = min(max(u, 0.0), self.length)
        px, py, _ = self.pose(u)
        return u, (x - px) ** 2 + (y - py) ** 2


@dataclass
class CourseSamples:
    """Equally spaced samples along the center line (closed; the last point does not repeat the first)."""

    s: np.ndarray
    x: np.ndarray
    y: np.ndarray
    psi: np.ndarray
    kappa: np.ndarray

    @property
    def nx(self) -> np.ndarray:
        """x component of the left normal."""
        return -np.sin(self.psi)

    @property
    def ny(self) -> np.ndarray:
        return np.cos(self.psi)

    def offset(self, d: float) -> tuple[np.ndarray, np.ndarray]:
        """Parallel line at lateral offset d (left positive)."""
        return self.x - d * np.sin(self.psi), self.y + d * np.cos(self.psi)


# Default course design: ("line", length | None) or ("arc", radius, turn angle in degrees (left positive)).
# The lengths of the two None straights are solved from the closure condition (main straight about 1003 m, north straight about 153 m).
# Total turn +360 deg (one counterclockwise lap), about 4.6 km long, radii 30-300 m, both left and right curves, three S-bends and one set of urban back-to-back turns.
DEFAULT_DESIGN: list[tuple] = [
    ("line", None),  # 0 main start straight (eastbound)
    ("arc", 300.0, 40.0),  # 1 gentle high-speed left
    ("line", 250.0),
    ("arc", 120.0, -35.0),  # 3 S-bend #1 (right -> left)
    ("arc", 120.0, 35.0),
    ("line", 150.0),
    ("arc", 60.0, 50.0),  # 6 medium-speed left
    ("line", None),  # 7 north straight
    ("arc", 30.0, 90.0),  # 8 sharp urban left (R=30)
    ("line", 200.0),
    ("arc", 40.0, -90.0),  # 10 sharp right
    ("line", 100.0),
    ("arc", 40.0, 90.0),  # 12 sharp left
    ("line", 500.0),  # 13 back straight (westbound)
    ("arc", 300.0, -20.0),  # 14 high-speed S-bend #2 (right -> straight -> left)
    ("line", 120.0),
    ("arc", 300.0, 20.0),
    ("line", 200.0),
    ("arc", 200.0, 60.0),  # 18 fast left
    ("arc", 80.0, -50.0),  # 19 S-bend #3 (right -> left)
    ("arc", 80.0, 50.0),
    ("line", 250.0),
    ("arc", 150.0, 30.0),
    ("line", 300.0),  # 23 south straight
    ("arc", 100.0, 90.0),  # 24 back onto the main straight
]

# Default start: on the main straight, about 350 m before the first curve
DEFAULT_START_S = 650.0


@dataclass
class Course:
    """Closed course."""

    segments: list[Segment]
    layout: RoadLayout = field(default_factory=RoadLayout)
    name: str = "default"

    def __post_init__(self) -> None:
        self.length = self.segments[-1].s1
        self._s0 = [seg.s0 for seg in self.segments]
        self._samples: dict[float, CourseSamples] = {}

    # ---------------- construction ----------------
    @classmethod
    def from_design(
        cls,
        design: list[tuple],
        start: tuple[float, float, float] = (0.0, 0.0, 0.0),
        layout: RoadLayout | None = None,
        name: str = "custom",
        min_free_len: float = 20.0,
    ) -> "Course":
        """Build from a design list; the two straights with length None are solved from the closure condition (return to start)."""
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
                    raise ValueError(f"bad arc parameters: {item}")
                items.append(["arc", r * abs(ang), math.copysign(1.0 / r, ang), psi])
                psi += ang
                turn += ang
            else:
                raise ValueError(f"unknown segment type: {item}")
        if abs(abs(turn) - TWO_PI) > 1e-9:
            raise ValueError(f"total turn must be +/-360°, got {math.degrees(turn):.3f}°")
        if len(free) != 2:
            raise ValueError("design must have exactly two straights with length None")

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
            raise ValueError("the two free straights are parallel; closure cannot be solved")
        l1 = (-dx * u2[1] + dy * u2[0]) / det
        l2 = (u1[0] * -dy - u1[1] * -dx) / det
        if l1 < min_free_len or l2 < min_free_len:
            raise ValueError(f"unreasonable closure solution: free straight lengths {l1:.1f} m, {l2:.1f} m")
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

    # ---------------- queries ----------------
    def wrap_s(self, s: float) -> float:
        return s % self.length

    def segment_index(self, s: float) -> int:
        s = s % self.length
        return max(0, bisect.bisect_right(self._s0, s) - 1)

    def pose(self, s: float, d: float = 0.0) -> tuple[float, float, float]:
        """Route coordinates (s, d) -> world (x, y, road heading)."""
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
        """World coordinates -> route coordinates (s, d). With s_hint, search only nearby segments (global search only if no sensible solution)."""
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
        """Equally spaced samples along the center line (actual spacing = length / round(length/ds)), cached."""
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
        lines = [f"course {self.name}: length {self.length:.0f} m, {len(self.segments)} segments"]
        for seg in self.segments:
            if seg.is_arc:
                lines.append(
                    f"  s={seg.s0:7.1f}  arc R={1 / abs(seg.curvature):5.0f} m "
                    f"{'left' if seg.curvature > 0 else 'right'} {math.degrees(seg.length * abs(seg.curvature)):5.1f}°"
                )
            else:
                lines.append(f"  s={seg.s0:7.1f}  line {seg.length:6.1f} m")
        return "\n".join(lines)
