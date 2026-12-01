"""CPU renderer (numpy + OpenCV): sky, distant hills, grass, sidewalks, road, markings, NPCs, ego car, HUD minimap.

Everything on the ground is a world-space 3D polygon (road bands, markings) projected into the image; it is first clipped
against the near plane and the left/right guard planes (Sutherland-Hodgman), then drawn in one cv2.fillPoly call (even-odd fill).
The ground texture warps a tileable noise map onto the picture with the ground homography, then modulates brightness multiplicatively (for optical-flow speed measurement).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from .camera import Camera, CameraSpec, clip_all, clip_planes
from .course import Course
from .minimap import SUBPIX, SUBPIX_SCALE, MinimapRenderer, MinimapSpec, _runs
from .vehicle import VehicleParams


@dataclass
class CarView:
    """One car to draw (body center, heading, size, BGR color)."""

    x: float
    y: float
    psi: float
    length: float = 4.5
    width: float = 1.85
    height: float = 1.45
    color: tuple[int, int, int] = (170, 170, 165)
    braking: bool = False
    block: bool = False  # static obstacle (concrete block): one solid box, no windows, tires or lights


@dataclass
class RenderView:
    """Snapshot of the world state needed for one frame."""

    car: CarView
    cam_yaw: float  # chase camera yaw (lag included); ignored for the hood camera
    look: float = 0.0  # look-aside offset from the right stick (rad, left positive)
    s_car: float = 0.0  # ego position along the course (start of the minimap route)
    map_heading: float | None = None  # minimap up direction (None = car heading)
    npcs: list[CarView] = field(default_factory=list)


@dataclass
class RenderParams:
    draw_dist: float = 450.0  # ground polygon draw radius (m)
    mark_dist: float = 300.0  # dashed-line draw radius
    sample_ds: float = 2.0  # road sample spacing
    near: float = 0.5  # near plane (m)
    guard_deg: float = 78.0  # left/right guard planes (keep pixel coordinates from growing too large)
    antialias: bool = True
    texture: bool = True
    texel_m: float = 0.03  # meters per texture texel
    texture_size: int = 1024
    texture_amp: float = 0.16  # brightness modulation amplitude
    texture_max_dist: float = 90.0  # texture fades out beyond this distance (avoids moire)
    fog_dist: float = 650.0  # fog distance constant
    fog_max: float = 0.85
    hills: bool = True
    scenery: bool = True  # roadside scenery: street lights in town, reflector posts and trees outside
    scenery_dist: float = 260.0
    scenery_seed: int = 20261119  # fixed scenery positions (independent of --seed) so samples are reproducible
    # Colors (BGR)
    sky_top: tuple[int, int, int] = (196, 140, 82)
    haze: tuple[int, int, int] = (222, 214, 203)
    grass: tuple[int, int, int] = (74, 128, 98)
    sidewalk: tuple[int, int, int] = (160, 162, 163)
    curb: tuple[int, int, int] = (196, 198, 198)
    asphalt: tuple[int, int, int] = (84, 82, 80)
    white: tuple[int, int, int] = (226, 228, 228)
    yellow: tuple[int, int, int] = (40, 184, 226)
    player_color: tuple[int, int, int] = (38, 36, 168)
    urban_max_radius: float = 60.0  # curves with radius <= this and their adjacent straights count as urban (with sidewalks)


def _mix(a, b, t):
    return tuple(int(round(a[i] * (1 - t) + b[i] * t)) for i in range(3))


class Renderer:
    """Produces BGR frames. render() returns an internal buffer (overwritten by the next render; copy it to keep it)."""

    def __init__(
        self,
        course: Course,
        width: int = 1280,
        height: int = 720,
        camera: str = "chase",
        params: RenderParams | None = None,
        car_params: VehicleParams | None = None,
        minimap: MinimapSpec | None = None,
        seed: int = 0,
    ) -> None:
        if width % 2 or height % 2:
            raise ValueError("width and height must be even (NV12)")
        self.course = course
        self.W, self.H = width, height
        self.p = params or RenderParams()
        self.car_p = car_params or VehicleParams()
        self.spec = CameraSpec.by_name(camera, self.car_p.length)
        self.cam = Camera(self.spec, width, height)
        self.minimap = MinimapRenderer(course, width, height, minimap)
        self.planes = clip_planes(self.p.near, math.tan(math.radians(self.p.guard_deg)))
        self.lt = cv2.LINE_AA if self.p.antialias else cv2.LINE_8
        self.img = np.empty((height, width, 3), np.uint8)
        rng = np.random.default_rng(seed)

        lay = course.layout
        cs = course.samples(self.p.sample_ds)
        self.cs = cs
        self.cnx, self.cny = cs.nx, cs.ny
        # Urban sections (with sidewalks)
        urban_seg = []
        segs = course.segments
        for i, seg in enumerate(segs):
            tight = seg.is_arc and 1.0 / abs(seg.curvature) <= self.p.urban_max_radius
            urban_seg.append(tight)
        urban_seg2 = list(urban_seg)
        for i, seg in enumerate(segs):  # short adjacent straights (<= 220 m) also count as urban
            if not seg.is_arc and seg.length <= 220.0 and (urban_seg[i - 1] or urban_seg[(i + 1) % len(segs)]):
                urban_seg2[i] = True
        seg_idx = np.searchsorted(np.array([s.s0 for s in segs]), cs.s, side="right") - 1
        self.urban = np.array(urban_seg2)[seg_idx]

        w2 = lay.line_width / 2
        # Band layers: (d_low, d_high, color, urban only)
        self.base_layers = [
            (-lay.sidewalk_outer, lay.sidewalk_outer, self.p.sidewalk, True),
            (-lay.paved_half_width - 0.25, lay.paved_half_width + 0.25, self.p.curb, True),
            (-lay.paved_half_width, lay.paved_half_width, self.p.asphalt, False),
        ]
        self.line_layers = [(d - w2, d + w2, self.p.white) for d in lay.solid_white_offsets()]
        self.line_layers += [(d - w2, d + w2, self.p.yellow) for d in lay.yellow_offsets()]
        # White dashes: precompute world-space quads
        qx, qy = [], []
        period = lay.dash_len + lay.dash_gap
        nd = int(course.length // period)
        for d in lay.dashed_white_offsets():
            for k in range(nd):
                sa = k * period
                sb = sa + lay.dash_len
                pts = [course.pose(sa, d + w2), course.pose(sb, d + w2), course.pose(sb, d - w2), course.pose(sa, d - w2)]
                qx.append([p[0] for p in pts])
                qy.append([p[1] for p in pts])
        self.dash_x = np.array(qx)
        self.dash_y = np.array(qy)
        self.dash_cx = self.dash_x.mean(axis=1)
        self.dash_cy = self.dash_y.mean(axis=1)

        self._build_background()
        self._build_fog()
        self._build_texture(rng)
        self._hill_phase = rng.uniform(0, 2 * math.pi, size=(2, 6))
        self._build_scenery()

    # ------------------------------------------------------------------ precomputation
    def _build_background(self) -> None:
        H, W = self.H, self.W
        hv = self.cam.horizon_v
        bg = np.empty((H, W, 3), np.uint8)
        rows = np.arange(H, dtype=np.float64)
        t = np.clip((hv - rows) / max(hv + 0.35 * H, 1.0), 0.0, 1.0) ** 0.6  # 0 = horizon, 1 = zenith
        top, haze = np.array(self.p.sky_top, float), np.array(self.p.haze, float)
        sky = haze[None, :] * (1 - t[:, None]) + top[None, :] * t[:, None]
        bg[:] = sky[:, None, :].astype(np.uint8)
        g0 = int(math.floor(hv)) + 1
        bg[max(g0, 0) :] = self.p.grass
        self.bg = bg
        self.ground_v0 = max(0, g0)

    def _build_fog(self) -> None:
        """A few dozen rows near the horizon: blend toward fog color by ground distance (multiply + add, one precomputed image each)."""
        cam = self.cam
        v0 = self.ground_v0
        v1 = int(min(self.H, math.ceil(cam.row_for_distance(40.0)) + 1))
        if v1 <= v0:
            self.fog_rows = None
            return
        dist = cam.row_ground_distance(np.arange(v0, v1) + 0.5)
        alpha = self.p.fog_max * (1.0 - np.exp(-dist / self.p.fog_dist))
        alpha = np.where(np.isfinite(dist), alpha, self.p.fog_max)
        w = self.W
        mul = np.repeat(((1.0 - alpha) * 255.0)[:, None], w, axis=1)
        self.fog_mul = np.repeat(mul[:, :, None], 3, axis=2).round().astype(np.uint8)
        add = alpha[:, None] * np.array(self.p.haze, float)[None, :]
        self.fog_add = np.repeat(add[:, None, :], w, axis=1).round().astype(np.uint8)
        self.fog_rows = (v0, v1)

    def _build_texture(self, rng: np.random.Generator) -> None:
        p = self.p
        if not p.texture:
            self.tex = None
            return
        n = p.texture_size
        acc = np.zeros((n, n), np.float32)
        # Multi-octave noise (wrap-padded then blurred -> tiles seamlessly; BORDER_WRAP in the warp extends it infinitely)
        for sigma, amp in ((1.0, 0.35), (3.0, 0.5), (9.0, 0.8), (27.0, 0.9)):
            z = rng.standard_normal((n, n)).astype(np.float32)
            k = int(sigma * 6) | 1
            pad = k // 2 + 1
            zp = np.pad(z, pad, mode="wrap")  # wrap padding -> still tiles seamlessly after blurring
            z = cv2.GaussianBlur(zp, (k, k), sigma)[pad:-pad, pad:-pad]
            z /= z.std() + 1e-6
            acc += amp * z
        acc /= acc.std()
        self.tex = np.clip(128.0 + 40.0 * acc, 0, 255).astype(np.uint8)
        cam = self.cam
        v0 = int(math.ceil(cam.row_for_distance(p.texture_max_dist)))
        v0 = max(v0, self.ground_v0 + 1)
        self.tex_v0 = v0
        rows = self.H - v0
        self.tex_buf = np.empty((rows, self.W), np.uint8)
        self.tex_mod = np.empty((rows, self.W), np.uint8)
        self.tex_mod3 = np.empty((rows, self.W, 3), np.uint8)
        # Fade out: linear down to 0 from distance > 0.5*max (affects only the first few dozen rows)
        dist = cam.row_ground_distance(np.arange(v0, self.H) + 0.5)
        fade = np.clip((p.texture_max_dist - dist) / (0.5 * p.texture_max_dist), 0.0, 1.0)
        nf = int(np.argmax(fade >= 0.999)) if (fade >= 0.999).any() else rows
        self.tex_fade_rows = nf
        if nf > 0:
            self.tex_fade_w = np.repeat(fade[:nf, None], self.W, axis=1).astype(np.float32)

    def _build_scenery(self) -> None:
        """Roadside scenery (world coordinates, fixed random): a street light every 30 m in town; reflector posts every 25 m outside, with random trees further out."""
        self.sc_kind = np.zeros(0, np.int8)
        if not self.p.scenery:
            return
        course, lay = self.course, self.course.layout
        rng = np.random.default_rng(self.p.scenery_seed)
        cs = course.samples(1.0)
        seg_s0 = np.array([sg.s0 for sg in course.segments])
        urban_seg = np.array([bool(self.urban[min(len(self.urban) - 1, int(sg.s0 / (course.length / len(self.urban))))]) for sg in course.segments])
        kind, xs, ys, hs, rs, cols, ox, oy = [], [], [], [], [], [], [], []

        def urban_at(s):
            return bool(urban_seg[int(np.searchsorted(seg_s0, s % course.length, side="right") - 1)])

        def add(k, s, d, h, r, col):
            x, y, psi = course.pose(s, d)
            kind.append(k)
            xs.append(x)
            ys.append(y)
            hs.append(h)
            rs.append(r)
            cols.append(col)
            side = 1.0 if d > 0 else -1.0  # street light arm points toward the road center
            ox.append(-side * -math.sin(psi))
            oy.append(-side * math.cos(psi))

        for side in (-1.0, 1.0):
            s = 0.0
            while s < course.length - 1.0:
                if urban_at(s):
                    add(0, s + (0.0 if side > 0 else 15.0), side * (lay.paved_half_width + 0.7), 7.5, 0.10, (64, 66, 70))
                    s += 30.0
                else:
                    add(1, s, side * (lay.paved_half_width + 0.6), 1.0, 0.06, (232, 232, 232))
                    s += 25.0
            s = float(rng.uniform(0, 30))
            while s < course.length:
                if not urban_at(s):
                    d = side * (lay.paved_half_width + float(rng.uniform(6.0, 45.0)))
                    g = float(rng.uniform(0.75, 1.15))
                    add(2, s, d, float(rng.uniform(2.0, 3.5)), float(rng.uniform(1.6, 3.4)), (int(46 * g), int(98 * g), int(58 * g)))
                s += float(rng.exponential(22.0)) + 4.0
        # Trees can't grow on the road: must be > asphalt half-width + canopy from every segment's center line
        kind_a = np.array(kind, np.int8)
        xs_a, ys_a = np.array(xs), np.array(ys)
        keep = np.ones(len(kind_a), bool)
        P = np.stack([cs.x, cs.y], 1)
        for i in np.nonzero(kind_a == 2)[0]:
            d2 = (P[:, 0] - xs_a[i]) ** 2 + (P[:, 1] - ys_a[i]) ** 2
            if d2.min() < (lay.paved_half_width + rs[i] + 1.0) ** 2:
                keep[i] = False
        self.sc_kind = kind_a[keep]
        self.sc_x, self.sc_y = xs_a[keep], ys_a[keep]
        self.sc_h = np.array(hs)[keep]
        self.sc_r = np.array(rs)[keep]
        self.sc_col = [c for c, k in zip(cols, keep) if k]
        self.sc_ox, self.sc_oy = np.array(ox)[keep], np.array(oy)[keep]

    # ------------------------------------------------------------------ camera
    def camera_pose_for(self, view: RenderView) -> tuple[float, float, float]:
        c = view.car
        if self.spec.mode == "chase":
            yaw = view.cam_yaw + view.look
            return c.x + self.spec.forward * math.cos(yaw), c.y + self.spec.forward * math.sin(yaw), yaw
        yaw = c.psi + view.look
        return c.x + self.spec.forward * math.cos(c.psi), c.y + self.spec.forward * math.sin(c.psi), yaw

    # ------------------------------------------------------------------ main flow
    def render(self, view: RenderView) -> np.ndarray:
        cam = self.cam
        cam.set_pose(*self.camera_pose_for(view))
        img = self.img
        np.copyto(img, self.bg)
        if self.p.hills:
            self._draw_hills(img)
        self._draw_ground(img)
        if self.fog_rows is not None:  # ground fog (per row = per ground distance); objects are tinted by their own distance
            v0, v1 = self.fog_rows
            roi = img[v0:v1]
            cv2.multiply(roi, self.fog_mul, dst=roi, scale=1.0 / 255.0)
            cv2.add(roi, self.fog_add, dst=roi)
        self._draw_objects(img, view.npcs)
        if self.spec.mode == "chase":
            pc = view.car
            self._draw_car(img, pc, self.p.player_color, shadow=True)
        heading = view.car.psi if view.map_heading is None else view.map_heading
        self.minimap.render(img, view.car.x, view.car.y, heading, view.s_car, arrow_yaw=view.car.psi)
        return img

    # ------------------------------------------------------------------ distant hills (at infinity, move only with yaw)
    def _draw_hills(self, img: np.ndarray) -> None:
        cam = self.cam
        n = 96
        half = math.atan((self.W / 2 + 40) / cam.f)
        alpha = np.linspace(-half, half, n)  # horizontal angle relative to the optical axis (right positive)
        az = cam.yaw - alpha
        layers = (
            (np.radians(1.6), np.radians([0.9, 0.6, 0.35, 0.2, 0.12, 0.06]), (3, 5, 9, 17, 31, 57), 0.30, (150, 140, 128)),
            (np.radians(0.6), np.radians([0.45, 0.3, 0.2, 0.1, 0.06, 0.03]), (2, 7, 11, 19, 37, 71), 0.45, (96, 118, 104)),
        )
        for li, (base, amps, ks, mix, col) in enumerate(layers):
            e = np.full(n, base)
            for j in range(6):
                e += amps[j] * np.sin(ks[j] * az + self._hill_phase[li, j])
            e = np.maximum(e, np.radians(0.05))
            ce = np.cos(e)
            X = ce * np.sin(alpha)
            a = ce * np.cos(alpha)
            c = np.sin(e)
            Y = -a * cam.sin_t - c * cam.cos_t
            Z = a * cam.cos_t - c * cam.sin_t
            u = cam.cx + cam.f * X / Z
            v = cam.cy + cam.f * Y / Z
            hv = cam.horizon_v + 2.0
            pts = np.concatenate([np.stack([u, v], 1), [[u[-1], hv], [u[0], hv]]])
            color = _mix(self.p.haze, col, mix)
            cv2.fillPoly(img, [np.round(pts * SUBPIX_SCALE).astype(np.int32)], color, self.lt, SUBPIX)

    # ------------------------------------------------------------------ ground
    def _visible_runs(self) -> list[np.ndarray]:
        cam, cs, R = self.cam, self.cs, self.p.draw_dist
        dx = cs.x - cam.px
        dy = cs.y - cam.py
        fwd = dx * cam.cos_y + dy * cam.sin_y
        m = (dx * dx + dy * dy < R * R) & (fwd > -40.0)
        runs = []
        n = len(m)
        for idx in _runs(m):
            if len(idx) < 2:
                continue
            ext = np.concatenate([[idx[0] - 1], idx, [idx[-1] + 1]]) % n  # one extra point at each end to avoid gaps
            runs.append(ext)
        return runs

    def _strip_polys(self, runs, X0, Y0, Z0, Xn, Yn, Zn, d_lo, d_hi, sel=None) -> list[np.ndarray]:
        out = []
        for k, idx in enumerate(runs):
            subs = [slice(None)] if sel is None else _true_slices(sel[k])
            for sl in subs:
                x0, y0, z0 = X0[k][sl], Y0[k][sl], Z0[k][sl]
                if len(x0) < 2:
                    continue
                xn, yn, zn = Xn[k][sl], Yn[k][sl], Zn[k][sl]
                P = np.empty((3, 2 * len(x0)))
                m = len(x0)
                P[0, :m] = x0 + d_hi * xn
                P[1, :m] = y0 + d_hi * yn
                P[2, :m] = z0 + d_hi * zn
                P[0, m:] = (x0 + d_lo * xn)[::-1]
                P[1, m:] = (y0 + d_lo * yn)[::-1]
                P[2, m:] = (z0 + d_lo * zn)[::-1]
                P = clip_all(P, self.planes)
                if P is None:
                    continue
                out.append(self._proj_int(P))
        return out

    def _proj_int(self, P: np.ndarray) -> np.ndarray:
        cam = self.cam
        inv = 1.0 / P[2]
        u = (cam.cx + cam.f * P[0] * inv) * SUBPIX_SCALE
        v = (cam.cy + cam.f * P[1] * inv) * SUBPIX_SCALE
        return np.round(np.stack([u, v], axis=1)).astype(np.int32)

    def _draw_ground(self, img: np.ndarray) -> None:
        cam, cs = self.cam, self.cs
        runs = self._visible_runs()
        X0, Y0, Z0, Xn, Yn, Zn, urb = [], [], [], [], [], [], []
        for idx in runs:
            x, y, z = cam.to_cam(cs.x[idx], cs.y[idx], 0.0)
            xn, yn, zn = cam.dir_to_cam(self.cnx[idx], self.cny[idx], 0.0)
            X0.append(x)
            Y0.append(y)
            Z0.append(z)
            Xn.append(xn)
            Yn.append(yn)
            Zn.append(zn)
            urb.append(self.urban[idx])
        lt = self.lt
        for d_lo, d_hi, color, urban_only in self.base_layers:
            polys = self._strip_polys(runs, X0, Y0, Z0, Xn, Yn, Zn, d_lo, d_hi, urb if urban_only else None)
            if polys:
                cv2.fillPoly(img, polys, color, lt, SUBPIX)
        if self.tex is not None:
            self._apply_texture(img)
        for d_lo, d_hi, color in self.line_layers:
            polys = self._strip_polys(runs, X0, Y0, Z0, Xn, Yn, Zn, d_lo, d_hi)
            if polys:
                cv2.fillPoly(img, polys, color, lt, SUBPIX)
        self._draw_dashes(img)

    def _draw_dashes(self, img: np.ndarray) -> None:
        cam, R = self.cam, self.p.mark_dist
        dx = self.dash_cx - cam.px
        dy = self.dash_cy - cam.py
        fwd = dx * cam.cos_y + dy * cam.sin_y
        sel = (dx * dx + dy * dy < R * R) & (fwd > 0.0)
        if not sel.any():
            return
        X, Y, Z = cam.to_cam(self.dash_x[sel], self.dash_y[sel], 0.0)
        g = math.tan(math.radians(self.p.guard_deg))
        ok = (Z > self.p.near).all(axis=1) & ~((X > g * Z).all(axis=1) | (-X > g * Z).all(axis=1))
        if not ok.any():
            return
        X, Y, Z = X[ok], Y[ok], Z[ok]
        u = (cam.cx + cam.f * X / Z) * SUBPIX_SCALE
        v = (cam.cy + cam.f * Y / Z) * SUBPIX_SCALE
        q = np.round(np.stack([u, v], axis=2)).astype(np.int32)
        cv2.fillPoly(img, q, self.p.white, self.lt, SUBPIX)

    def _apply_texture(self, img: np.ndarray) -> None:
        """Ground texture: warp the tileable noise map and multiply all rows below tex_v0 by it."""
        cam, p = self.cam, self.p
        G = cam.ground_homography()
        Hinv = np.linalg.inv(G)  # pixels -> ground
        period = p.texel_m * p.texture_size
        ox = math.floor(cam.px / period) * period
        oy = math.floor(cam.py / period) * period
        T = np.array([[1.0 / p.texel_m, 0, -ox / p.texel_m], [0, 1.0 / p.texel_m, -oy / p.texel_m], [0, 0, 1.0]])
        S = np.array([[1.0, 0, 0], [0, 1.0, self.tex_v0], [0, 0, 1.0]])  # ROI row offset
        M = T @ Hinv @ S
        cv2.warpPerspective(
            self.tex, M, (self.W, self.H - self.tex_v0), dst=self.tex_buf,
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_WRAP,
        )
        # m = 128 + amp*(tex - 128), multiplied onto the image (scale 1/128)
        a = p.texture_amp
        cv2.addWeighted(self.tex_buf, a, self.tex_buf, 0.0, 128.0 * (1.0 - a), dst=self.tex_mod)
        nf = self.tex_fade_rows
        if nf > 0:
            top = self.tex_mod[:nf].astype(np.float32)
            self.tex_mod[:nf] = (128.0 + (top - 128.0) * self.tex_fade_w).astype(np.uint8)
        cv2.cvtColor(self.tex_mod, cv2.COLOR_GRAY2BGR, dst=self.tex_mod3)
        roi = img[self.tex_v0 :]
        cv2.multiply(roi, self.tex_mod3, dst=roi, scale=1.0 / 128.0)

    # ------------------------------------------------------------------ vehicles
    def _fog_alpha(self, dist: float) -> float:
        return self.p.fog_max * (1.0 - math.exp(-dist / self.p.fog_dist))

    def _tint(self, col, a: float):
        if col is None or a <= 0.003:
            return col
        hz = self.p.haze
        return (int(col[0] + (hz[0] - col[0]) * a), int(col[1] + (hz[1] - col[1]) * a), int(col[2] + (hz[2] - col[2]) * a))

    def _draw_objects(self, img: np.ndarray, cars: list[CarView]) -> None:
        """NPC cars and roadside scenery drawn together far to near (painter's algorithm). Scenery geometry is vectorized in bulk; only the cv2 calls are per item."""
        cam = self.cam
        g = math.tan(math.radians(self.p.guard_deg))
        items = []  # (distance^2, kind, data)
        R2 = self.p.draw_dist**2
        for c in cars:
            dx, dy = c.x - cam.px, c.y - cam.py
            d2 = dx * dx + dy * dy
            if d2 > R2:
                continue
            fwd = dx * cam.cos_y + dy * cam.sin_y
            left = -dx * cam.sin_y + dy * cam.cos_y
            if fwd < -c.length or abs(left) > g * max(fwd, 0.0) + c.length:
                continue
            items.append((d2, 0, c))
        sc = self._scenery_batch() if len(self.sc_kind) else None
        if sc is not None:
            for j, d2 in enumerate(sc["d2"]):
                items.append((d2, 1, j))
        items.sort(key=lambda t: -t[0])
        lt = self.lt
        for d2, k, obj in items:
            if k == 0:
                self._draw_car(img, obj, obj.color, shadow=True, fog=self._fog_alpha(math.sqrt(d2)))
                continue
            j = obj
            a = sc["fog"][j]
            kind = sc["kind"][j]
            cv2.fillConvexPoly(img, sc["main"][j], self._tint(sc["col"][j], a), lt, SUBPIX)
            if kind == 2:
                (u0, v0, r0), (u1, v1, r1) = sc["crown"][j]
                col = sc["col2"][j]
                cv2.circle(img, (u0, v0), r0, self._tint(col, a), -1, lt, SUBPIX)
                hi = (min(255, int(col[0] * 1.25)), min(255, int(col[1] * 1.25)), min(255, int(col[2] * 1.25)))
                cv2.circle(img, (u1, v1), r1, self._tint(hi, a), -1, lt, SUBPIX)
            elif kind == 0:
                cv2.fillConvexPoly(img, sc["arm"][j], self._tint(sc["col"][j], a), lt, SUBPIX)
                cv2.fillConvexPoly(img, sc["head"][j], self._tint((170, 205, 215), a), lt, SUBPIX)
            else:
                cv2.fillConvexPoly(img, sc["refl"][j], self._tint((40, 40, 200), a), lt, SUBPIX)

    def _scenery_batch(self) -> dict | None:
        """Project all scenery in front of the camera at once: billboard corners (K,4,2), canopy centers and radii, lamp arms, reflectors."""
        cam, p = self.cam, self.p
        dx = self.sc_x - cam.px
        dy = self.sc_y - cam.py
        fwd = dx * cam.cos_y + dy * cam.sin_y
        left = -dx * cam.sin_y + dy * cam.cos_y
        half = math.tan(math.radians(self.spec.hfov_deg) / 2) * 1.15
        sel = (fwd > p.near + 1.0) & (fwd < p.scenery_dist) & (np.abs(left) < half * fwd + self.sc_r + 2.5)
        idx = np.nonzero(sel)[0]
        if len(idx) == 0:
            return None
        kind = self.sc_kind[idx]
        x, y, h, r = self.sc_x[idx], self.sc_y[idx], self.sc_h[idx], self.sc_r[idx]
        rx, ry = cam.sin_y, -cam.cos_y  # camera right (on the ground): billboards always face the camera
        tree = kind == 2

        def board(cx, cy, w, z0, z1):
            hw = (0.5 * w)[:, None]
            sgn = np.array([-1.0, 1.0, 1.0, -1.0])[None, :]
            X, Y, Z = cam.to_cam(cx[:, None] + sgn * hw * rx, cy[:, None] + sgn * hw * ry, np.stack([z0, z0, z1, z1], axis=1))
            Z = np.maximum(Z, p.near)  # selection already guarantees it is in front; just to be safe
            u = (cam.cx + cam.f * X / Z) * SUBPIX_SCALE
            v = (cam.cy + cam.f * Y / Z) * SUBPIX_SCALE
            return np.round(np.stack([u, v], axis=2)).astype(np.int32)

        zeros = np.zeros_like(h)
        main = board(x, y, np.where(tree, 0.18, 2 * r), zeros, np.where(tree, h + 0.3 * r, h))
        out = {"kind": kind, "main": main, "d2": (dx[idx] ** 2 + dy[idx] ** 2).tolist()}
        dist = np.sqrt(np.array(out["d2"]))
        out["fog"] = (p.fog_max * (1.0 - np.exp(-dist / p.fog_dist))).tolist()
        out["col"] = [(40, 58, 74) if kind[j] == 2 else self.sc_col[i] for j, i in enumerate(idx)]
        out["col2"] = [self.sc_col[i] for i in idx]
        # Canopy: two circles (body + highlight)
        X, Y, Z = cam.to_cam(np.stack([x, x], 1), np.stack([y, y], 1), np.stack([h + 0.75 * r, h + 0.95 * r], 1))
        Z = np.maximum(Z, p.near)
        u, v = cam.cx + cam.f * X / Z, cam.cy + cam.f * Y / Z
        rad = cam.f * r[:, None] / Z
        u1 = u[:, 1] - 0.25 * rad[:, 1]
        v1 = v[:, 1] - 0.15 * rad[:, 1]
        S = SUBPIX_SCALE
        crown = np.stack(
            [
                np.stack([u[:, 0] * S, v[:, 0] * S, np.maximum(rad[:, 0], 0.5) * S], 1),
                np.stack([u1 * S, v1 * S, np.maximum(0.6 * rad[:, 1], 0.5) * S], 1),
            ],
            1,
        ).astype(np.int64)
        out["crown"] = crown.tolist()
        # Street light arms (reaching 1.8 m toward the road) and lamp heads; reflectors on reflector posts
        ox, oy = self.sc_ox[idx], self.sc_oy[idx]
        ex, ey = x + 1.8 * ox, y + 1.8 * oy
        X, Y, Z = cam.to_cam(
            np.stack([x, ex, ex, x], 1), np.stack([y, ey, ey, y], 1), np.stack([h - 0.05, h - 0.05, h + 0.07, h + 0.07], 1)
        )
        Z = np.maximum(Z, p.near)
        out["arm"] = np.round(np.stack([(cam.cx + cam.f * X / Z) * S, (cam.cy + cam.f * Y / Z) * S], 2)).astype(np.int32)
        out["head"] = board(ex, ey, np.full_like(h, 0.5), h - 0.18, h - 0.02)
        out["refl"] = board(x, y, 2 * r, h - 0.22, h - 0.08)
        return out

    def _draw_car(self, img: np.ndarray, c: CarView, color, shadow: bool = True, fog: float = 0.0) -> None:
        """A car built from a few boxes: shadow, tires, lower body, cabin, windows, tail lights / headlights.

        First decide which faces are visible from the camera's position in the body frame (back-face culling; draw order = bottom up, inside out),
        then transform and project all faces of the car at once (vectorized), and finally fillConvexPoly face by face.
        """
        cam = self.cam
        L, W, H = c.length, c.width, c.height
        cp, sp = math.cos(c.psi), math.sin(c.psi)
        dxc, dyc = cam.px - c.x, cam.py - c.y
        cl_x = dxc * cp + dyc * sp  # camera position in the body frame
        cl_y = -dxc * sp + dyc * cp
        cl_z = cam.h
        fx: list = []
        fy: list = []
        fz: list = []
        cols: list = []

        def add(xs, ys, zs, col):
            fx.append(xs)
            fy.append(ys)
            fz.append(zs)
            cols.append(col)

        def box(x0, x1, y0, y1, z0, z1, shade):
            if cl_x < x0:
                add((x0, x0, x0, x0), (y0, y1, y1, y0), (z0, z0, z1, z1), shade(0.82))
            if cl_x > x1:
                add((x1, x1, x1, x1), (y1, y0, y0, y1), (z0, z0, z1, z1), shade(0.82))
            if cl_y > y1:
                add((x0, x1, x1, x0), (y1, y1, y1, y1), (z0, z0, z1, z1), shade(0.66))
            if cl_y < y0:
                add((x1, x0, x0, x1), (y0, y0, y0, y0), (z0, z0, z1, z1), shade(0.66))
            if cl_z > z1:
                add((x0, x1, x1, x0), (y0, y0, y1, y1), (z1, z1, z1, z1), shade(1.0))

        col = color

        def shade(k):
            return (int(min(255, col[0] * k)), int(min(255, col[1] * k)), int(min(255, col[2] * k)))

        def roof(k):
            return shade(0.55 * k + 0.25)

        def tire(k):
            return (int(26 * k), int(26 * k), int(28 * k))

        hl, hw = L / 2, W / 2
        if shadow:  # color None = translucent shadow
            add((-hl - 0.25, hl + 0.25, hl + 0.25, -hl - 0.25), (hw + 0.15, hw + 0.15, -hw - 0.15, -hw - 0.15), (0.0,) * 4, None)
        wb = 0.5 * min(self.car_p.wheelbase, L * 0.6)
        for ax in (() if c.block else (-wb, wb)):  # tires (the upper half is hidden by the body)
            for side in (-1, 1):
                ya, yb = sorted((side * (hw - 0.30), side * (hw - 0.02)))
                box(ax - 0.34, ax + 0.34, ya, yb, 0.0, 0.62, tire)
        z0, z1 = 0.30, 0.55 * H + 0.15
        if c.block:
            box(-hl, hl, -hw, hw, 0.0, H, shade)
            z1 = H  # don't draw the cabin, windows or lights below
        else:
            box(-hl, hl, -hw, hw, z0, z1, shade)  # lower body
        cx0, cx1 = -hl + 0.85, hl - 1.25
        cw = hw - 0.12
        if not c.block:
            box(cx0, cx1, -cw, cw, z1, H, roof)  # cabin
            self._car_details(c, add, cl_x, cl_y, cx0, cx1, cw, z1, H, hl, hw)
        if not cols:
            return
        LX, LY, LZ = np.array(fx), np.array(fy), np.array(fz)  # (K, 4) body coordinates
        X, Y, Z = cam.to_cam(c.x + LX * cp - LY * sp, c.y + LX * sp + LY * cp, LZ)
        g = math.tan(math.radians(self.p.guard_deg))
        if (Z > self.p.near).all() and (np.abs(X) <= g * Z).all():  # common case: the whole car is in front, no clipping needed
            u = (cam.cx + cam.f * X / Z) * SUBPIX_SCALE
            v = (cam.cy + cam.f * Y / Z) * SUBPIX_SCALE
            q = np.round(np.stack([u, v], axis=2)).astype(np.int32)
            polys = [q[k] for k in range(len(cols))]
        else:
            polys = []
            for k in range(len(cols)):
                P = clip_all(np.stack([X[k], Y[k], Z[k]]), self.planes)
                polys.append(None if P is None else self._proj_int(P))
        for pts, cc in zip(polys, cols):
            if pts is None:
                continue
            if cc is None:
                self._blend_shadow(img, pts)
            else:
                cv2.fillConvexPoly(img, pts, self._tint(cc, fog), self.lt, SUBPIX)

    def _car_details(self, c: CarView, add, cl_x, cl_y, cx0, cx1, cw, z1, H, hl, hw) -> None:
        """Windows, tail lights, license plate, headlights (not drawn for static obstacles)."""
        glass = (70, 52, 40)
        gz = (z1 + 0.05, z1 + 0.05, H - 0.07, H - 0.07)
        if cl_x < cx0:  # rear window
            add((cx0,) * 4, (-cw + 0.12, cw - 0.12, cw - 0.12, -cw + 0.12), gz, glass)
        if cl_x > cx1:  # windshield
            add((cx1,) * 4, (cw - 0.12, -cw + 0.12, -cw + 0.12, cw - 0.12), gz, glass)
        for side in (-1, 1):  # side windows
            if side * cl_y > cw:
                add((cx0 + 0.12, cx1 - 0.12, cx1 - 0.12, cx0 + 0.12), (side * cw,) * 4, (z1 + 0.06, z1 + 0.06, H - 0.08, H - 0.08), glass)
        zl = (z1 - 0.20, z1 - 0.20, z1 - 0.04, z1 - 0.04)
        if cl_x < -hl:  # tail lights (brighter when braking) and license plate
            lc = (40, 40, 255) if c.braking else (36, 32, 150)
            for side in (-1, 1):
                ya, yb = side * (hw - 0.06), side * (hw - 0.42)
                add((-hl,) * 4, (ya, yb, yb, ya), zl, lc)
            add((-hl,) * 4, (-0.26, 0.26, 0.26, -0.26), (0.42, 0.42, 0.58, 0.58), (215, 215, 210))
        if cl_x > hl:  # headlights
            for side in (-1, 1):
                ya, yb = side * (hw - 0.08), side * (hw - 0.40)
                add((hl,) * 4, (yb, ya, ya, yb), zl, (200, 236, 246))

    def _blend_shadow(self, img: np.ndarray, pts: np.ndarray) -> None:
        x0, y0 = (pts.min(axis=0) >> SUBPIX) - 2
        x1, y1 = (pts.max(axis=0) >> SUBPIX) + 3
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(self.W, int(x1)), min(self.H, int(y1))
        if x1 <= x0 or y1 <= y0:
            return
        roi = img[y0:y1, x0:x1]
        tmp = roi.copy()
        off = np.array([x0, y0], np.int32) * SUBPIX_SCALE
        cv2.fillConvexPoly(tmp, (pts - off).astype(np.int32), (22, 22, 22), self.lt, SUBPIX)
        cv2.addWeighted(tmp, 0.6, roi, 0.4, 0.0, dst=roi)


def _true_slices(mask: np.ndarray) -> list[slice]:
    """Slices of consecutive True in a (non-circular) boolean array."""
    if not mask.any():
        return []
    m = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(m)
    starts = np.nonzero(d == 1)[0]
    ends = np.nonzero(d == -1)[0]
    return [slice(a, b) for a, b in zip(starts, ends)]
