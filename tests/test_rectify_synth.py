"""Synthetic "camera filming a TV" scene (shared by the rectify and camera-tool tests), plus tests that validate the scene itself.

Coordinates: the TV plane is in mm, origin at the top-left edge of the TV picture, x to the right, y down.
G (3×3) maps plane mm to camera pixels (pixel centers at integer coordinates).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
import pytest

from opgta6.vision.rectify import INNER_CORNER, INWARD_SIGN, apply_homography, aruco_dictionary

CAM_SIZE = (1280, 720)


# ---------------------------------------------------------------------------
# Scene
# ---------------------------------------------------------------------------


@dataclass
class TVScene:
    pic_w_mm: float = 1210.0  # 55-inch 16:9
    pic_h_mm: float = 1210.0 * 9 / 16
    bezel_mm: float = 12.0
    marker_mm: float = 60.0
    layout: str = "corner"
    offset_mm: tuple[float, float] | None = None  # None = by layout (same rule as RectifierConfig)
    marker_ids: tuple[int, int, int, int] = (0, 1, 2, 3)
    rotations: tuple[int, int, int, int] = (0, 0, 0, 0)  # how many 90° turns (counterclockwise) each marker is stuck on askew
    dict_name: str = "DICT_4X4_50"

    @property
    def quiet_mm(self) -> float:
        return self.marker_mm / 6.0

    def offset(self) -> tuple[float, float]:
        if self.offset_mm is not None:
            return self.offset_mm
        q, s = self.quiet_mm, self.marker_mm
        return (q, -(s + q)) if self.layout == "side" else (q, q)

    def picture_corners(self) -> np.ndarray:
        w, h = self.pic_w_mm, self.pic_h_mm
        return np.array([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]])

    def marker_square(self, role: int) -> np.ndarray:
        """Black-frame corners (mm), in the marker's own TL, TR, BR, BL order when upright."""
        s = self.marker_mm
        local = np.array([[0.0, 0.0], [s, 0.0], [s, s], [0.0, s]])
        inner = self.picture_corners()[role] - INWARD_SIGN[role] * np.array(self.offset())
        return local + (inner - local[INNER_CORNER[role]])

    def card(self, role: int) -> np.ndarray:
        sq = self.marker_square(role)
        q = self.quiet_mm
        return sq + np.array([[-q, -q], [q, -q], [q, q], [-q, q]])

    def extent(self) -> np.ndarray:
        """All points that must be in view (card corners + TV outer frame)."""
        b = self.bezel_mm
        tv = self.picture_corners() + np.array([[-b, -b], [b, -b], [b, b], [-b, b]])
        return np.vstack([tv] + [self.card(r) for r in range(4)])


def camera_matrix(cam_size: tuple[int, int] = CAM_SIZE, hfov_deg: float = 60.0) -> np.ndarray:
    w, h = cam_size
    f = (w / 2) / math.tan(math.radians(hfov_deg) / 2)
    return np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.0]])


def _rot(yaw: float, pitch: float, roll: float) -> np.ndarray:
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return rz @ rx @ ry


def plane_to_camera(scene: TVScene, K: np.ndarray, yaw_deg: float, pitch_deg: float, roll_deg: float,
                    fill: float, shift: tuple[float, float] = (0.0, 0.0),
                    cam_size: tuple[int, int] = CAM_SIZE) -> np.ndarray:
    """3D pose of the camera looking at the TV -> G from plane mm to camera pixels. fill = picture width as a fraction of image width (when facing head-on)."""
    R = _rot(math.radians(yaw_deg), math.radians(pitch_deg), math.radians(roll_deg))
    d = K[0, 0] * scene.pic_w_mm / (fill * cam_size[0])
    t = np.array([shift[0] * d, shift[1] * d, d])
    center = np.array([[1, 0, -scene.pic_w_mm / 2], [0, 1, -scene.pic_h_mm / 2], [0, 0, 1.0]])
    G = K @ np.column_stack([R[:, 0], R[:, 1], t]) @ center
    return G / G[2, 2]


def random_pose(scene: TVScene, rng: np.random.Generator, cam_size: tuple[int, int] = CAM_SIZE,
                fill: tuple[float, float] = (0.62, 0.70), yaw: float = 12.0, pitch: float = 8.0,
                roll: float = 4.0, shift: float = 0.03, margin_px: float = 12.0) -> np.ndarray:
    """Random perspective/rotation/scale, ensuring all four cards and the TV are inside the image."""
    K = camera_matrix(cam_size)
    for _ in range(500):
        G = plane_to_camera(
            scene, K, rng.uniform(-yaw, yaw), rng.uniform(-pitch, pitch), rng.uniform(-roll, roll),
            rng.uniform(*fill), (rng.uniform(-shift, shift), rng.uniform(-shift, shift)), cam_size,
        )
        p = apply_homography(G, scene.extent())
        w, h = cam_size
        if (p[:, 0].min() > margin_px and p[:, 1].min() > margin_px
                and p[:, 0].max() < w - 1 - margin_px and p[:, 1].max() < h - 1 - margin_px):
            return G
    raise RuntimeError("No pose found that fits the whole TV in view")


def make_game_image(w: int = 1280, h: int = 720, seed: int = 0) -> np.ndarray:
    """Textured fake game image: sky, buildings, road and lane lines, cars, minimap, HUD text."""
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.uint8)  # OpenCV 5's putText only accepts 8-bit images
    hy = int(h * 0.45)
    t = np.linspace(0, 1, hy)[:, None]
    img[:hy] = np.round(np.array([235, 190, 120]) * (1 - t) + np.array([250, 230, 200]) * t)[:, None, :]
    img[hy:] = (90, 120, 100)
    for _ in range(14):  # buildings
        bw, bh = rng.integers(40, 140), rng.integers(60, int(hy * 0.9))
        x0 = int(rng.integers(0, w - bw))
        col = rng.integers(60, 200, 3)
        cv2.rectangle(img, (x0, hy - int(bh)), (x0 + int(bw), hy), tuple(int(c) for c in col), -1)
        for yy in range(hy - int(bh) + 8, hy - 10, 18):
            for xx in range(x0 + 6, x0 + int(bw) - 10, 16):
                cv2.rectangle(img, (xx, yy), (xx + 7, yy + 9), (230, 220, 150), -1)
    road = np.array([[w * 0.47, hy], [w * 0.53, hy], [w * 0.98, h], [w * 0.02, h]], np.int32)
    cv2.fillConvexPoly(img, road, (70, 70, 72))
    cv2.line(img, (int(w * 0.475), hy), (int(w * 0.08), h), (0, 210, 230), 6)
    cv2.line(img, (int(w * 0.525), hy), (int(w * 0.92), h), (240, 240, 240), 6)
    for k in range(9):  # center dashed line
        a, b = k / 9, (k + 0.5) / 9
        ya, yb = hy + (h - hy) * a ** 1.6, hy + (h - hy) * b ** 1.6
        cv2.line(img, (w // 2, int(ya)), (w // 2, int(yb)), (240, 240, 240), max(2, int(2 + 8 * b)))
    for _ in range(5):  # cars
        y = int(rng.uniform(hy + 30, h - 60))
        s = (y - hy) / (h - hy)
        cw, ch = int(30 + 180 * s), int(20 + 110 * s)
        x = int(w / 2 + rng.uniform(-0.35, 0.35) * w * s) - cw // 2
        cv2.rectangle(img, (x, y - ch), (x + cw, y), tuple(int(c) for c in rng.integers(20, 255, 3)), -1)
        cv2.rectangle(img, (x + cw // 6, y - ch + ch // 6), (x + cw - cw // 6, y - ch // 2), (40, 30, 30), -1)
    x0, y0, x1, y1 = int(0.015 * w), int(0.73 * h), int(0.175 * w), int(0.97 * h)  # minimap
    cv2.rectangle(img, (x0, y0), (x1, y1), (60, 60, 50), -1)
    route = np.array([[(x0 + x1) // 2, y1 - 10], [(x0 + x1) // 2, y0 + 70], [x1 - 15, y0 + 40]], np.int32)
    cv2.polylines(img, [route], False, (200, 64, 255), max(3, int(0.012 * h)))
    cv2.putText(img, "88 MPH", (int(w * 0.80), int(h * 0.10)), cv2.FONT_HERSHEY_DUPLEX, 1.6, (255, 255, 255), 3)
    cv2.putText(img, "VICE CITY", (int(w * 0.04), int(h * 0.10)), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (30, 30, 30), 3)
    tex = rng.normal(0, 6, (h, w, 1))  # fine texture
    return np.clip(img + tex, 0, 255).astype(np.uint8)


def render_camera_view(scene: TVScene, game: np.ndarray, G: np.ndarray, cam_size: tuple[int, int] = CAM_SIZE,
                       *, ss: int = 2, room: float = 40.0, bezel: float = 18.0, paper: float = 235.0,
                       ink: float = 22.0) -> np.ndarray:
    """Clean (no blur, no noise) camera image, float32 BGR. Supersampled ss times, then downscaled with INTER_AREA."""
    w, h = cam_size
    W, H = w * ss, h * ss
    S = np.array([[ss, 0, (ss - 1) / 2], [0, ss, (ss - 1) / 2], [0, 0, 1.0]])
    Gs = S @ G
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    canvas = np.empty((H, W, 3), np.float32)
    canvas[:] = (room + 10 * (xx / W) - 8 * (yy / H))[..., None]

    def fill(quad_mm: np.ndarray, level: float) -> None:
        p = np.round(apply_homography(Gs, quad_mm) * 16).astype(np.int32)
        cv2.fillConvexPoly(canvas, p, (level, level, level), cv2.LINE_AA, shift=4)

    def paste(src: np.ndarray, M: np.ndarray) -> None:
        srcf = src.astype(np.float32)
        if srcf.ndim == 2:
            srcf = cv2.cvtColor(srcf, cv2.COLOR_GRAY2BGR)
        warped = cv2.warpPerspective(srcf, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        mask = cv2.warpPerspective(np.ones(src.shape[:2], np.float32), M, (W, H), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT)
        canvas[:] = canvas * (1 - mask[..., None]) + warped  # warped is already alpha-premultiplied

    b = scene.bezel_mm
    fill(scene.picture_corners() + np.array([[-b, -b], [b, -b], [b, b], [-b, b]]), bezel)
    gh, gw = game.shape[:2]
    sx, sy = scene.pic_w_mm / gw, scene.pic_h_mm / gh
    A = np.array([[sx, 0, 0.5 * sx], [0, sy, 0.5 * sy], [0, 0, 1.0]])
    paste(game, Gs @ A)
    d = aruco_dictionary(scene.dict_name)
    n = 6 * 24
    for role in range(4):
        fill(scene.card(role), paper)
        mk = cv2.aruco.generateImageMarker(d, scene.marker_ids[role], n)
        mk = np.rot90(mk, scene.rotations[role]).copy()
        mk = np.where(mk > 127, paper, ink).astype(np.float32)
        x0, y0 = scene.marker_square(role)[0]
        s = scene.marker_mm / n
        B = np.array([[s, 0, x0 + 0.5 * s], [0, s, y0 + 0.5 * s], [0, 0, 1.0]])
        paste(mk, Gs @ B)
    return cv2.resize(canvas, (w, h), interpolation=cv2.INTER_AREA)


def degrade(clean: np.ndarray, rng: np.random.Generator, *, blur: float = 1.0, noise: float = 3.0,
            gain: float = 1.0, offset: float = 0.0, channel_gain: tuple[float, float, float] = (1, 1, 1)) -> np.ndarray:
    """Optical blur -> exposure/white-balance change -> sensor noise -> uint8."""
    img = cv2.GaussianBlur(clean, (0, 0), blur) if blur > 0 else clean.copy()
    img = img * (gain * np.asarray(channel_gain, np.float32)) + offset
    if noise > 0:
        img = img + rng.normal(0, noise, img.shape).astype(np.float32)
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def ground_truth_corners(scene: TVScene, G: np.ndarray) -> np.ndarray:
    return apply_homography(G, scene.picture_corners())


def ncc(a: np.ndarray, b: np.ndarray, border: int = 6) -> float:
    """Grayscale zero-mean normalized cross-correlation (a few border pixels removed)."""
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float64) if a.ndim == 3 else a.astype(np.float64)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float64) if b.ndim == 3 else b.astype(np.float64)
    if border:
        ga, gb = ga[border:-border, border:-border], gb[border:-border, border:-border]
    ga -= ga.mean()
    gb -= gb.mean()
    return float((ga * gb).sum() / math.sqrt((ga * ga).sum() * (gb * gb).sum()))


def make_view(seed: int, layout: str = "corner", **degrade_kw) -> tuple[TVScene, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A full set of test data: (scene, game, G, camera image uint8, true corners)."""
    rng = np.random.default_rng(seed)
    scene = TVScene(layout=layout)
    game = make_game_image(seed=seed)
    G = random_pose(scene, rng, fill=(0.62, 0.70) if layout == "corner" else (0.70, 0.80))
    clean = render_camera_view(scene, game, G)
    kw = dict(blur=1.0, noise=3.0, gain=float(rng.uniform(0.7, 1.15)), offset=float(rng.uniform(-15, 15)),
              channel_gain=tuple(float(x) for x in rng.uniform(0.92, 1.08, 3)))
    kw.update(degrade_kw)
    cam = degrade(clean, rng, **kw)
    return scene, game, G, cam, ground_truth_corners(scene, G)


# ---------------------------------------------------------------------------
# Validate the synthetic scene itself (pixel conventions, ground truth)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layout", ["corner", "side"])
def test_synthetic_markers_match_ground_truth(layout: str) -> None:
    rng = np.random.default_rng(3)
    scene = TVScene(layout=layout)
    G = random_pose(scene, rng, fill=(0.65, 0.7))
    cam = np.clip(render_camera_view(scene, make_game_image(seed=3), G), 0, 255).astype(np.uint8)
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    corners, ids, _ = cv2.aruco.ArucoDetector(aruco_dictionary(scene.dict_name), p).detectMarkers(cam)
    found = {int(i): c.reshape(4, 2) for c, i in zip(corners, np.asarray(ids).reshape(-1), strict=True)}
    assert set(found) == {0, 1, 2, 3}
    for role in range(4):
        gt = apply_homography(G, scene.marker_square(role))
        err = np.linalg.norm(found[scene.marker_ids[role]] - gt, axis=1).max()
        assert err < 0.6, (role, err)


def test_scene_fits_in_view_for_both_layouts() -> None:
    rng = np.random.default_rng(0)
    for layout in ("corner", "side"):
        scene = TVScene(layout=layout)
        G = random_pose(scene, rng)
        p = apply_homography(G, scene.extent())
        assert p.min() > 0 and p[:, 0].max() < CAM_SIZE[0] and p[:, 1].max() < CAM_SIZE[1]
