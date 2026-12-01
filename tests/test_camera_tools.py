"""Tests for the camera-version tools: make_markers, calibrate_camera, camera_preview (headless), camera_caps.swift."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from opgta6.vision.rectify import LensIntrinsics, aruco_dictionary
from test_rectify_synth import (
    TVScene,
    camera_matrix,
    degrade,
    ground_truth_corners,
    make_game_image,
    plane_to_camera,
    render_camera_view,
)

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"


def run_tool(script: str, *args: str, timeout: float = 120) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(TOOLS / script), *args], cwd=ROOT, capture_output=True,
                          text=True, timeout=timeout)


# ---------------------------------------------------------------------------
# make_markers
# ---------------------------------------------------------------------------


def _detect(img: np.ndarray) -> dict[int, np.ndarray]:
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(aruco_dictionary("DICT_4X4_50"), p)
    corners, ids, _ = det.detectMarkers(img)
    return {} if ids is None else {int(i): c.reshape(4, 2) for c, i in zip(corners, np.asarray(ids).reshape(-1), strict=True)}


def test_make_markers_single_page(tmp_path: Path) -> None:
    r = run_tool("make_markers.py", "--size-mm", "60", "--out-dir", str(tmp_path))
    assert r.returncode == 0, r.stderr
    pdf, png = tmp_path / "markers_a4.pdf", tmp_path / "markers_a4_p1.png"
    assert pdf.exists() and png.exists() and not (tmp_path / "markers_a4_p2.png").exists()
    raw = png.read_bytes()
    assert raw[33 + 4:33 + 8] == b"pHYs"  # 300 dpi = 11811 px/m, right after IHDR
    assert int.from_bytes(raw[33 + 8:33 + 12], "big") == round(300 / 0.0254)
    img = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
    assert img.shape == (3508, 2480)  # A4 portrait @ 300 dpi
    found = _detect(img)
    assert set(found) == {0, 1, 2, 3}
    for c in found.values():
        side_mm = np.linalg.norm(c[1] - c[0]) / 300 * 25.4
        assert abs(side_mm - 60.0) < 0.3
    # TL, TR on the top row, BR, BL on the bottom row; markers must be upright (ArUco corner 0 at top left)
    assert found[0][:, 1].mean() < found[2][:, 1].mean() and found[0][:, 0].mean() < found[1][:, 0].mean()
    for c in found.values():
        assert c[0, 0] < c[1, 0] and c[0, 1] < c[3, 1]
    data = pdf.read_bytes()
    assert data.startswith(b"%PDF-1.4") and data.rstrip().endswith(b"%%EOF")
    assert re.search(rb"/MediaBox \[0 0 595\.27\d+ 841\.88\d+\]", data)
    assert b"/Count 1" in data and b"/Width 2480 /Height 3508" in data
    assert "offset" in r.stdout


def test_make_markers_large_size_uses_two_landscape_pages(tmp_path: Path) -> None:
    r = run_tool("make_markers.py", "--size-mm", "80", "--out-dir", str(tmp_path), "--name", "big")
    assert r.returncode == 0, r.stderr
    pages = [cv2.imread(str(tmp_path / f"big_p{i}.png"), cv2.IMREAD_GRAYSCALE) for i in (1, 2)]
    assert all(p.shape == (2480, 3508) for p in pages)  # landscape
    ids = set(_detect(pages[0])) | set(_detect(pages[1]))
    assert ids == {0, 1, 2, 3}
    assert b"/Count 2" in (tmp_path / "big.pdf").read_bytes()
    bad = run_tool("make_markers.py", "--size-mm", "120", "--out-dir", str(tmp_path))
    assert bad.returncode == 2 and "50–80" in bad.stderr


# ---------------------------------------------------------------------------
# calibrate_camera
# ---------------------------------------------------------------------------

K_TRUE = np.array([[1050.0, 0, 645.0], [0, 1050.0, 355.0], [0, 0, 1]])
DIST_TRUE = np.array([-0.18, 0.05, 0.0008, -0.0006, 0.0])


def _render_board_views(out_dir: Path, n: int = 16, size: tuple[int, int] = (1280, 720), seed: int = 0) -> None:
    """Photos of a 9x6 chessboard in various poses with known K and distortion."""
    rng = np.random.default_rng(seed)
    w, h = size
    cols, rows, sq, S, m = 9, 6, 25.0, 64, 64
    board = np.full(((rows + 1) * S + 2 * m, (cols + 1) * S + 2 * m), 255, np.uint8)
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 0:
                board[m + r * S:m + (r + 1) * S, m + c * S:m + (c + 1) * S] = 0
    M = np.array([[sq / S, 0, -(m + S - 0.5) * sq / S], [0, sq / S, -(m + S - 0.5) * sq / S], [0, 0, 1]])
    grid = np.stack(np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64)), -1)
    und = cv2.undistortPoints(grid.reshape(-1, 1, 2), K_TRUE, DIST_TRUE, P=K_TRUE,
                              criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-9))
    und = und.reshape(h, w, 2).astype(np.float32)
    obj = np.array([[i * sq, j * sq, 0.0] for j in range(rows) for i in range(cols)])
    out_dir.mkdir(parents=True, exist_ok=True)
    k = 0
    while k < n:
        R = cv2.Rodrigues(np.radians(rng.uniform([-35, -35, -20], [35, 35, 20])))[0]
        ray = np.linalg.inv(K_TRUE) @ np.array([rng.uniform(0.15, 0.85) * w, rng.uniform(0.15, 0.85) * h, 1.0])
        t = ray * rng.uniform(420, 750) - R @ np.array([4 * sq, 2.5 * sq, 0])
        P = K_TRUE @ np.column_stack([R[:, 0], R[:, 1], t])
        ideal = (obj[:, :2] @ P[:, :2].T + P[:, 2])
        ideal = ideal[:, :2] / ideal[:, 2:]
        if ideal.min() < 30 or ideal[:, 0].max() > w - 30 or ideal[:, 1].max() > h - 30:
            continue
        img = cv2.warpPerspective(board, P @ M, (w, h), flags=cv2.INTER_LINEAR, borderValue=128)
        img = cv2.remap(img, und[..., 0], und[..., 1], cv2.INTER_LINEAR, borderValue=128)
        img = cv2.GaussianBlur(img, (0, 0), 0.8)
        img = np.clip(img * 0.8 + 25 + rng.normal(0, 2.5, img.shape), 0, 255).astype(np.uint8)
        k += 1
        cv2.imwrite(str(out_dir / f"view_{k:02d}.png"), img)


def test_calibrate_camera_recovers_known_intrinsics(tmp_path: Path) -> None:
    views = tmp_path / "views"
    _render_board_views(views)
    out = tmp_path / "intrinsics.json"
    r = run_tool("calibrate_camera.py", "--images", str(views), "--board", "9x6", "--square-mm", "25",
                 "--out", str(out))
    assert r.returncode == 0, r.stdout + r.stderr
    intr = LensIntrinsics.load(out)
    assert intr.image_size == (1280, 720)
    assert abs(intr.K[0, 0] / K_TRUE[0, 0] - 1) < 0.01 and abs(intr.K[1, 1] / K_TRUE[1, 1] - 1) < 0.01
    assert abs(intr.K[0, 2] - K_TRUE[0, 2]) < 5 and abs(intr.K[1, 2] - K_TRUE[1, 2]) < 5
    assert abs(intr.dist[0] - DIST_TRUE[0]) < 0.02 and abs(intr.dist[1] - DIST_TRUE[1]) < 0.05
    assert intr.rms_px is not None and intr.rms_px < 0.5
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["kind"] == "opgta6.lens_intrinsics" and d["meta"]["views"] >= 12 and 55 < d["hfov_deg"] < 70


def test_calibrate_camera_make_board(tmp_path: Path) -> None:
    r = run_tool("calibrate_camera.py", "--make-board", str(tmp_path / "board.pdf"), "--board", "9x6",
                 "--square-mm", "25")
    assert r.returncode == 0, r.stderr
    img = cv2.imread(str(tmp_path / "board.png"), cv2.IMREAD_GRAYSCALE)
    assert img.shape == (2480, 3508)
    small = cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    ok, corners = cv2.findChessboardCornersSB(small, (9, 6))
    assert ok
    sq_mm = np.median(np.linalg.norm(np.diff(corners.reshape(6, 9, 2), axis=1), axis=2)) / 0.25 / 300 * 25.4
    assert abs(sq_mm - 25.0) < 0.2
    assert (tmp_path / "board.pdf").read_bytes().startswith(b"%PDF")


# ---------------------------------------------------------------------------
# camera_preview (no window)
# ---------------------------------------------------------------------------


def test_camera_preview_headless_locks_and_saves(tmp_path: Path) -> None:
    scene = TVScene(layout="side")
    G = plane_to_camera(scene, camera_matrix(), -4.0, 2.0, 1.5, 0.74)
    rng = np.random.default_rng(1)
    video = tmp_path / "tv.mp4"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (1280, 720))
    clean = render_camera_view(scene, make_game_image(seed=2), G)
    for _ in range(20):
        w.write(degrade(clean, rng))
    w.release()
    calib = tmp_path / "screen.json"
    snaps = tmp_path / "snaps"
    r = run_tool("camera_preview.py", "--video", str(video), "--fast", "--headless", "--no-load",
                 "--calib", str(calib), "--layout", "side", "--lock-frames", "8", "--stop-when-locked",
                 "--save-on-exit", "--snapshot-dir", str(snaps))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "LOCKED" in r.stdout
    d = json.loads(calib.read_text(encoding="utf-8"))
    assert d["locked"] and d["config"]["layout"] == "side"
    err = np.linalg.norm(np.array(d["corners_cam"]) - ground_truth_corners(scene, G), axis=1)
    assert err.max() < 2.0, err
    names = sorted(p.name.split("_")[-1] for p in snaps.iterdir())
    assert names == ["annotated.png", "raw.png", "screen.png"]
    # the second run reads the calibration file back and starts out locked
    r2 = run_tool("camera_preview.py", "--video", str(video), "--fast", "--headless", "--calib", str(calib),
                  "--frames", "3")
    assert r2.returncode == 0 and "(locked," in r2.stdout and "LOCKED" in r2.stdout


def test_camera_preview_missing_video_fails_cleanly(tmp_path: Path) -> None:
    r = run_tool("camera_preview.py", "--video", str(tmp_path / "nope.mp4"), "--headless", "--no-load",
                 "--calib", str(tmp_path / "c.json"))
    assert r.returncode == 2 and "not found" in r.stderr


# ---------------------------------------------------------------------------
# camera_caps.swift
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform != "darwin" or shutil.which("swift") is None, reason="needs macOS and Swift")
def test_camera_caps_swift_runs() -> None:
    r = subprocess.run(["swift", str(TOOLS / "camera_caps.swift")], cwd=ROOT, capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0, r.stderr
    assert "camera permission" in r.stdout and "system video effects" in r.stdout
    assert "OpenCV index 0" in r.stdout or "no video capture devices found" in r.stdout
    bad = subprocess.run(["swift", str(TOOLS / "camera_caps.swift"), "--bogus"], cwd=ROOT, capture_output=True,
                         text=True, timeout=300)
    assert bad.returncode == 2
