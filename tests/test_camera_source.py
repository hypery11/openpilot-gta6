"""Tests for CameraSource (with a fake VideoCapture) and VideoFileSource (with small self-generated videos).

The dev machine (Mac mini) has no camera, so CameraSource's capture logic is tested with fake devices injected via capture_factory;
real AVFoundation is only tested for "with no camera it fails cleanly and shows no authorization dialog".
"""

from __future__ import annotations

import itertools
import json
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from opgta6.protocol import FMT_BGR24
from opgta6.sources import camera as camera_mod
from opgta6.sources.camera import (
    CameraError,
    CameraInfo,
    CameraPermissionError,
    CameraSource,
    LatestFrameSlot,
    camera_authorization_status,
    list_cameras,
    parse_system_profiler,
    resolve_camera,
)
from opgta6.sources.video import VideoFileSource, list_image_files
from opgta6.types import Frame

# ---------------------------------------------------------------------------
# Fake camera
# ---------------------------------------------------------------------------


class FakeCapture:
    """Simulates cv2.VideoCapture: grab() produces new frames at fps; image brightness = frame number % 256."""

    def __init__(self, fps: float = 200.0, size: tuple[int, int] = (64, 48), fail_after: int | None = None,
                 opened: bool = True) -> None:
        self.fps = fps
        self.size = size
        self.fail_after = fail_after
        self.opened = opened
        self.n = 0
        self.props: list[tuple[int, float]] = []
        self.released = threading.Event()
        self.grab_ns: list[int] = []

    def isOpened(self) -> bool:
        return self.opened

    def set(self, prop: int, value: float) -> bool:
        self.props.append((prop, value))
        return True

    def get(self, prop: int) -> float:
        return 30.0 if prop == cv2.CAP_PROP_FPS else 0.0

    def grab(self) -> bool:
        if self.fail_after is not None and self.n >= self.fail_after:
            time.sleep(0.002)
            return False
        time.sleep(1.0 / self.fps)
        self.n += 1
        self.grab_ns.append(time.monotonic_ns())
        return True

    def retrieve(self) -> tuple[bool, np.ndarray]:
        w, h = self.size
        return True, np.full((h, w, 3), self.n % 256, np.uint8)

    def release(self) -> None:
        self.released.set()


def _source_with(fake: FakeCapture, **kw) -> CameraSource:
    return CameraSource(0, capture_factory=lambda index: fake, **kw)


def test_camera_source_latest_frame_semantics() -> None:
    fake = FakeCapture(fps=200.0)
    cam = _source_with(fake)
    cam.start()
    try:
        assert fake.props[:3] == [(cv2.CAP_PROP_FRAME_WIDTH, 1280), (cv2.CAP_PROP_FRAME_HEIGHT, 720),
                                  (cv2.CAP_PROP_FPS, 30.0)]  # width/height first, then FPS
        frames = [cam.read(0.5) for _ in range(5)]
        assert all(f is not None for f in frames)
        seqs = [f.seq for f in frames]
        assert seqs == sorted(set(seqs))  # each one newer than the last
        for f in frames:
            assert (f.fmt, f.source, f.width, f.height) == (FMT_BGR24, "camera", 64, 48)
            assert f.data.shape == (48, 64, 3) and int(f.data[0, 0, 0]) == f.seq % 256
            # the timestamp is taken when grab returns, not at read() time
            assert fake.grab_ns[f.seq - 1] <= f.t_capture_ns < fake.grab_ns[f.seq - 1] + 5_000_000
        assert all(b.t_capture_ns > a.t_capture_ns for a, b in itertools.pairwise(frames))
        # slow consumer: wait until the camera has grabbed at least 8 more frames (a slow CI machine can't just sleep a fixed time); the ones in between get dropped
        t_end = time.monotonic() + 1.0
        time.sleep(0.1)
        while len(fake.grab_ns) < frames[-1].seq + 8 and time.monotonic() < t_end:
            time.sleep(0.01)
        late = cam.read(0.5)
        assert late is not None and late.seq > frames[-1].seq + 5
        st = cam.stats()
        assert st["dropped"] >= 5 and st["returned"] == 6 and st["width"] == 64 and st["reported_fps"] == 30.0
    finally:
        cam.stop()
    assert fake.released.is_set()
    assert cam.read(0.01) is None  # no new frames after stop
    # the reported rate is the measured capture rate, not the 30 fps the driver claims: the same moving average over the fake
    # camera's own grab times. (Its median interval is another number when a busy machine stalls now and then.)
    expected = 0.0
    for dt in np.diff(fake.grab_ns[: cam._seq]):
        expected = 1e9 / dt if expected == 0 else 0.9 * expected + 0.1 * 1e9 / dt
    assert 0.5 * expected < cam.fps < 1.5 * expected


def test_camera_read_timeout_returns_none() -> None:
    cam = _source_with(FakeCapture(fps=4.0))
    cam.start()
    try:
        assert cam.read(1.0) is not None
        t = time.monotonic()
        assert cam.read(0.02) is None
        assert time.monotonic() - t < 0.2
    finally:
        cam.stop()


def test_camera_grab_failures_surface_as_error() -> None:
    cam = _source_with(FakeCapture(fps=500.0, fail_after=3), max_grab_failures=3)
    cam.start()
    try:
        with pytest.raises(CameraError):
            for _ in range(50):
                cam.read(0.1)
    finally:
        cam.stop()


def test_camera_no_first_frame_is_an_error() -> None:
    fake = FakeCapture(fail_after=0)
    with pytest.raises(CameraError, match="no frames were received"):
        _source_with(fake, first_frame_timeout_s=0.1).start()
    assert fake.released.is_set()


def test_camera_read_before_start() -> None:
    with pytest.raises(CameraError):
        CameraSource(0).read()


# ---------------------------------------------------------------------------
# Permission and open failures (without touching real AVFoundation)
# ---------------------------------------------------------------------------


def _forbid_real_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(index: int):
        raise AssertionError("the real cv2.VideoCapture must not be called")

    monkeypatch.setattr(camera_mod, "_default_capture_factory", boom)


@pytest.mark.parametrize("status", ["denied", "restricted"])
def test_camera_permission_denied(monkeypatch: pytest.MonkeyPatch, status: str) -> None:
    _forbid_real_capture(monkeypatch)
    monkeypatch.setattr(camera_mod, "camera_authorization_status", lambda: status)
    with pytest.raises(CameraPermissionError) as ei:
        CameraSource(0).start()
    msg = str(ei.value)
    assert "Privacy & Security" in msg and "tccutil reset Camera" in msg


def test_camera_permission_not_determined_without_request(monkeypatch: pytest.MonkeyPatch) -> None:
    _forbid_real_capture(monkeypatch)
    monkeypatch.setattr(camera_mod, "camera_authorization_status", lambda: "not_determined")
    with pytest.raises(CameraPermissionError, match="has not been granted yet"):
        CameraSource(0, request_permission=False).start()


def test_camera_open_failure_lists_devices(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(camera_mod, "camera_authorization_status", lambda: "authorized")
    monkeypatch.setattr(camera_mod, "_default_capture_factory", lambda index: FakeCapture(opened=False))
    monkeypatch.setattr(camera_mod, "list_cameras", lambda: [CameraInfo(0, "FaceTime HD Camera", "ABC")])
    with pytest.raises(CameraError, match="FaceTime HD Camera") as ei:
        CameraSource(3).start()
    assert not isinstance(ei.value, CameraPermissionError)


def test_camera_permission_granted_while_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    """Not yet authorized on the first open (OpenCV shows the dialog and fails); reopening succeeds after the user clicks Allow."""
    statuses = iter(["not_determined", "not_determined", "not_determined", "authorized"])
    monkeypatch.setattr(camera_mod, "camera_authorization_status", lambda: next(statuses, "authorized"))
    monkeypatch.setattr(camera_mod, "list_cameras", lambda: [CameraInfo(0, "FaceTime HD Camera", "ABC")])
    caps = iter([FakeCapture(opened=False), FakeCapture()])
    monkeypatch.setattr(camera_mod, "_default_capture_factory", lambda index: next(caps))
    cam = CameraSource(0, permission_timeout_s=5.0)
    cam.start()
    try:
        assert cam.read(0.5) is not None
    finally:
        cam.stop()


@pytest.mark.skipif(sys.platform != "darwin", reason="TCC is only queried on macOS")
def test_authorization_status_is_queryable() -> None:
    assert camera_authorization_status() in {"authorized", "denied", "restricted", "not_determined", "unknown"}


@pytest.mark.skipif(sys.platform != "darwin", reason="AVFoundation is macOS-only")
def test_real_camera_reports_cleanly_when_absent() -> None:
    if list_cameras():
        pytest.skip("this machine has a camera; automated tests don't open a real camera")
    t = time.monotonic()
    with pytest.raises(CameraError):
        CameraSource(0, permission_timeout_s=1.0).start()
    assert time.monotonic() - t < 15


# ---------------------------------------------------------------------------
# Camera list and name resolution
# ---------------------------------------------------------------------------

PROFILER_JSON = json.dumps({
    "SPCameraDataType": [
        {"_name": "FaceTime HD Camera", "spcamera_model-id": "FaceTime HD Camera",
         "spcamera_unique-id": "47B4B64B70674B9CAD2BAE273A71F4B5"},
        {"_name": "OBS Virtual Camera", "spcamera_model-id": "OBS Virtual Camera",
         "spcamera_unique-id": "7626645E-4425-469E-9D8B-97E0FA59AC75"},
        {"_name": "USB Camera", "spcamera_model-id": "UVC Camera VendorID_1133 ProductID_2085",
         "spcamera_unique-id": "0x1410000046d0825"},
        {"_name": "USB Camera", "spcamera_model-id": "UVC Camera VendorID_1133 ProductID_2085",
         "spcamera_unique-id": "0x1420000046d0825"},
    ]
})


def test_parse_system_profiler_sorts_by_unique_id_like_opencv() -> None:
    cams = parse_system_profiler(PROFILER_JSON)
    assert [c.unique_id for c in cams] == sorted(c.unique_id for c in cams)
    assert [c.index for c in cams] == [0, 1, 2, 3]
    assert [c.name for c in cams] == ["USB Camera", "USB Camera", "FaceTime HD Camera", "OBS Virtual Camera"]
    assert parse_system_profiler('{"SPCameraDataType": []}') == []
    assert parse_system_profiler("{}") == []


def test_resolve_camera_by_index_name_and_uid() -> None:
    cams = parse_system_profiler(PROFILER_JSON)
    assert resolve_camera(1, cams)[0] == 1
    assert resolve_camera("2", cams) == (2, cams[2])
    assert resolve_camera("facetime", cams)[0] == 2
    assert resolve_camera("FaceTime HD Camera", cams)[1].name == "FaceTime HD Camera"
    assert resolve_camera("0x1420000046d0825", cams)[0] == 1  # uniqueID tells apart cameras with the same name
    with pytest.raises(CameraError, match="multiple cameras"):
        resolve_camera("USB Camera", cams)
    with pytest.raises(CameraError, match="No camera named"):
        resolve_camera("Continuity", cams)
    with pytest.raises(CameraError):
        resolve_camera(-1, cams)


def test_latest_frame_slot_error_propagates() -> None:
    slot = LatestFrameSlot()
    f = Frame(seq=1, t_capture_ns=1, width=1, height=1, fmt=FMT_BGR24, data=np.zeros((1, 1, 3), np.uint8))
    slot.publish(f)
    assert slot.wait_newer(0, 0.0) is f
    assert slot.wait_newer(1, 0.01) is None
    slot.close(CameraError("x"))
    with pytest.raises(CameraError):
        slot.wait_newer(1, 0.01)


# ---------------------------------------------------------------------------
# VideoFileSource
# ---------------------------------------------------------------------------

N_FRAMES = 30


def _level(i: int) -> int:
    return 10 + 8 * i


def _decode_index(img: np.ndarray) -> int:
    return int(round((float(img.mean()) - 10) / 8))


@pytest.fixture(scope="module")
def video_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    p = tmp_path_factory.mktemp("video") / "clip.mp4"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (160, 120))
    assert w.isOpened()
    for i in range(N_FRAMES):
        w.write(np.full((120, 160, 3), _level(i), np.uint8))
    w.release()
    return p


def test_video_fast_mode_reads_every_frame_in_order(video_path: Path) -> None:
    src = VideoFileSource(video_path, fast=True)
    src.start()
    t = time.monotonic()
    frames = []
    while (f := src.read()) is not None:
        frames.append(f)
    src.stop()
    assert time.monotonic() - t < 2.0
    assert src.finished
    assert [f.frame_index for f in frames] == list(range(N_FRAMES))
    assert [f.seq for f in frames] == list(range(1, N_FRAMES + 1))
    assert [_decode_index(f.data) for f in frames] == list(range(N_FRAMES))
    assert all((f.fmt, f.source, f.width, f.height) == (FMT_BGR24, "video", 160, 120) for f in frames)
    dt = np.diff([f.t_capture_ns for f in frames]) / 1e6  # fast mode synthesizes timestamps by default
    assert np.allclose(dt, 1000 / 30, atol=0.5)


def test_video_realtime_paces_frames(video_path: Path) -> None:
    t_open = time.monotonic_ns()  # start() comes after this: frame i can be released no earlier than t_open + i/30 s
    with VideoFileSource(video_path) as src:
        assert src.fps == pytest.approx(30.0) and src.frame_count == N_FRAMES
        t0 = time.monotonic()
        frames = [src.read(0.5) for _ in range(10)]
        elapsed = time.monotonic() - t0
    assert all(f is not None for f in frames)
    # a reader that comes more than one frame late loses that frame, as meant (next test): a slow machine may lose one or two here
    # (CI, 2027-01-01: frame 6). Every frame in order is checked in fast mode
    idx = np.array([f.frame_index for f in frames])
    assert idx[0] == 0 and np.all(np.diff(idx) >= 1) and idx[-1] <= 12
    assert 0.22 < elapsed < 0.8  # 9 intervals × 33 ms
    t = np.array([f.t_capture_ns for f in frames])
    # wall-clock timestamps: released on the video timeline, never early (on a slow machine, when decoding lags it releases frames back to back to catch up, so those intervals are short,
    # so we don't check each interval, only that no frame is earlier than its due time)
    due = t_open + idx * (1e9 / 30.0)
    assert np.all(t >= due - 2e6)


def test_video_realtime_drops_frames_for_slow_consumer(video_path: Path) -> None:
    with VideoFileSource(video_path) as src:
        first = src.read(0.5)
        time.sleep(0.25)  # about 7 frames
        later = src.read(0.5)
    assert first is not None and later is not None
    assert later.frame_index - first.frame_index >= 5
    assert _decode_index(later.data) == later.frame_index


def test_video_loop_keeps_synthetic_timestamps_monotonic(video_path: Path) -> None:
    src = VideoFileSource(video_path, fast=True, loop=True, max_frames=70)
    frames = list(src)
    src.stop()
    assert len(frames) == 70 and src.finished
    assert [f.frame_index for f in frames[28:33]] == [28, 29, 0, 1, 2]
    dt = np.diff([f.t_capture_ns for f in frames]) / 1e6
    assert np.allclose(dt, 1000 / 30, atol=0.5)  # evenly spaced across loops too


def test_video_speed_and_realtime_synthetic_timestamps(video_path: Path) -> None:
    src = VideoFileSource(video_path, speed=4.0, synthetic_ts=True)
    t0 = time.monotonic()
    frames = [f for f in src]  # __iter__ starts automatically and reads to the end
    elapsed = time.monotonic() - t0
    src.stop()
    assert elapsed < 0.6 and frames[-1].frame_index == N_FRAMES - 1
    seq_ok = [f.frame_index for f in frames]
    assert seq_ok == sorted(seq_ok)
    dt = np.diff([f.t_capture_ns for f in frames]) / 1e6 / np.diff(seq_ok)
    assert np.allclose(dt, 1000 / 30, atol=0.5)  # synthetic timestamps follow the video timeline, unaffected by the speed multiplier


def test_image_directory_source(tmp_path: Path) -> None:
    for i in range(1, 13):
        cv2.imwrite(str(tmp_path / f"frame_{i}.png"), np.full((24, 32, 3), _level(i), np.uint8))
    (tmp_path / "notes.txt").write_text("not an image")
    assert [p.name for p in list_image_files(tmp_path)][:3] == ["frame_1.png", "frame_2.png", "frame_3.png"]
    src = VideoFileSource(tmp_path, fast=True, fps=10.0)
    src.start()
    frames = list(src)
    src.stop()
    assert [_decode_index(f.data) for f in frames] == list(range(1, 13))  # natural order: 2 before 10
    assert all(f.source == "images" for f in frames)
    assert np.allclose(np.diff([f.t_capture_ns for f in frames]) / 1e6, 100.0, atol=0.01)


def test_single_image_and_errors(tmp_path: Path) -> None:
    img = tmp_path / "one.jpg"
    cv2.imwrite(str(img), np.full((10, 20, 3), 100, np.uint8))
    with VideoFileSource(img, fast=True, loop=True, max_frames=3) as src:
        frames = list(src)
    assert len(frames) == 3 and all(f.frame_index == 0 for f in frames)
    with pytest.raises(FileNotFoundError):
        VideoFileSource(tmp_path / "missing.mp4").start()
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError):
        VideoFileSource(empty).start()
    with pytest.raises(RuntimeError):
        VideoFileSource(img).read()
