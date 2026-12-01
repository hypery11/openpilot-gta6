"""MacBook built-in camera (AVFoundation) video source: `CameraSource`.

The camera version of "a comma on the windshield": the MacBook's 720p FaceTime HD camera films the TV.

- OpenCV's AVFoundation backend: `cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)`, requesting 1280×720@30.
- A background thread grabs continuously and keeps only the newest frame; the timestamp is `time.monotonic_ns()` taken the moment `grab()` returns.
- Outputs BGR24 `Frame`s (source = "camera").
- Cameras can be selected by index or name; names are resolved by parsing `system_profiler SPCameraDataType -json`.
- When camera permission is denied it raises `CameraPermissionError`, with fix-up steps in the message.

This module relies on the following behaviour of OpenCV (5.x, modules/videoio/src/cap_avfoundation_mac.mm):

- Device list = devicesWithMediaType(video) + devicesWithMediaType(muxed), then sorted by uniqueID;
  the index is the position after sorting. So for name -> index we also sort the cameras listed by system_profiler by uniqueID.
  `swift tools/camera_caps.swift` prints each device's OpenCV index using the same rule, for cross-checking.
- The default sessionPreset is Medium, so width and height must be set explicitly; FPS must be set after width and height
  (it locks activeVideoMin/MaxFrameDuration to the same value, so the camera won't drop its frame rate in the dark).
- `grab()` waits at most 1 second; the output is always a 3-channel BGRA -> BGR image.
- When permission is not yet determined, OpenCV calls requestAccessForMediaType to show the system authorization dialog, but that open fails;
  we poll the authorization status and open again after the user clicks "Allow".

macOS has no public manual-exposure API; the built-in camera's exposure/white balance is always automatic. Brightness drift is
handled in `opgta6/vision/rectify.py` (brightness normalization).
"""

from __future__ import annotations

import ctypes
import ctypes.util
import json
import logging
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any
from collections.abc import Callable

import cv2
import numpy as np

from ..protocol import FMT_BGR24
from ..types import Frame

__all__ = [
    "CameraError",
    "CameraInfo",
    "CameraPermissionError",
    "CameraSource",
    "LatestFrameSlot",
    "camera_authorization_status",
    "list_cameras",
    "parse_system_profiler",
    "resolve_camera",
]

log = logging.getLogger(__name__)


class CameraError(RuntimeError):
    """The camera cannot be opened or capture was interrupted."""


class CameraPermissionError(CameraError):
    """macOS camera permission (TCC) is denied, restricted or not yet granted."""


# ---------------------------------------------------------------------------
# single-slot buffer that keeps only the newest frame (shared by the camera and real-time video playback)
# ---------------------------------------------------------------------------


class LatestFrameSlot:
    """Single-slot buffer from producer thread -> consumer: a new frame overwrites the old one (older frames are dropped)."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._frame: Frame | None = None
        self._closed = False
        self._error: BaseException | None = None

    def publish(self, frame: Frame) -> None:
        with self._cond:
            self._frame = frame
            self._cond.notify_all()

    def close(self, error: BaseException | None = None) -> None:
        """The producer has finished; if error is given, later wait_newer calls raise it."""
        with self._cond:
            self._closed = True
            if error is not None and self._error is None:
                self._error = error
            self._cond.notify_all()

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def latest(self) -> Frame | None:
        return self._frame

    def wait_newer(self, last_seq: int, timeout_s: float) -> Frame | None:
        """Wait for a frame with seq > last_seq; returns None on timeout or when the producer has finished."""
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._cond:
            while True:
                f = self._frame
                if f is not None and f.seq > last_seq:
                    return f
                if self._error is not None:
                    raise self._error
                if self._closed:
                    return None
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cond.wait(remaining)


# ---------------------------------------------------------------------------
# Camera permission (TCC)
# ---------------------------------------------------------------------------

_AUTH_NAMES = {0: "not_determined", 1: "restricted", 2: "denied", 3: "authorized"}


def camera_authorization_status() -> str:
    """Query the camera permission of the current process without showing the authorization dialog.

    Returns "authorized", "denied", "restricted" or "not_determined"; "unknown" on non-macOS or if the query fails.
    The permission belongs to the "responsible app": when run from a terminal, that is the terminal (Terminal, iTerm, VS Code…).
    Uses only the standard-library ctypes to call [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeVideo].
    """
    if sys.platform != "darwin":
        return "unknown"
    try:
        objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc") or "/usr/lib/libobjc.dylib")
        avf = ctypes.cdll.LoadLibrary(
            ctypes.util.find_library("AVFoundation")
            or "/System/Library/Frameworks/AVFoundation.framework/AVFoundation"
        )
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        cls = objc.objc_getClass(b"AVCaptureDevice")
        sel = objc.sel_registerName(b"authorizationStatusForMediaType:")
        media = ctypes.c_void_p.in_dll(avf, "AVMediaTypeVideo").value
        if not cls or not sel or not media:
            return "unknown"
        # on arm64, objc_msgSend must be called with the exact prototype of the target method (not variadic)
        proto = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
        send = proto(("objc_msgSend", objc))
        return _AUTH_NAMES.get(int(send(cls, sel, media)), "unknown")
    except Exception:  # noqa: BLE001 — if the query fails, treat it as unknown; opening the camera is unaffected
        return "unknown"


def _permission_message(status: str) -> str:
    head = {
        "denied": "Camera permission was denied.",
        "restricted": "Camera permission is restricted (possibly by Screen Time or an MDM profile).",
        "not_determined": "Camera permission has not been granted yet.",
    }.get(status, "Cannot get camera permission.")
    return (
        f"{head}\n"
        "How to fix:\n"
        "  1. Open System Settings → Privacy & Security → Camera, allow the app you use to run this program"
        " (Terminal, iTerm, VS Code…), then fully quit and reopen that app.\n"
        "  2. Or run `tccutil reset Camera` to reset it, then run again; the system will ask again.\n"
        "  3. Over SSH the authorization dialog cannot appear: start tmux in a terminal on the MacBook itself first, "
        "then `tmux attach` from SSH and run it there."
    )


# ---------------------------------------------------------------------------
# Camera list and name resolution
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CameraInfo:
    """One camera. index is the OpenCV AVFoundation index (position after sorting by uniqueID)."""

    index: int
    name: str
    unique_id: str = ""
    model_id: str = ""


def _first_value_with(d: dict[str, Any], needle: str) -> str:
    for k, v in d.items():
        if needle in k.lower() and isinstance(v, str):
            return v
    return ""


def parse_system_profiler(text: str) -> list[CameraInfo]:
    """Parse the output of `system_profiler SPCameraDataType -json`.

    Sorted by uniqueID (OpenCV uses NSString compare:; the IDs are all ASCII, so this equals Python string comparison).
    """
    data = json.loads(text)
    items = data.get("SPCameraDataType") if isinstance(data, dict) else None
    if not isinstance(items, list):
        items = []
    rows: list[tuple[str, str, str]] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        name = str(it.get("_name", "")).strip()
        uid = str(it.get("spcamera_unique-id") or _first_value_with(it, "unique")).strip()
        model = str(it.get("spcamera_model-id") or _first_value_with(it, "model")).strip()
        rows.append((name, uid, model))
    if rows and all(r[1] for r in rows):
        rows.sort(key=lambda r: r[1])
    return [CameraInfo(i, name, uid, model) for i, (name, uid, model) in enumerate(rows)]


def list_cameras(timeout_s: float = 15.0) -> list[CameraInfo]:
    """List the cameras the system can see (system_profiler); returns an empty list on failure or on non-macOS.

    Note: in a command-line program without an Info.plist, AVFoundation may not see Continuity Camera (iPhone);
    the "OpenCV index" from `swift tools/camera_caps.swift` is authoritative.
    """
    if sys.platform != "darwin":
        return []
    try:
        out = subprocess.run(
            ["system_profiler", "SPCameraDataType", "-json"],
            capture_output=True, text=True, timeout=timeout_s, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if out.returncode != 0 or not out.stdout.strip():
        return []
    try:
        return parse_system_profiler(out.stdout)
    except (ValueError, TypeError):
        return []


def _format_cameras(cams: list[CameraInfo]) -> str:
    if not cams:
        return "(system_profiler lists no cameras)"
    return "\n".join(f"  [{c.index}] {c.name}  uniqueID={c.unique_id or '?'}" for c in cams)


def resolve_camera(
    device: int | str, cameras: list[CameraInfo] | None = None
) -> tuple[int, CameraInfo | None]:
    """Resolve an index or name to an OpenCV index.

    - Integer or numeric string: used directly as the index.
    - Other strings: first match the full name or uniqueID (case-insensitive), then substrings of the name;
      raises CameraError (listing all cameras) when nothing or more than one matches.
    """
    if isinstance(device, (int, np.integer)) or (isinstance(device, str) and device.strip().isdigit()):
        idx = int(device)
        if idx < 0:
            raise CameraError(f"Camera index cannot be negative: {idx}")
        info = None
        if cameras is not None:
            info = next((c for c in cameras if c.index == idx), None)
        return idx, info
    name = str(device).strip()
    if not name:
        raise CameraError("Camera name is an empty string")
    cams = list_cameras() if cameras is None else cameras
    low = name.casefold()
    exact = [c for c in cams if c.name.casefold() == low or (c.unique_id and c.unique_id.casefold() == low)]
    if len(exact) == 1:
        return exact[0].index, exact[0]
    partial = [c for c in cams if low in c.name.casefold()]
    if len(exact) > 1 or len(partial) > 1:
        many = exact if len(exact) > 1 else partial
        raise CameraError(
            f"Name \"{name}\" matches multiple cameras; use the index or uniqueID instead:\n{_format_cameras(many)}"
        )
    if len(partial) == 1:
        return partial[0].index, partial[0]
    raise CameraError(f"No camera named \"{name}\" was found. Cameras on this system:\n{_format_cameras(cams)}")


# ---------------------------------------------------------------------------
# CameraSource
# ---------------------------------------------------------------------------


def _default_capture_factory(index: int) -> Any:
    return cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)


class CameraSource:
    """AVFoundation camera video source (implements `FrameSource`).

    Usage:
        cam = CameraSource("FaceTime")     # or CameraSource(0)
        cam.start()
        frame = cam.read(timeout_s=0.1)   # newest frame newer than the last one; None on timeout
        cam.stop()

    `capture_factory(index)` can be replaced with a fake VideoCapture (for tests); when replaced, TCC permission is not checked.
    """

    def __init__(
        self,
        device: int | str = 0,
        width: int = 1280,
        height: int = 720,
        fps: float = 30.0,
        *,
        request_permission: bool = True,
        permission_timeout_s: float = 60.0,
        first_frame_timeout_s: float = 5.0,
        max_grab_failures: int = 5,
        capture_factory: Callable[[int], Any] | None = None,
        name: str = "camera",
    ) -> None:
        self.device = device
        self.req_width = int(width)
        self.req_height = int(height)
        self.req_fps = float(fps) if fps else 0.0
        self.request_permission = request_permission
        self.permission_timeout_s = float(permission_timeout_s)
        self.first_frame_timeout_s = float(first_frame_timeout_s)
        self.max_grab_failures = max(1, int(max_grab_failures))
        self._factory = capture_factory
        self.name = name
        self.index: int | None = None
        self.info: CameraInfo | None = None
        self.width = 0  # actual image size (set by the first frame)
        self.height = 0
        self.reported_fps = 0.0  # the setting reported by OpenCV
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._slot = LatestFrameSlot()
        self._stats_lock = threading.Lock()
        self._seq = 0
        self._last_seq = 0
        self._returned = 0
        self._dropped = 0
        self._fps_ema = 0.0
        self._last_grab_ns = 0

    # ---- FrameSource ----

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop = threading.Event()
        self._slot = LatestFrameSlot()
        self._seq = self._last_seq = self._returned = self._dropped = 0
        self._fps_ema = 0.0
        self._last_grab_ns = 0

        if isinstance(self.device, str) and not self.device.strip().isdigit():
            self.index, self.info = resolve_camera(self.device)
        else:
            self.index, self.info = resolve_camera(self.device, cameras=[])

        cap = self._open(self.index)
        try:
            self._configure(cap)
            self._grab_first(cap)
        except BaseException:
            cap.release()
            raise
        self._thread = threading.Thread(
            target=self._run, args=(cap,), name=f"opgta6-camera-{self.index}", daemon=True
        )
        self._thread.start()

    def read(self, timeout_s: float = 0.1) -> Frame | None:
        """Return the newest frame newer than the last one; None on timeout or after stop(). Raises CameraError if the capture thread failed."""
        if self._stop.is_set():
            return None
        if self._thread is None and self._slot.latest is None:
            raise CameraError("CameraSource has not been start()ed")
        frame = self._slot.wait_newer(self._last_seq, timeout_s)
        if frame is not None:
            with self._stats_lock:
                if self._last_seq and frame.seq > self._last_seq + 1:
                    self._dropped += frame.seq - self._last_seq - 1
                self._returned += 1
            self._last_seq = frame.seq
        return frame

    def stop(self) -> None:
        self._stop.set()
        t = self._thread
        if t is not None:
            t.join(timeout=3.0)  # grab() blocks for at most 1 second
            if t.is_alive():
                log.warning("Camera capture thread did not exit within 3 seconds")
        self._thread = None
        self._slot.close()

    def __enter__(self) -> CameraSource:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    # ---- state ----

    @property
    def fps(self) -> float:
        """Measured capture frame rate (exponential moving average)."""
        return self._fps_ema

    def stats(self) -> dict[str, Any]:
        latest = self._slot.latest
        age_ms = (time.monotonic_ns() - latest.t_capture_ns) / 1e6 if latest is not None else None
        with self._stats_lock:
            return {
                "index": self.index,
                "name": self.info.name if self.info else None,
                "width": self.width,
                "height": self.height,
                "fps": round(self._fps_ema, 2),
                "reported_fps": self.reported_fps,
                "grabbed": self._seq,
                "returned": self._returned,
                "dropped": self._dropped,
                "latest_age_ms": age_ms,
            }

    # ---- internals ----

    def _open(self, index: int) -> Any:
        if self._factory is not None:
            cap = self._factory(index)
            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                raise CameraError(f"Cannot open camera index {index}")
            return cap

        status = camera_authorization_status()
        if status in ("denied", "restricted"):
            raise CameraPermissionError(_permission_message(status))
        if status == "not_determined":
            if not self.request_permission:
                raise CameraPermissionError(_permission_message(status))
            if sys.platform == "darwin" and not list_cameras():
                # with no camera, don't let OpenCV show a pointless authorization dialog
                raise CameraError("The system detected no cameras (system_profiler SPCameraDataType is empty)")

        cap = _default_capture_factory(index)
        if cap.isOpened():
            return cap
        cap.release()

        status = camera_authorization_status()
        if status == "not_determined" and self.request_permission:
            # OpenCV has called requestAccessForMediaType; wait for the user to click "Allow" in the system dialog
            print("Waiting for camera authorization: click \"Allow\" in the system dialog…", file=sys.stderr, flush=True)
            deadline = time.monotonic() + self.permission_timeout_s
            while time.monotonic() < deadline and status == "not_determined":
                time.sleep(0.25)
                status = camera_authorization_status()
            if status == "authorized":
                cap = _default_capture_factory(index)
                if cap.isOpened():
                    return cap
                cap.release()
        if status in ("denied", "restricted", "not_determined"):
            raise CameraPermissionError(_permission_message(status))
        raise CameraError(
            f"Cannot open camera index {index} (AVFoundation). It may also be in use by another app (FaceTime, Zoom, Photo Booth).\n"
            f"Cameras on this system:\n{_format_cameras(list_cameras())}"
        )

    def _configure(self, cap: Any) -> None:
        # order matters: width/height first (may switch activeFormat), then FPS (locks min/max frame duration)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.req_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.req_height)
        if self.req_fps > 0 and not cap.set(cv2.CAP_PROP_FPS, self.req_fps):
            log.warning("Camera rejected the FPS=%.1f setting", self.req_fps)
        try:
            self.reported_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        except Exception:  # noqa: BLE001
            self.reported_fps = 0.0

    def _grab_first(self, cap: Any) -> None:
        deadline = time.monotonic() + self.first_frame_timeout_s
        while time.monotonic() < deadline:
            if cap.grab():
                t = time.monotonic_ns()
                ok, img = cap.retrieve()
                if ok and img is not None and img.size:
                    self._publish(img, t)
                    if (self.width, self.height) != (self.req_width, self.req_height):
                        log.warning(
                            "Requested %dx%d, got %dx%d", self.req_width, self.req_height, self.width, self.height
                        )
                    return
            time.sleep(0.01)  # AVFoundation's grab waits 1 second before failing; a fake capture may fail immediately
        raise CameraError(
            f"Camera opened, but no frames were received within {self.first_frame_timeout_s:.0f} seconds"
            " (in use by another app? camera covered?)"
        )

    def _publish(self, img: np.ndarray, t_ns: int) -> None:
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        img = np.ascontiguousarray(img)
        h, w = img.shape[:2]
        with self._stats_lock:
            self._seq += 1
            seq = self._seq
            if self._last_grab_ns:
                dt = t_ns - self._last_grab_ns
                if dt > 0:
                    inst = 1e9 / dt
                    self._fps_ema = inst if self._fps_ema == 0 else 0.9 * self._fps_ema + 0.1 * inst
            self._last_grab_ns = t_ns
        self.width, self.height = w, h
        self._slot.publish(
            Frame(seq=seq, t_capture_ns=t_ns, width=w, height=h, fmt=FMT_BGR24, data=img,
                  source="camera", frame_index=seq)
        )

    def _run(self, cap: Any) -> None:
        failures = 0
        error: BaseException | None = None
        try:
            while not self._stop.is_set():
                ok = cap.grab()
                t = time.monotonic_ns()  # the moment grab returns is the time "this frame was obtained"
                if ok:
                    ok, img = cap.retrieve()
                    ok = bool(ok) and img is not None and img.size > 0
                if not ok:
                    if self._stop.is_set():
                        break
                    failures += 1
                    if failures >= self.max_grab_failures:
                        raise CameraError(
                            f"Camera failed to grab a frame {failures} times in a row (unplugged? in use by another app?)"
                        )
                    self._stop.wait(0.01)
                    continue
                failures = 0
                self._publish(img, t)
        except BaseException as e:  # noqa: BLE001 — raised from read()
            error = e if isinstance(e, CameraError) else CameraError(f"Camera capture thread error: {e!r}")
        finally:
            try:
                cap.release()
            finally:
                self._slot.close(error)
