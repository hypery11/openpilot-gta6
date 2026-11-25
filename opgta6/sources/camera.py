"""MacBook 內建鏡頭（AVFoundation）影像來源：`CameraSource`。

鏡頭版的「擋風玻璃上的 comma」：MacBook 的 720p FaceTime HD 鏡頭拍電視。

- OpenCV 的 AVFoundation 後端：`cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)`，要求 1280×720@30。
- 背景執行緒不停 grab，只保留最新一張；時間戳記在 `grab()` 回傳的當下取 `time.monotonic_ns()`。
- 輸出 BGR24 的 `Frame`（source = "camera"）。
- 可用索引或名稱選鏡頭；名稱透過 `system_profiler SPCameraDataType -json` 解析。
- 相機權限被拒時丟出 `CameraPermissionError`，訊息附修正步驟。

本模組依賴 OpenCV（5.x，modules/videoio/src/cap_avfoundation_mac.mm）的下列行為：

- 裝置清單 = devicesWithMediaType(video) + devicesWithMediaType(muxed)，再依 uniqueID 排序，
  索引就是排序後的位置。所以名稱 → 索引時，我們也把 system_profiler 列出的鏡頭依 uniqueID 排序。
  `swift tools/camera_caps.swift` 會用同樣規則印出每台裝置的 OpenCV 索引，可以交叉確認。
- 預設 sessionPreset 是 Medium，一定要明確設定寬高；FPS 要在寬高之後設定
  （它會把 activeVideoMin/MaxFrameDuration 鎖成同一個值，暗場時鏡頭就不會自動降幀）。
- `grab()` 最多等 1 秒；輸出固定是 BGRA → BGR 的 3 通道影像。
- 權限尚未決定時，OpenCV 會呼叫 requestAccessForMediaType 跳出系統授權視窗，但這一次開啟會失敗；
  我們輪詢授權狀態，使用者按下「允許」後再開一次。

macOS 沒有公開的手動曝光 API，內建鏡頭的曝光／白平衡永遠是自動的；亮度漂移在
`opgta6/vision/rectify.py`（亮度正規化）處理。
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
    """相機無法開啟或擷取中斷。"""


class CameraPermissionError(CameraError):
    """macOS 相機權限（TCC）被拒、受限制或尚未授權。"""


# ---------------------------------------------------------------------------
# 只保留最新一張的單槽緩衝（鏡頭與影片即時回放共用）
# ---------------------------------------------------------------------------


class LatestFrameSlot:
    """生產者執行緒 → 消費者的單槽緩衝：新影格直接覆蓋舊的（較舊的就丟掉）。"""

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
        """生產者結束；帶 error 時，之後的 wait_newer 會丟出它。"""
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
        """等一張 seq > last_seq 的影格；逾時或生產者已結束回傳 None。"""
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
# 相機權限（TCC）
# ---------------------------------------------------------------------------

_AUTH_NAMES = {0: "not_determined", 1: "restricted", 2: "denied", 3: "authorized"}


def camera_authorization_status() -> str:
    """查詢目前行程的相機權限，不會跳出授權視窗。

    回傳 "authorized"、"denied"、"restricted"、"not_determined"，非 macOS 或查詢失敗為 "unknown"。
    權限屬於「負責的 App」：從終端機執行時就是該終端機（Terminal、iTerm、VS Code…）。
    只用標準函式庫 ctypes 呼叫 [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeVideo]。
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
        # arm64 上 objc_msgSend 必須用被呼叫方法的確切原型呼叫（不是 variadic）
        proto = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
        send = proto(("objc_msgSend", objc))
        return _AUTH_NAMES.get(int(send(cls, sel, media)), "unknown")
    except Exception:  # noqa: BLE001 — 查不到就當未知，不影響開相機
        return "unknown"


def _permission_message(status: str) -> str:
    head = {
        "denied": "相機權限被拒絕。",
        "restricted": "相機權限受限制（可能是螢幕使用時間或 MDM 描述檔）。",
        "not_determined": "尚未取得相機權限。",
    }.get(status, "無法取得相機權限。")
    return (
        f"{head}\n"
        "修正方式：\n"
        "  1. 打開「系統設定 → 隱私權與安全性 → 相機」，允許你用來執行本程式的 App"
        "（Terminal、iTerm、VS Code…），然後完全結束並重新開啟該 App。\n"
        "  2. 或執行 `tccutil reset Camera` 重設，再執行一次，系統會重新詢問。\n"
        "  3. 透過 SSH 執行時無法跳出授權視窗：先在 MacBook 本機的終端機裡開 tmux，"
        "從 SSH 用 `tmux attach` 接進去執行。"
    )


# ---------------------------------------------------------------------------
# 鏡頭清單與名稱解析
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CameraInfo:
    """一台鏡頭。index 是 OpenCV AVFoundation 索引（依 uniqueID 排序後的位置）。"""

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
    """解析 `system_profiler SPCameraDataType -json` 的輸出。

    依 uniqueID 排序（OpenCV 用 NSString compare:；ID 都是 ASCII，等同 Python 字串比較）。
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
    """列出系統看得到的鏡頭（system_profiler）；失敗或非 macOS 回傳空清單。

    注意：在沒有 Info.plist 的命令列程式裡，AVFoundation 可能看不到接續互通相機（iPhone）；
    以 `swift tools/camera_caps.swift` 的「OpenCV 索引」為準。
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
        return "（system_profiler 沒有列出任何鏡頭）"
    return "\n".join(f"  [{c.index}] {c.name}  uniqueID={c.unique_id or '?'}" for c in cams)


def resolve_camera(
    device: int | str, cameras: list[CameraInfo] | None = None
) -> tuple[int, CameraInfo | None]:
    """把索引或名稱轉成 OpenCV 索引。

    - 整數或數字字串：直接當索引。
    - 其他字串：先比對完整名稱或 uniqueID（不分大小寫），再比對名稱的子字串；
      找不到或有多個符合時丟出 CameraError（訊息列出所有鏡頭）。
    """
    if isinstance(device, (int, np.integer)) or (isinstance(device, str) and device.strip().isdigit()):
        idx = int(device)
        if idx < 0:
            raise CameraError(f"鏡頭索引不能是負數：{idx}")
        info = None
        if cameras is not None:
            info = next((c for c in cameras if c.index == idx), None)
        return idx, info
    name = str(device).strip()
    if not name:
        raise CameraError("鏡頭名稱是空字串")
    cams = list_cameras() if cameras is None else cameras
    low = name.casefold()
    exact = [c for c in cams if c.name.casefold() == low or (c.unique_id and c.unique_id.casefold() == low)]
    if len(exact) == 1:
        return exact[0].index, exact[0]
    partial = [c for c in cams if low in c.name.casefold()]
    if len(exact) > 1 or len(partial) > 1:
        many = exact if len(exact) > 1 else partial
        raise CameraError(
            f"名稱「{name}」符合多台鏡頭，請改用索引或 uniqueID：\n{_format_cameras(many)}"
        )
    if len(partial) == 1:
        return partial[0].index, partial[0]
    raise CameraError(f"找不到名稱為「{name}」的鏡頭。系統上的鏡頭：\n{_format_cameras(cams)}")


# ---------------------------------------------------------------------------
# CameraSource
# ---------------------------------------------------------------------------


def _default_capture_factory(index: int) -> Any:
    return cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)


class CameraSource:
    """AVFoundation 鏡頭影像來源（實作 `FrameSource`）。

    用法：
        cam = CameraSource("FaceTime")     # 或 CameraSource(0)
        cam.start()
        frame = cam.read(timeout_s=0.1)   # 比上次新的最新一張；逾時回傳 None
        cam.stop()

    `capture_factory(index)` 可替換成假的 VideoCapture（測試用）；替換後不檢查 TCC 權限。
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
        self.width = 0  # 實際影像大小（第一張影格決定）
        self.height = 0
        self.reported_fps = 0.0  # OpenCV 回報的設定值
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
        """回傳比上次更新的最新影格；逾時或已 stop() 回傳 None。擷取執行緒出錯時丟出 CameraError。"""
        if self._stop.is_set():
            return None
        if self._thread is None and self._slot.latest is None:
            raise CameraError("CameraSource 尚未 start()")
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
            t.join(timeout=3.0)  # grab() 最多卡 1 秒
            if t.is_alive():
                log.warning("相機擷取執行緒沒有在 3 秒內結束")
        self._thread = None
        self._slot.close()

    def __enter__(self) -> CameraSource:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    # ---- 狀態 ----

    @property
    def fps(self) -> float:
        """實測擷取幀率（指數移動平均）。"""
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

    # ---- 內部 ----

    def _open(self, index: int) -> Any:
        if self._factory is not None:
            cap = self._factory(index)
            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                raise CameraError(f"無法開啟鏡頭索引 {index}")
            return cap

        status = camera_authorization_status()
        if status in ("denied", "restricted"):
            raise CameraPermissionError(_permission_message(status))
        if status == "not_determined":
            if not self.request_permission:
                raise CameraPermissionError(_permission_message(status))
            if sys.platform == "darwin" and not list_cameras():
                # 沒有鏡頭就別讓 OpenCV 跳出沒意義的授權視窗
                raise CameraError("系統沒有偵測到任何鏡頭（system_profiler SPCameraDataType 是空的）")

        cap = _default_capture_factory(index)
        if cap.isOpened():
            return cap
        cap.release()

        status = camera_authorization_status()
        if status == "not_determined" and self.request_permission:
            # OpenCV 已呼叫 requestAccessForMediaType；等使用者在系統視窗按「允許」
            print("等待相機授權：請在系統對話框中按「允許」…", file=sys.stderr, flush=True)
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
            f"無法開啟鏡頭索引 {index}（AVFoundation）。也可能被其他 App（FaceTime、Zoom、Photo Booth）占用。\n"
            f"系統上的鏡頭：\n{_format_cameras(list_cameras())}"
        )

    def _configure(self, cap: Any) -> None:
        # 順序重要：先寬高（可能換 activeFormat），再 FPS（鎖定 min/max frame duration）
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.req_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.req_height)
        if self.req_fps > 0 and not cap.set(cv2.CAP_PROP_FPS, self.req_fps):
            log.warning("鏡頭不接受 FPS=%.1f 的設定", self.req_fps)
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
                            "要求 %dx%d，實際拿到 %dx%d", self.req_width, self.req_height, self.width, self.height
                        )
                    return
            time.sleep(0.01)  # AVFoundation 的 grab 失敗前會等 1 秒；假 capture 可能立刻失敗
        raise CameraError(
            f"鏡頭已開啟，但 {self.first_frame_timeout_s:.0f} 秒內沒有收到任何影像"
            "（被其他 App 占用？鏡頭蓋住？）"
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
                t = time.monotonic_ns()  # grab 回傳的當下就是「拿到這張」的時間
                if ok:
                    ok, img = cap.retrieve()
                    ok = bool(ok) and img is not None and img.size > 0
                if not ok:
                    if self._stop.is_set():
                        break
                    failures += 1
                    if failures >= self.max_grab_failures:
                        raise CameraError(
                            f"鏡頭連續 {failures} 次抓不到影像（拔掉了？被其他 App 占用？）"
                        )
                    self._stop.wait(0.01)
                    continue
                failures = 0
                self._publish(img, t)
        except BaseException as e:  # noqa: BLE001 — 交給 read() 丟出
            error = e if isinstance(e, CameraError) else CameraError(f"鏡頭擷取執行緒錯誤：{e!r}")
        finally:
            try:
                cap.release()
            finally:
                self._slot.close(error)
