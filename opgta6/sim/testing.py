"""測試輔助：跨行程的互斥鎖。

多人同時在這台機器上跑整套測試時，用到同一組共享記憶體名稱與 UDP 埠（opgta6_sim_test、47201–47203）
的測試會互相干擾；用 flock 讓它們排隊，而不是隨機失敗。
"""

from __future__ import annotations

import contextlib
import fcntl
import os
import tempfile
import time


@contextlib.contextmanager
def exclusive_resource(name: str = "opgta6_sim_test", timeout_s: float = 600.0):
    """取得名為 name 的獨佔鎖（檔案在系統暫存目錄），等不到就 TimeoutError。"""
    path = os.path.join(tempfile.gettempdir(), f"{name}.lock")
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o666)
    deadline = time.monotonic() + timeout_s
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() > deadline:
                    raise TimeoutError(f"等不到 {path}") from None
                time.sleep(0.2)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)
