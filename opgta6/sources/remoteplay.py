"""Remote Play 影像來源：讀 rpbridge（或模擬器）寫入的共享記憶體影格環。"""

from __future__ import annotations

from ..ipc.shm import FrameRingReader
from ..protocol import SHM_DEFAULT_NAME
from ..types import Frame


class ShmSource:
    """FrameSource：/rpb_frames（NV12）。bridge 重啟時會自動重新附掛。"""

    def __init__(self, shm_name: str = SHM_DEFAULT_NAME, name: str = "remoteplay") -> None:
        self.shm_name = shm_name
        self.name = name
        self.reader = FrameRingReader(shm_name)
        self._writer_pid = None

    def start(self) -> None:
        self.reader.open(wait_s=0.0)

    def read(self, timeout_s: float = 0.1) -> Frame | None:
        if not self.reader.is_open:
            if not self.reader.open(wait_s=timeout_s):
                return None
            self._writer_pid = self.reader.writer_pid
        f = self.reader.wait(timeout_s)
        if f is None and not self.reader.writer_alive(max_age_s=1.0):
            # writer 可能重啟（新的共享記憶體區段）：關掉，下次重新附掛
            self.reader.close()
            self.reader = FrameRingReader(self.shm_name)
        return f

    def writer_alive(self) -> bool:
        return self.reader.is_open and self.reader.writer_alive()

    def stop(self) -> None:
        self.reader.close()
