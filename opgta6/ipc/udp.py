"""本機 UDP：指令（Python → bridge/sim）與遙測（bridge/sim → Python）。"""

from __future__ import annotations

import socket
import threading
import time

from ..protocol import (
    CMD_PORT,
    DEFAULT_HOST,
    TELEM_PORT,
    Command,
    Pad,
    Telemetry,
    pack_command,
    pack_telemetry,
    unpack_command,
    unpack_telemetry,
)


class CommandSender:
    """送出手把指令給 bridge（或模擬器）。"""

    def __init__(self, host: str = DEFAULT_HOST, port: int = CMD_PORT, claim: str | None = None) -> None:
        """claim：控制程式的名字（drive、pad、sysid…）→ 成為這個指令埠的唯一控制者，
        舊的控制程式會先被請結束（opgta6/ipc/instance.py）。測試、模擬器內部用途不要給。"""
        if claim:
            from .instance import claim_controller

            claim_controller(port, claim, host)
        self.addr = (host, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.seq = 0

    def send(self, pad: Pad, flags: int) -> int:
        self.seq += 1
        self.sock.sendto(pack_command(self.seq, time.monotonic_ns(), flags, pad), self.addr)
        return self.seq

    def close(self) -> None:
        self.sock.close()


class TelemetryReceiver:
    """背景執行緒接收遙測，只保留最新一筆。"""

    def __init__(self, host: str = DEFAULT_HOST, port: int = TELEM_PORT, takeover: bool = False) -> None:
        """takeover：埠被別的 opgta6 程式（例如沒用鎖的舊版控制程式）佔著時，請它結束再綁定。
        控制程式（drive、pad…）用 True；監看工具、測試用 False（綁不到就報錯，不會去關別人）。"""
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.sock.bind((host, port))
        except OSError as e:
            import errno

            if not (takeover and e.errno == errno.EADDRINUSE):
                raise
            from .instance import free_udp_port

            free_udp_port(port, host)
            self.sock.bind((host, port))
        self.sock.settimeout(0.2)
        self._lock = threading.Lock()
        self._latest: Telemetry | None = None
        self._t_recv_ns = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="telemetry-rx", daemon=True)
        self.count = 0

    def start(self) -> "TelemetryReceiver":
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                data, _ = self.sock.recvfrom(256)
            except (socket.timeout, OSError):
                continue
            t = unpack_telemetry(data)
            if t is None:
                continue
            with self._lock:
                self._latest = t
                self._t_recv_ns = time.monotonic_ns()
                self.count += 1

    def latest(self) -> tuple[Telemetry | None, int]:
        with self._lock:
            return self._latest, self._t_recv_ns

    def age_s(self) -> float:
        with self._lock:
            if self._latest is None:
                return float("inf")
            return (time.monotonic_ns() - self._t_recv_ns) / 1e9

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        self.sock.close()


class CommandReceiver:
    """bridge 端（模擬器用）：收指令，poll() 回傳最新一筆。"""

    def __init__(self, host: str = DEFAULT_HOST, port: int = CMD_PORT) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((host, port))
        self.sock.setblocking(False)

    def poll(self) -> tuple[Command | None, int]:
        """清空佇列，回傳（最新指令, 收到時間 ns）。"""
        latest, t_recv = None, 0
        while True:
            try:
                data, _ = self.sock.recvfrom(256)
            except (BlockingIOError, OSError):
                break
            c = unpack_command(data)
            if c is not None:
                latest, t_recv = c, time.monotonic_ns()
        return latest, t_recv

    def close(self) -> None:
        self.sock.close()


class TelemetrySender:
    """bridge 端（模擬器用）：送遙測。"""

    def __init__(self, host: str = DEFAULT_HOST, port: int = TELEM_PORT) -> None:
        self.addr = (host, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(self, t: Telemetry) -> None:
        try:
            self.sock.sendto(pack_telemetry(t), self.addr)
        except OSError:
            pass

    def close(self) -> None:
        self.sock.close()
