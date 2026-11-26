"""Local UDP: commands (Python -> bridge/simulator) and telemetry (bridge/simulator -> Python)."""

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
    """Sends controller commands to the bridge (or a simulator)."""

    def __init__(self, host: str = DEFAULT_HOST, port: int = CMD_PORT, claim: str | None = None) -> None:
        """claim: name of the controller program (drive, pad, ...). Makes this program the only controller of the
        command port; a previous controller is asked to exit first (see instance.py). Leave it unset in tests and
        simulator internals."""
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
    """Receives telemetry on a background thread and keeps only the latest packet."""

    def __init__(self, host: str = DEFAULT_HOST, port: int = TELEM_PORT, takeover: bool = False) -> None:
        """takeover: if another controller program (for example an older one without the lock) holds the port,
        ask it to exit, then bind. Controllers use True; read-only tools and tests use False (binding fails with an
        error instead of stopping anyone)."""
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
    """Bridge side (for simulators): receives commands; poll() returns the latest one."""

    def __init__(self, host: str = DEFAULT_HOST, port: int = CMD_PORT) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((host, port))
        self.sock.setblocking(False)

    def poll(self) -> tuple[Command | None, int]:
        """Drain the queue and return (latest command, receive time ns)."""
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
    """Bridge side (for simulators): sends telemetry."""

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
