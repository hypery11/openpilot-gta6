"""Single controller: only one program may control the console through a command/telemetry port pair at a time.

A controller calls claim_controller(port, name) when it starts:
  1. Take the file lock for this port (<tmp>/rpbridge-<uid>/controller_<port>.lock, fcntl.flock; the OS releases it
     when the program exits or crashes).
  2. If the lock is held, the program recorded in the lock file is still running: ask it to exit
     (SIGINT -> SIGTERM -> SIGKILL), then take over.
  3. Before binding, check the UDP port once more: if an older controller that does not use the lock holds it,
     ask that one to exit too.
Two controllers sending commands at once would fight each other, so "the new one takes over, the old one leaves"
is the only sensible behavior. Read-only tools (watch.py, viewers that only read shared memory) must not call this
and must not bind the telemetry port.
"""

from __future__ import annotations

import errno
import fcntl
import os
import signal
import socket
import stat
import subprocess
import tempfile
import time
from pathlib import Path

_held: dict[int, int] = {}  # port -> lock file fd (held for the whole life of the program)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _cmdline(pid: int) -> str:
    try:
        return subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True,
                              timeout=2).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def stop_pid(pid: int, label: str = "", int_s: float = 6.0, term_s: float = 3.0) -> bool:
    """Ask a program to exit: SIGINT (so it can send a release command and save recordings) -> SIGTERM -> SIGKILL.
    Returns True once it has exited."""
    if pid == os.getpid() or not _alive(pid):
        return True
    print(f"[instance] stopping previous controller pid {pid} {label}".rstrip(), flush=True)
    for sig, wait in ((signal.SIGINT, int_s), (signal.SIGTERM, term_s), (signal.SIGKILL, 2.0)):
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            return True
        t_end = time.monotonic() + wait
        while time.monotonic() < t_end:
            if not _alive(pid):
                return True
            time.sleep(0.1)
    return not _alive(pid)


def _udp_port_free(port: int, host: str) -> bool:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.bind((host, port))
        return True
    except OSError as e:
        if e.errno == errno.EADDRINUSE:
            return False
        raise
    finally:
        s.close()


# Command-line patterns (regular expressions, matched on the lowercased command line):
#   _CONTROLLERS: Python programs that may be stopped when a new controller takes over a port it holds without the lock;
#   _NEVER: programs that are never stopped (the bridge binary, simulators, test runners): they own the command port
#           that controllers send to.
# Applications built on rpbridge add their own with add_controller_patterns().
_CONTROLLERS: list[str] = [r"(^|[\s/])(tools|examples)/\w+\.py"]
_NEVER: list[str] = [r"(^|/)rpbridge(\s|$)", r"\bpytest\b"]


def add_controller_patterns(controllers: tuple[str, ...] = (), never: tuple[str, ...] = ()) -> None:
    """Register command-line patterns of your own controller programs (and of programs that must never be stopped)."""
    for pat, dst in [(p, _CONTROLLERS) for p in controllers] + [(p, _NEVER) for p in never]:
        if pat not in dst:
            dst.append(pat)


def is_controller_cmdline(cmd: str) -> bool:
    """True only for Python controller programs that may be stopped on takeover (see _CONTROLLERS / _NEVER)."""
    import re

    c = cmd.lower()
    if "python" not in c or any(re.search(p, c) for p in _NEVER):
        return False
    return any(re.search(p, c) for p in _CONTROLLERS)


def free_udp_port(port: int, host: str = "127.0.0.1") -> None:
    """If another controller program (for example an older one that does not use the lock) holds the UDP port,
    ask it to exit. Any other program is left alone, and the caller's bind() reports the error."""
    if _udp_port_free(port, host):
        return
    try:
        out = subprocess.run(["lsof", "-nP", "-t", f"-iUDP:{port}"], capture_output=True, text=True, timeout=3).stdout
    except (OSError, subprocess.SubprocessError):
        return
    for tok in out.split():
        if not tok.isdigit():
            continue
        pid = int(tok)
        cmd = _cmdline(pid)
        if pid != os.getpid() and is_controller_cmdline(cmd):
            stop_pid(pid, f"({cmd[:80]})")
    t_end = time.monotonic() + 3.0
    while time.monotonic() < t_end and not _udp_port_free(port, host):
        time.sleep(0.1)


def _lock_dir() -> Path:
    """Per-user lock directory (0700): not the shared /tmp itself, so other users cannot plant symlinks or edit it."""
    d = Path(tempfile.gettempdir()) / f"rpbridge-{os.getuid()}"
    d.mkdir(mode=0o700, exist_ok=True)
    st = os.lstat(d)
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
        raise RuntimeError(f"{d} must be a private directory owned by you (mode 0700)")
    return d


def _open_lock(port: int) -> int:
    path = _lock_dir() / f"controller_{port}.lock"
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid():
        os.close(fd)
        raise RuntimeError(f"{path} is not a regular file owned by you")
    return fd


def claim_controller(port: int, name: str, host: str = "127.0.0.1", takeover: bool = True) -> None:
    """Become the only controller for this command port. The previous controller is asked to exit;
    with takeover=False an error is raised instead."""
    if port in _held:
        return
    fd = _open_lock(port)
    t_end = time.monotonic() + 15.0
    asked = False
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            info = os.pread(fd, 200, 0).decode(errors="ignore").split()
            pid = int(info[0]) if info and info[0].isdigit() else None
            if not takeover:
                os.close(fd)
                raise RuntimeError(f"another controller is running on port {port}: {' '.join(info)}")
            if pid and not asked:
                asked = True
                # The lock file is in a private directory and only controllers write it, so a held lock means the
                # writer is alive. Still check that it is a Python process before stopping it, so a stale PID that
                # another program reused is never killed.
                cmd = _cmdline(pid)
                if is_controller_cmdline(cmd) or "python" in cmd.lower():
                    stop_pid(pid, " ".join(info[1:]))
            if time.monotonic() > t_end:
                os.close(fd)
                raise RuntimeError(f"could not take over controller lock for port {port} (holder: {' '.join(info)})")
            time.sleep(0.1)
    os.ftruncate(fd, 0)
    os.pwrite(fd, f"{os.getpid()} {name}\n".encode(), 0)
    _held[port] = fd
    # Note: port is the command port (the one the bridge listens on), so it must never be "freed" here.
    # A busy telemetry port is handled by TelemetryReceiver(takeover=True).
