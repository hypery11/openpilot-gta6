"""單一控制者：同一組指令／遙測埠同時只能有一個程式在控制 PS5（drive.py、tools/pad.py、sysid…）。

新程式啟動時呼叫 claim_controller(port, name)：
  1. 搶這個埠的檔案鎖（tmp/opgta6_controller_<port>.lock，fcntl.flock；程式結束或當掉時系統自動釋放）
  2. 搶不到 → 鎖檔裡記錄的舊程式還在 → 請它結束（SIGINT → SIGTERM → SIGKILL），再接手
  3. 綁定前再檢查一次 UDP 埠：被沒用鎖的舊版 opgta6 程式佔著 → 一樣請它結束
兩個控制程式同時送指令會互相打架，所以「新的接手、舊的退場」是唯一合理的行為。
監看類工具（watch.py、只讀共享記憶體的檢視器）不要呼叫這個，也不要綁遙測埠。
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

_held: dict[int, int] = {}  # port -> 鎖檔 fd（整個程式生命週期都持有）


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
    """請程式結束：SIGINT（讓它送放開指令、存好錄影）→ SIGTERM → SIGKILL。回傳是否已結束。"""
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


def is_controller_cmdline(cmd: str) -> bool:
    """只有 Python 的 opgta6 控制程式（drive、tools/*.py）可以被接手時關掉。
    rpbridge、模擬器（opgta6.sim）、測試等一律不碰：它們綁的是指令埠，是控制程式要送指令的對象。"""
    c = cmd.lower()
    if "rpbridge" in c or "opgta6.sim" in c or "pytest" in c:
        return False
    if "python" not in c:
        return False
    import re

    return ("opgta6.app" in c or "opgta6/app" in c or "opbridge/run.py" in c
            or re.search(r"(^|[\s/])tools/\w+\.py", c) is not None)


def free_udp_port(port: int, host: str = "127.0.0.1") -> None:
    """UDP 埠被別的 opgta6 程式佔著（例如沒用鎖的舊版）→ 請它結束。不是 opgta6 的程式就不動、交給 bind 報錯。"""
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
    """每個使用者自己的鎖檔資料夾（0700）：不放在共用的 /tmp，別的使用者沒辦法預先放符號連結或改內容。"""
    d = Path(tempfile.gettempdir()) / f"opgta6-{os.getuid()}"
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
    """成為 port（遙測埠）的唯一控制者。舊的控制程式會被請結束；takeover=False 時改成報錯。"""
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
                # 鎖檔在私人資料夾裡、只有我們的程式會寫；拿不到鎖 = 寫入者還活著。仍確認它是 Python 行程再請它結束，
                # 萬一內容過時（PID 被別的程式重用）也不會誤殺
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
    # 注意：這裡的 port 是指令埠（bridge 在聽的埠），不能去「釋放」它；遙測埠的佔用由 TelemetryReceiver(takeover=True) 處理
