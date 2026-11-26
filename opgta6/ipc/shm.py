"""Shared-memory frame ring (seqlock).

The C writer is rpbridge; the Python writer here is for simulators and tests.
Uses _posixshmem.shm_open + mmap directly instead of multiprocessing.SharedMemory, so that Python 3.12's
resource_tracker does not delete a segment someone else created when this process exits (cpython#82300).
"""

from __future__ import annotations

import mmap
import os
import struct
import time

import _posixshmem
import numpy as np

from ..protocol import (
    FMT_BGR24,
    FMT_NV12,
    PROTOCOL_VERSION,
    SHM_DEFAULT_MAX_H,
    SHM_DEFAULT_MAX_W,
    SHM_DEFAULT_NAME,
    SHM_DEFAULT_SLOTS,
    SHM_FLAG_WRITER_ALIVE,
    SHM_HEADER,
    SHM_HEADER_SIZE,
    SHM_MAGIC,
    SHM_OFF_FLAGS,
    SHM_OFF_HEARTBEAT,
    SHM_OFF_LATEST_SEQ,
    SHM_SLOT,
    SHM_SLOT_HEADER_SIZE,
    shm_slot_stride,
    shm_total_size,
)
from ..types import Frame

_U64 = struct.Struct("<Q")
_U32 = struct.Struct("<I")


def _path(name: str) -> str:
    return name if name.startswith("/") else "/" + name


def shm_unlink(name: str) -> None:
    try:
        _posixshmem.shm_unlink(_path(name))
    except FileNotFoundError:
        pass


def _open(name: str, create: bool, size: int = 0) -> mmap.mmap:
    flags = os.O_RDWR | (os.O_CREAT | os.O_EXCL if create else 0)
    fd = _posixshmem.shm_open(_path(name), flags, mode=0o600)
    try:
        if create:
            os.ftruncate(fd, size)
        st = os.fstat(fd)
        # POSIX shared-memory names are global to the machine: another user could create a segment with the same name
        # and feed fake frames. Only accept a segment that this user created with mode 0600.
        if st.st_uid != os.getuid() or st.st_mode & 0o077:
            raise PermissionError(f"shared memory {_path(name)} is not private to this user "
                                  f"(owner uid {st.st_uid}, mode {oct(st.st_mode & 0o777)})")
        if st.st_size < SHM_HEADER_SIZE:
            raise ValueError(f"shared memory {_path(name)} is smaller than its header ({st.st_size} bytes)")
        return mmap.mmap(fd, st.st_size)
    finally:
        os.close(fd)


class FrameRingWriter:
    """Python writer (for simulators, tests and video playback)."""

    def __init__(
        self,
        name: str = SHM_DEFAULT_NAME,
        max_w: int = SHM_DEFAULT_MAX_W,
        max_h: int = SHM_DEFAULT_MAX_H,
        slots: int = SHM_DEFAULT_SLOTS,
        source: str = "sim",
    ) -> None:
        self.name = name
        self.max_w, self.max_h, self.slots = max_w, max_h, slots
        self.slot_stride = shm_slot_stride(max_w, max_h)
        shm_unlink(name)  # macOS cannot resize shm after creation, so remove any leftover first
        self.mm = _open(name, create=True, size=shm_total_size(max_w, max_h, slots))
        SHM_HEADER.pack_into(
            self.mm, 0, SHM_MAGIC, PROTOCOL_VERSION, SHM_HEADER_SIZE, slots, self.slot_stride,
            max_w, max_h, os.getpid(), SHM_FLAG_WRITER_ALIVE, 0, time.monotonic_ns(),
            source.encode()[:15],
        )
        self.seq = 0

    def write(
        self,
        data: np.ndarray,
        width: int,
        height: int,
        fmt: int,
        t_capture_ns: int | None = None,
        frame_index: int | None = None,
        t_source_ns: int = 0,
    ) -> int:
        data = np.ascontiguousarray(data)
        size = data.nbytes
        if size > self.slot_stride - SHM_SLOT_HEADER_SIZE:
            raise ValueError(f"frame too large: {size} bytes > slot capacity")
        n = self.seq + 1
        off = SHM_HEADER_SIZE + (n % self.slots) * self.slot_stride
        _U64.pack_into(self.mm, off, 0)  # mark as being written
        dst = np.frombuffer(self.mm, dtype=np.uint8, count=size, offset=off + SHM_SLOT_HEADER_SIZE)
        dst[:] = data.reshape(-1)
        del dst
        stride_y = width * (3 if fmt == FMT_BGR24 else 1)
        stride_uv = width if fmt == FMT_NV12 else 0
        t_cap = time.monotonic_ns() if t_capture_ns is None else t_capture_ns
        SHM_SLOT.pack_into(
            self.mm, off, 0, t_cap, t_source_ns, width, height, fmt, stride_y, stride_uv, size,
            (n if frame_index is None else frame_index) & 0xFFFFFFFF, 0,
        )
        _U64.pack_into(self.mm, off, n)
        _U64.pack_into(self.mm, SHM_OFF_LATEST_SEQ, n)
        _U64.pack_into(self.mm, SHM_OFF_HEARTBEAT, time.monotonic_ns())
        self.seq = n
        return n

    def write_nv12(self, nv12: np.ndarray, **kw) -> int:
        h = nv12.shape[0] * 2 // 3
        return self.write(nv12, nv12.shape[1], h, FMT_NV12, **kw)

    def write_bgr(self, bgr: np.ndarray, **kw) -> int:
        return self.write(bgr, bgr.shape[1], bgr.shape[0], FMT_BGR24, **kw)

    def heartbeat(self) -> None:
        _U64.pack_into(self.mm, SHM_OFF_HEARTBEAT, time.monotonic_ns())

    def close(self, unlink: bool = True) -> None:
        if self.mm is None:
            return
        try:
            _U32.pack_into(self.mm, SHM_OFF_FLAGS, 0)
            self.mm.close()
        finally:
            self.mm = None
            if unlink:
                shm_unlink(self.name)

    def __enter__(self) -> "FrameRingWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class FrameRingReader:
    """Reads the latest frame (copied out; holds no view into shared memory)."""

    def __init__(self, name: str = SHM_DEFAULT_NAME) -> None:
        self.name = name
        self.mm: mmap.mmap | None = None
        self.last_seq = 0
        self.source = ""
        self.retries = 0

    def open(self, wait_s: float = 0.0) -> bool:
        """Attach to shared memory. While the writer is still initializing (size 0, magic not written yet),
        treat it as not ready and retry."""
        deadline = time.monotonic() + wait_s
        while True:
            hdr = None
            try:
                self.mm = _open(self.name, create=False)
                if len(self.mm) >= SHM_HEADER_SIZE:
                    hdr = SHM_HEADER.unpack_from(self.mm, 0)
            except (FileNotFoundError, ValueError, OSError):
                self.mm = None
            if hdr is not None and hdr[0] == SHM_MAGIC and hdr[1] == PROTOCOL_VERSION and hdr[3] > 0:
                break
            if self.mm is not None and hdr is not None and hdr[0] == SHM_MAGIC and hdr[1] != PROTOCOL_VERSION:
                self.mm.close()
                self.mm = None
                raise RuntimeError(f"shared-memory protocol version mismatch: {hdr[1]} (this program: {PROTOCOL_VERSION})")
            if self.mm is not None:
                self.mm.close()
                self.mm = None
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)
        self.slot_count, self.slot_stride = hdr[3], hdr[4]
        self.max_w, self.max_h, self.writer_pid = hdr[5], hdr[6], hdr[7]
        self.source = hdr[11].split(b"\0", 1)[0].decode(errors="replace")
        return True

    @property
    def is_open(self) -> bool:
        return self.mm is not None

    def latest_seq(self) -> int:
        return _U64.unpack_from(self.mm, SHM_OFF_LATEST_SEQ)[0]

    def heartbeat_age_s(self) -> float:
        hb = _U64.unpack_from(self.mm, SHM_OFF_HEARTBEAT)[0]
        return (time.monotonic_ns() - hb) / 1e9

    def writer_alive(self, max_age_s: float = 1.0) -> bool:
        flags = _U32.unpack_from(self.mm, SHM_OFF_FLAGS)[0]
        return bool(flags & SHM_FLAG_WRITER_ALIVE) and self.heartbeat_age_s() < max_age_s

    def read_latest(self) -> Frame | None:
        """Return the latest frame if it is newer than the last one returned, else None."""
        mm = self.mm
        if mm is None:
            return None
        for _ in range(8):
            latest = self.latest_seq()
            if latest == 0 or latest == self.last_seq:
                return None
            off = SHM_HEADER_SIZE + (latest % self.slot_count) * self.slot_stride
            s1, t_cap, t_src, w, h, fmt, sy, suv, size, fidx, _flags = SHM_SLOT.unpack_from(mm, off)
            if s1 != latest:
                self.retries += 1
                continue
            buf = np.frombuffer(mm, dtype=np.uint8, count=size, offset=off + SHM_SLOT_HEADER_SIZE).copy()
            if _U64.unpack_from(mm, off)[0] != latest:
                self.retries += 1
                continue
            data = _shape(buf, w, h, fmt, sy, suv)
            self.last_seq = latest
            return Frame(latest, t_cap, w, h, fmt, data, self.source, fidx, t_source_ns=t_src)
        return None

    def wait(self, timeout_s: float = 0.1, poll_s: float = 0.001) -> Frame | None:
        deadline = time.monotonic() + timeout_s
        while True:
            f = self.read_latest()
            if f is not None or time.monotonic() >= deadline:
                return f
            time.sleep(poll_s)

    def close(self) -> None:
        if self.mm is not None:
            self.mm.close()
            self.mm = None


def _shape(buf: np.ndarray, w: int, h: int, fmt: int, sy: int, suv: int) -> np.ndarray:
    if fmt == FMT_NV12:
        if sy == w and suv == w:
            return buf[: w * h * 3 // 2].reshape(h * 3 // 2, w)
        y = buf[: sy * h].reshape(h, sy)[:, :w]
        uv = buf[sy * h : sy * h + suv * (h // 2)].reshape(h // 2, suv)[:, :w]
        return np.vstack([y, uv])
    if fmt == FMT_BGR24:
        return buf[: sy * h].reshape(h, sy)[:, : w * 3].reshape(h, w, 3)
    raise ValueError(f"unknown frame format {fmt}")


def _probe(name: str) -> None:
    """Command line: python -m opgta6.ipc.shm [name] - print the ring state and frame rate."""
    r = FrameRingReader(name)
    if not r.open(wait_s=5.0):
        print(f"shared memory /{name} not found")
        return
    print(f"source={r.source} slots={r.slot_count} max={r.max_w}x{r.max_h} writer_pid={r.writer_pid}")
    n, t0, lat = 0, time.monotonic(), []
    while time.monotonic() - t0 < 3.0:
        f = r.wait(0.5)
        if f is None:
            continue
        n += 1
        lat.append((time.monotonic_ns() - f.t_capture_ns) / 1e6)
        if n == 1:
            print(f"first frame: {f.width}x{f.height} fmt={f.fmt} seq={f.seq}")
    dt = time.monotonic() - t0
    if lat:
        lat.sort()
        print(f"{n / dt:.1f} fps, reader latency median {lat[len(lat) // 2]:.2f} ms, retries={r.retries}")
    else:
        print("no new frame within 3 s")
    r.close()


if __name__ == "__main__":
    import sys

    _probe(sys.argv[1] if len(sys.argv) > 1 else SHM_DEFAULT_NAME)
