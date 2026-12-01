"""Test helpers: cross-process mutex.

When several people run the full test suite on this machine at once, tests that use the same shared memory name and UDP ports
(opgta6_sim_test, 47201-47203) interfere with each other; flock makes them queue instead of failing randomly.
"""

from __future__ import annotations

import contextlib
import fcntl
import os
import tempfile
import time


@contextlib.contextmanager
def exclusive_resource(name: str = "opgta6_sim_test", timeout_s: float = 600.0):
    """Acquire an exclusive lock named name (file in the system temp directory); TimeoutError if it can't be obtained."""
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
                    raise TimeoutError(f"timed out waiting for {path}") from None
                time.sleep(0.2)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)
