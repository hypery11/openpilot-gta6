"""A stop request that a signal handler may set."""


class StopFlag:
    """Like threading.Event, but without its lock.

    `uv run` passes signals on, so a program often gets the same one twice within a millisecond. The second handler then runs in
    the middle of the first one's Event.set(), waits for the lock the first one holds, and the program hangs for good (2026-12-28,
    the simulator after a test; the driving program ended the same way)."""

    def __init__(self) -> None:
        self._on = False

    def set(self) -> None:
        self._on = True

    def is_set(self) -> bool:
        return self._on
