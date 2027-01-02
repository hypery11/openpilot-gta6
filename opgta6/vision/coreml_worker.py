"""A Core ML model in a process of its own: pictures in, the output array back, both through pipes.

coremltools' predict() keeps Python's global lock until the result is there. In the bridge that stops the control loop, the pictures and
the pedals for as long (21 ms with the large detector, see tests/test_coreml_worker.py). Writing to and reading from a pipe does not.

The process ends when its input is closed: with close(), when the object is forgotten, and when the bridge dies in whatever way."""
from __future__ import annotations

import json
import os
import select
import signal
import subprocess
import sys
import time
import weakref

import numpy as np

LOAD_S = 180.0  # the Neural Engine compiles a model it has not seen yet
ANSWER_S = 3.0  # normally 3-30 ms


class CoreMLWorker:
    """predict(x) for x = uint8 picture (H, W, 3); the model gets it as a (1, 3, H, W) tensor of its own type."""

    def __init__(self, path: str, units: str) -> None:
        self.proc = subprocess.Popen([sys.executable, "-P", __file__, path, units], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        self._end = weakref.finalize(self, _stop, self.proc)
        try:
            head = b""
            while not head.endswith(b"\n"):
                head += self._read(1, LOAD_S)
        except RuntimeError:
            self.close()
            raise
        self.shape = tuple(json.loads(head)["shape"])

    def _read(self, n: int, timeout_s: float) -> bytes:
        buf, fd, end = bytearray(), self.proc.stdout.fileno(), time.monotonic() + timeout_s
        while len(buf) < n:
            if not select.select([fd], [], [], max(0.0, end - time.monotonic()))[0]:
                raise RuntimeError(f"the detector process did not answer within {timeout_s:g} s")
            part = os.read(fd, n - len(buf))
            if not part:
                raise RuntimeError(f"the detector process has ended (exit code {self.proc.poll()})")
            buf += part
        return bytes(buf)

    def predict(self, x: np.ndarray) -> np.ndarray:
        try:
            view = memoryview(np.ascontiguousarray(x)).cast("B")
            while view:
                view = view[os.write(self.proc.stdin.fileno(), view):]
        except (BrokenPipeError, ValueError) as e:
            raise RuntimeError(f"the detector process has ended (exit code {self.proc.poll()})") from e
        return np.frombuffer(self._read(4 * int(np.prod(self.shape)), ANSWER_S), np.float32).reshape(self.shape)

    def close(self) -> None:
        self._end()


def _stop(proc: subprocess.Popen) -> None:
    for f in (proc.stdin, proc.stdout):
        try:
            f.close()
        except OSError:
            pass
    try:
        proc.wait(2.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def main(path: str, units: str) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl-C reaches the whole group; the bridge decides when we end
    out = os.dup(1)
    os.dup2(2, 1)  # whatever a library prints must not end up between the results
    import coremltools as ct

    model = ct.models.MLModel(path, compute_units=getattr(ct.ComputeUnit, units))
    spec = model.get_spec().description
    inp, name = spec.input[0], spec.output[0].name
    _, _, h, w = inp.type.multiArrayType.shape
    x = np.zeros((1, 3, h, w), np.float16 if inp.type.multiArrayType.dataType == inp.type.multiArrayType.FLOAT16 else np.float32)
    y = np.asarray(model.predict({inp.name: x})[name])
    os.write(out, json.dumps({"shape": y.shape}).encode() + b"\n")
    buf = bytearray(h * w * 3)
    img = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    while True:
        view = memoryview(buf)
        while view:
            n = os.readv(0, [view])
            if not n:
                return
            view = view[n:]
        np.copyto(x[0], img.transpose(2, 0, 1), casting="unsafe")
        y = np.asarray(model.predict({inp.name: x})[name], np.float32)
        view = memoryview(y.tobytes())
        try:
            while view:
                view = view[os.write(out, view):]
        except BrokenPipeError:
            return


if __name__ == "__main__":
    main(*sys.argv[1:3])
