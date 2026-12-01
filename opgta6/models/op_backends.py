"""Inference backends for the openpilot driving model (driving_supercombo.onnx).

- "ort-cpu"    : onnxruntime CPUExecutionProvider (always works).
- "ort-coreml" : onnxruntime CoreMLExecutionProvider (MLProgram); measured on ORT 1.32, only the 11 nodes of
                 the uint8 image queue (Slice/Gather/Concat/Reshape/Unsqueeze/Cast) stay on CPU;
                 the other 447 (including Where, Expand, GatherND) all go to CoreML.
                 Default MLComputeUnits=CPUAndGPU: numerically matches ort-cpu on real footage (curvature correlation 1.0000).
                 ALL drifts on long-horizon paths (p99 difference 11 m at 10 s); CPUAndNeuralEngine / CPUOnly accumulate
                 in fp16 and are clearly wrong (acceleration correlation only 0.12); don't use them. The NeuralNetwork
                 format doesn't support fp16 tensors, so nearly everything falls back to CPU.
- "tinygrad"   : tinygrad (default DEV=METAL), which is how openpilot runs on macOS;
                 not a project dependency; add it temporarily with `uv run --with "tinygrad @ git+...@<commit>"` (see README_TINYGRAD).

Every backend provides:
    input_specs: dict[name, (shape, np.dtype)]
    output_names: tuple[str, ...]
    metadata: dict[str, str] (ONNX metadata_props: output_slices, model_checkpoint)
    run(feeds: dict[name, ndarray]) -> dict[name, ndarray]
"""

from __future__ import annotations

import base64
import io
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Protocol

import numpy as np

BACKENDS = ("ort-cpu", "ort-coreml", "tinygrad")

# tinygrad matching openpilot's pinned version (openpilot/tinygrad_repo submodule)
TINYGRAD_PIN = "ec91b74b5b6b0fc924b72d3f27689679ca2438b9"
README_TINYGRAD = f"""\
tinygrad is not in the project's uv.lock. To run without touching the project venv (uv creates a temporary environment):

    uv run --with "tinygrad @ git+https://github.com/tinygrad/tinygrad.git@{TINYGRAD_PIN}" \\
        tools/bench_openpilot.py --backends tinygrad

Or the PyPI release: uv run --with tinygrad==0.14.0 ... (not guaranteed to behave the same as openpilot's pinned version).
Environment variables openpilot uses on macOS: DEV=METAL JIT=2 (JIT=2 disables graph batching, avoiding wrong outputs after buffer swaps).
"""


class ModelRunner(Protocol):
    name: str
    input_specs: dict[str, tuple[tuple[int, ...], np.dtype]]
    output_names: tuple[str, ...]
    metadata: dict[str, str]

    def run(self, feeds: dict[str, np.ndarray]) -> dict[str, np.ndarray]: ...


# ---------------------------------------------------------------------------
# ONNX metadata (no dependency on the onnx package: parses only the top-level metadata_props of ModelProto)
# ---------------------------------------------------------------------------
def _read_varint(buf: bytes | memoryview, pos: int) -> tuple[int, int]:
    result = shift = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, pos
        shift += 7


def read_onnx_metadata(path: str | Path) -> dict[str, str]:
    """ModelProto field 14 = metadata_props (StringStringEntryProto: key=1, value=2)."""
    with open(path, "rb") as f:
        data = memoryview(f.read())
    pos, n, out = 0, len(data), {}
    while pos < n:
        tag, pos = _read_varint(data, pos)
        field, wire = tag >> 3, tag & 7
        if wire == 0:
            _, pos = _read_varint(data, pos)
        elif wire == 1:
            pos += 8
        elif wire == 5:
            pos += 4
        elif wire == 2:
            length, pos = _read_varint(data, pos)
            if field == 14:
                entry, key, value, p = data[pos : pos + length], "", "", 0
                while p < length:
                    t, p = _read_varint(entry, p)
                    ln, p = _read_varint(entry, p)
                    s = bytes(entry[p : p + ln]).decode()
                    p += ln
                    if t >> 3 == 1:
                        key = s
                    elif t >> 3 == 2:
                        value = s
                out[key] = value
            pos += length
        else:
            raise ValueError(f"cannot parse protobuf wire type {wire}")
    return out


class _SliceOnlyUnpickler(pickle.Unpickler):
    """output_slices is a base64 pickle (dict[str, slice]); only builtins.slice is allowed, to prevent arbitrary code."""

    def find_class(self, module: str, name: str) -> Any:
        if module == "builtins" and name == "slice":
            return slice
        raise pickle.UnpicklingError(f"output_slices contains a disallowed type {module}.{name}")


def decode_output_slices(metadata: dict[str, str]) -> dict[str, slice]:
    raw = base64.b64decode(metadata["output_slices"])
    slices = _SliceOnlyUnpickler(io.BytesIO(raw)).load()
    if not isinstance(slices, dict) or not all(isinstance(v, slice) for v in slices.values()):
        raise ValueError("output_slices has the wrong format")
    return slices


# ---------------------------------------------------------------------------
# onnxruntime
# ---------------------------------------------------------------------------
_ORT_TYPES = {"tensor(uint8)": np.uint8, "tensor(float)": np.float32, "tensor(float16)": np.float16}


class OrtRunner:
    def __init__(
        self,
        model_path: str | Path,
        backend: str = "ort-cpu",
        *,
        coreml_format: str = "MLProgram",
        coreml_units: str = "CPUAndGPU",
        coreml_cache_dir: str | Path | None = None,
        intra_threads: int = 0,
        log_severity: int = 3,
    ) -> None:
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.log_severity_level = log_severity
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if intra_threads:
            so.intra_op_num_threads = intra_threads
        if backend == "ort-cpu":
            providers: list[Any] = ["CPUExecutionProvider"]
        elif backend == "ort-coreml":
            if "CoreMLExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("this onnxruntime has no CoreMLExecutionProvider")
            opts = {"ModelFormat": coreml_format, "MLComputeUnits": coreml_units, "RequireStaticInputShapes": "1"}
            if coreml_cache_dir:
                Path(coreml_cache_dir).mkdir(parents=True, exist_ok=True)
                opts["ModelCacheDirectory"] = str(coreml_cache_dir)
            providers = [("CoreMLExecutionProvider", opts), "CPUExecutionProvider"]
        else:
            raise ValueError(f"OrtRunner does not support {backend}")
        t0 = time.perf_counter()
        self.session = ort.InferenceSession(str(model_path), so, providers=providers)
        self.load_s = time.perf_counter() - t0
        self.name = backend if backend == "ort-cpu" else f"ort-coreml({coreml_format},{coreml_units})"
        self.providers = self.session.get_providers()
        self.input_specs = {
            i.name: (tuple(int(d) for d in i.shape), np.dtype(_ORT_TYPES[i.type])) for i in self.session.get_inputs()
        }
        self.output_names = tuple(o.name for o in self.session.get_outputs())
        self.metadata = dict(self.session.get_modelmeta().custom_metadata_map)

    def run(self, feeds: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        outs = self.session.run(list(self.output_names), feeds)
        return dict(zip(self.output_names, outs, strict=True))


# ---------------------------------------------------------------------------
# tinygrad
# ---------------------------------------------------------------------------
class TinygradRunner:
    """tinygrad OnnxRunner + TinyJit (wrapped the same way as tinygrad examples/openpilot/compile_onnx.py).

    The first two calls compile kernels and capture the JIT (tens of seconds); later calls replay it.
    """

    def __init__(self, model_path: str | Path, device: str | None = None) -> None:
        device = device or os.environ.get("DEV") or ("METAL" if sys.platform == "darwin" else "CPU")
        # Same as openpilot's SConscript (Darwin):
        #   JIT=2 disables graph batching (so results stay correct after buffer swaps)
        #   HCQ_RUNTIME_DEV=CPU:CLANG builds CPU helpers with Apple clang, no libLLVM needed
        # tinygrad reads environment variables at import time, so wrap every call in a Context instead, independent of import order.
        self._ctx: dict[str, Any] = {"DEV": device, "JIT": int(os.environ.get("JIT", "2"))}
        if sys.platform == "darwin" and "HCQ_RUNTIME_DEV" not in os.environ:
            self._ctx["HCQ_RUNTIME_DEV"] = "CPU:CLANG"
        try:
            from tinygrad import Context, Device, Tensor, TinyJit
            from tinygrad.dtype import _to_np_dtype
            from tinygrad.nn.onnx import OnnxRunner
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError("tinygrad not found.\n" + README_TINYGRAD) from e

        self._Tensor, self._Context = Tensor, Context
        t0 = time.perf_counter()
        with Context(**self._ctx):
            self._runner = OnnxRunner(Path(model_path))
            self.device = Device.DEFAULT
        self.metadata = read_onnx_metadata(model_path)
        self.input_specs = {
            k: (tuple(int(d) for d in v.shape), np.dtype(_to_np_dtype(v.dtype)))
            for k, v in self._runner.graph_inputs.items()
        }
        self.output_names = tuple(self._runner.graph_outputs)
        runner, names, dev = self._runner, self.output_names, self.device

        @TinyJit
        def _run(**inputs: Any) -> list[Any]:
            outs = runner({k: v.to(dev) for k, v in inputs.items()})
            return [outs[k].contiguous().realize() for k in names]

        self._jit = _run
        self.name = f"tinygrad({self.device})"
        self.load_s = time.perf_counter() - t0

    def run(self, feeds: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        Tensor = self._Tensor
        with self._Context(**self._ctx):
            inputs = {k: Tensor(np.ascontiguousarray(v), device=self.device).realize() for k, v in feeds.items()}
            outs = self._jit(**inputs)
            return {k: o.numpy() for k, o in zip(self.output_names, outs, strict=True)}


def make_runner(model_path: str | Path, backend: str = "ort-cpu", **kw: Any) -> ModelRunner:
    if backend in ("ort-cpu", "ort-coreml"):
        return OrtRunner(model_path, backend, **kw)
    if backend == "tinygrad":
        return TinygradRunner(model_path, **kw)
    raise ValueError(f"unknown backend {backend!r}; available: {', '.join(BACKENDS)}")
