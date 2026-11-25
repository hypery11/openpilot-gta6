"""openpilot 駕駛模型（driving_supercombo.onnx）的推論後端。

- "ort-cpu"    ：onnxruntime CPUExecutionProvider（一定能跑）。
- "ort-coreml" ：onnxruntime CoreMLExecutionProvider（MLProgram）；ORT 1.32 實測整張圖只有
                 uint8 影像佇列那 11 個節點（Slice/Gather/Concat/Reshape/Unsqueeze/Cast）留在 CPU，
                 其餘 447 個（含 Where、Expand、GatherND）都進 CoreML。
                 預設 MLComputeUnits=CPUAndGPU：在真實畫面上與 ort-cpu 數值一致（曲率相關係數 1.0000）。
                 ALL 長時距路徑會漂（10 s 處 p99 差 11 m）；CPUAndNeuralEngine / CPUOnly 是 fp16
                 累加，結果明顯錯誤（加速度相關係數只剩 0.12），不要用。NeuralNetwork 格式不支援
                 fp16 張量，幾乎全部退回 CPU。
- "tinygrad"   ：tinygrad（預設 DEV=METAL），openpilot 在 macOS 上就是這樣跑；
                 不在專案依賴裡，用 `uv run --with "tinygrad @ git+...@<commit>"` 臨時加進來（見 README_TINYGRAD）。

每個後端都提供：
    input_specs: dict[name, (shape, np.dtype)]
    output_names: tuple[str, ...]
    metadata: dict[str, str]（ONNX metadata_props：output_slices、model_checkpoint）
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

# 與 openpilot 釘選版本一致的 tinygrad（openpilot/tinygrad_repo submodule）
TINYGRAD_PIN = "ec91b74b5b6b0fc924b72d3f27689679ca2438b9"
README_TINYGRAD = f"""\
tinygrad 不在專案的 uv.lock 裡。不動專案 venv 的跑法（uv 會建立臨時環境）：

    uv run --with "tinygrad @ git+https://github.com/tinygrad/tinygrad.git@{TINYGRAD_PIN}" \\
        tools/bench_openpilot.py --backends tinygrad

或 PyPI 版：uv run --with tinygrad==0.14.0 ...（不保證與 openpilot 釘選版本行為相同）。
macOS 上 openpilot 用的環境變數：DEV=METAL JIT=2（JIT=2 關掉 graph batching，避免換 buffer 後輸出錯誤）。
"""


class ModelRunner(Protocol):
    name: str
    input_specs: dict[str, tuple[tuple[int, ...], np.dtype]]
    output_names: tuple[str, ...]
    metadata: dict[str, str]

    def run(self, feeds: dict[str, np.ndarray]) -> dict[str, np.ndarray]: ...


# ---------------------------------------------------------------------------
# ONNX metadata（不依賴 onnx 套件：只解析 ModelProto 最外層的 metadata_props）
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
    """ModelProto field 14 = metadata_props（StringStringEntryProto: key=1, value=2）。"""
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
            raise ValueError(f"無法解析的 protobuf wire type {wire}")
    return out


class _SliceOnlyUnpickler(pickle.Unpickler):
    """output_slices 是 base64 pickle（dict[str, slice]）；只允許 builtins.slice，避免任意程式碼。"""

    def find_class(self, module: str, name: str) -> Any:
        if module == "builtins" and name == "slice":
            return slice
        raise pickle.UnpicklingError(f"output_slices 含不允許的型別 {module}.{name}")


def decode_output_slices(metadata: dict[str, str]) -> dict[str, slice]:
    raw = base64.b64decode(metadata["output_slices"])
    slices = _SliceOnlyUnpickler(io.BytesIO(raw)).load()
    if not isinstance(slices, dict) or not all(isinstance(v, slice) for v in slices.values()):
        raise ValueError("output_slices 格式不符")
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
                raise RuntimeError("這個 onnxruntime 沒有 CoreMLExecutionProvider")
            opts = {"ModelFormat": coreml_format, "MLComputeUnits": coreml_units, "RequireStaticInputShapes": "1"}
            if coreml_cache_dir:
                Path(coreml_cache_dir).mkdir(parents=True, exist_ok=True)
                opts["ModelCacheDirectory"] = str(coreml_cache_dir)
            providers = [("CoreMLExecutionProvider", opts), "CPUExecutionProvider"]
        else:
            raise ValueError(f"OrtRunner 不支援 {backend}")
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
    """tinygrad OnnxRunner + TinyJit（與 tinygrad examples/openpilot/compile_onnx.py 相同的包法）。

    第一、二次呼叫會編譯 kernel 並擷取 JIT（數十秒），之後重播。
    """

    def __init__(self, model_path: str | Path, device: str | None = None) -> None:
        device = device or os.environ.get("DEV") or ("METAL" if sys.platform == "darwin" else "CPU")
        # 與 openpilot SConscript（Darwin）相同：
        #   JIT=2 關掉 graph batching（換 buffer 後才不會算錯）
        #   HCQ_RUNTIME_DEV=CPU:CLANG 用 Apple clang 編 CPU 輔助程式，不需要 libLLVM
        # tinygrad 在 import 時就讀環境變數，所以這裡改用 Context 包住每一次呼叫，與 import 順序無關。
        self._ctx: dict[str, Any] = {"DEV": device, "JIT": int(os.environ.get("JIT", "2"))}
        if sys.platform == "darwin" and "HCQ_RUNTIME_DEV" not in os.environ:
            self._ctx["HCQ_RUNTIME_DEV"] = "CPU:CLANG"
        try:
            from tinygrad import Context, Device, Tensor, TinyJit
            from tinygrad.dtype import _to_np_dtype
            from tinygrad.nn.onnx import OnnxRunner
        except ImportError as e:  # pragma: no cover - 依環境而定
            raise ImportError("找不到 tinygrad。\n" + README_TINYGRAD) from e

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
    raise ValueError(f"未知後端 {backend!r}；可用：{', '.join(BACKENDS)}")
