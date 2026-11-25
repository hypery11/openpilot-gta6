"""把 Ultralytics YOLO（優先 YOLO26n，否則 YOLO11n）匯出成 Core ML（FP16 ML Program）。

用法（只有匯出時需要 ultralytics/torch；執行期只用 coremltools）：

    uv run --with ultralytics python tools/export_yolo_coreml.py
    uv run --with ultralytics python tools/export_yolo_coreml.py --imgsz 384 640 --max-det 100
    uv run --with ultralytics python tools/export_yolo_coreml.py --model yolo11n --raw

設計重點：
- 輸入是 float16 張量 (1, 3, H, W)、BGR、0..255（不是 Core ML ImageType），所以執行期不需要 Pillow，
  直接把 numpy 陣列餵給 coremltools；BGR→RGB 與 /255 在模型內完成。
- YOLO26 的 one-to-one（end-to-end）頭本身就不需要 NMS：模型內做 top-k，輸出 (1, max_det, 6)
  = [x1, y1, x2, y2, conf, cls]（輸入影像像素座標）。這就是「NMS 在模型內」。
- YOLO11 或 --raw：輸出 (1, 4+nc, N) 的原始預測 [cx, cy, w, h, 類別分數…]，執行期用 cv2 做 NMS。
- coremltools 9.0 的 torch 前端與 numpy ≥ 2.4 不相容（apple/coremltools#2633），
  偵測到時會自動以 `uv run --with ultralytics --with "numpy<=2.3.5"` 重新執行本腳本（不改 pyproject/uv.lock）。
- 輸出：models/yolo/<名稱>_<H>x<W>.mlpackage 與同名 .json（類別、輸入格式、輸出格式）。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "yolo"
REEXEC_ENV = "OPGTA6_EXPORT_REEXEC"


def _numpy_too_new() -> bool:
    import numpy as np

    major, minor = (int(x) for x in np.__version__.split(".")[:2])
    return (major, minor) >= (2, 4)


def _reexec_with_old_numpy() -> None:
    uv = shutil.which("uv")
    if uv is None:
        sys.exit('numpy 太新（coremltools#2633）。請改用：uv run --with ultralytics --with "numpy<=2.3.5" python tools/export_yolo_coreml.py')
    cmd = [uv, "run", "--with", "ultralytics", "--with", "numpy<=2.3.5", "python", str(Path(__file__).resolve()), *sys.argv[1:]]
    print("[export] numpy ≥ 2.4 會讓 coremltools 的 torch 轉換失敗，改用 numpy<=2.3.5 重新執行…", flush=True)
    env = dict(os.environ, **{REEXEC_ENV: "1"})
    env.pop("VIRTUAL_ENV", None)  # 外層 uv 的暫時環境，留著只會讓內層 uv 印警告
    sys.exit(subprocess.call(cmd, cwd=str(ROOT), env=env))


def _load_ultralytics(model_name: str):
    """回傳 (YOLO 物件, 實際使用的模型名稱)。權重下載到 models/yolo/。"""
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")  # 不讓 ultralytics 自己 pip install 東西
    os.environ.setdefault("YOLO_OFFLINE", "false")
    from ultralytics import YOLO

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    candidates = [model_name] if model_name != "auto" else ["yolo26n", "yolo11n"]
    last_err: Exception | None = None
    for name in candidates:
        w = MODEL_DIR / f"{name}.pt"
        try:
            if not w.exists():
                # ultralytics 會依檔名從官方 assets 下載；先在 models/yolo 內下載
                cwd = os.getcwd()
                os.chdir(MODEL_DIR)
                try:
                    y = YOLO(f"{name}.pt")
                finally:
                    os.chdir(cwd)
            else:
                y = YOLO(str(w))
            return y, name
        except Exception as e:  # noqa: BLE001 - 這個 ultralytics 版本可能不認得 yolo26
            print(f"[export] 無法載入 {name}：{e}", flush=True)
            last_err = e
    raise SystemExit(f"沒有可用的 YOLO 權重：{last_err}")


def _prepare(model, imgsz: tuple[int, int], max_det: int, end2end: bool):
    """仿照 ultralytics Exporter 的前處理：fuse、匯出旗標、int32 gather。"""
    import torch
    from ultralytics.nn.modules import C2f, SPPF
    from ultralytics.nn.modules.head import Detect

    try:
        from ultralytics.utils.export.coreml import _coreml_gather
    except ImportError:  # 舊版 ultralytics

        def _coreml_gather(self, x, index):
            return x[torch.arange(x.shape[0])[..., None], index]

    for p in model.parameters():
        p.requires_grad = False
    model.eval().float()
    has_o2o = getattr(model.model[-1], "one2one_cv2", None) is not None
    use_e2e = bool(end2end and has_o2o)
    if hasattr(model, "end2end"):
        model.end2end = use_e2e
    try:
        model = model.fuse(imgsz=imgsz)
    except TypeError:
        model = model.fuse()
    for m in model.modules():
        if isinstance(m, SPPF):
            m.export = True
        if isinstance(m, Detect):
            m.dynamic = False
            m.export = True
            m.format = "coreml"
            n_anchor = sum(int(imgsz[0] / s) * int(imgsz[1] / s) for s in model.stride.tolist())
            m.max_det = min(max_det, n_anchor)
            m.agnostic_nms = False
            m.xyxy = False
            m.shape = None
            m._gather = types.MethodType(_coreml_gather, m)
        elif isinstance(m, C2f):
            m.forward = m.forward_split
    return model, bool(getattr(model, "end2end", False))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="auto", help="yolo26n / yolo11n / auto（預設：先試 yolo26n）")
    ap.add_argument("--imgsz", type=int, nargs=2, default=[384, 640], metavar=("H", "W"), help="輸入高 寬（32 的倍數）")
    ap.add_argument("--max-det", type=int, default=100, help="end-to-end 頭的 top-k 數量")
    ap.add_argument("--raw", action="store_true", help="輸出原始預測（執行期做 NMS），即使模型有 end-to-end 頭")
    ap.add_argument("--fp32-input", action="store_true", help="輸入用 float32（預設 float16）")
    ap.add_argument("--out", default=str(MODEL_DIR), help="輸出資料夾")
    ap.add_argument("--name", default="", help="輸出檔名（不含副檔名）；預設 <model>_<H>x<W>[_raw]")
    ap.add_argument("--no-verify", action="store_true", help="略過與 PyTorch 輸出的比對")
    args = ap.parse_args()

    if _numpy_too_new() and not os.environ.get(REEXEC_ENV):
        _reexec_with_old_numpy()

    import numpy as np
    import torch

    import coremltools as ct

    H, W = args.imgsz
    if H % 32 or W % 32:
        sys.exit("imgsz 必須是 32 的倍數")
    y, name = _load_ultralytics(args.model)
    import ultralytics

    names = {int(k): v for k, v in y.model.names.items()}
    model, e2e = _prepare(y.model, (H, W), args.max_det, end2end=not args.raw)
    print(f"[export] {name}  end2end={e2e}  imgsz={H}x{W}  ultralytics={ultralytics.__version__} torch={torch.__version__} coremltools={ct.__version__}")

    class Wrap(torch.nn.Module):
        """輸入 BGR 0..255 → 模型要的 RGB 0..1。"""

        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, x):
            return self.net(torch.flip(x, dims=[1]) * (1.0 / 255.0))

    w = Wrap(model).eval()
    im = torch.zeros(1, 3, H, W)
    with torch.no_grad():
        ref_shape = tuple(w(im).shape)
    ts = torch.jit.trace(w, im, strict=False, check_trace=False)
    in_dtype = np.float32 if args.fp32_input else np.float16
    out_name = "detections" if e2e else "raw"
    t0 = time.time()
    mlm = ct.convert(
        ts,
        inputs=[ct.TensorType(name="image", shape=(1, 3, H, W), dtype=in_dtype)],
        outputs=[ct.TensorType(name=out_name)],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS13,
        skip_model_load=True,
    )
    meta = {
        "model": name,
        "imgsz": [H, W],
        "input": "image",
        "input_layout": "NCHW_BGR_0_255",
        "input_dtype": "float32" if args.fp32_input else "float16",
        "output": out_name,
        "output_format": "end2end_xyxy_conf_cls" if e2e else "raw_cxcywh_scores",
        "max_det": int(args.max_det),
        "names": names,
        "ultralytics": ultralytics.__version__,
        "torch": torch.__version__,
        "coremltools": ct.__version__,
        "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    mlm.short_description = f"{name} {H}x{W} COCO detector (openpilot-gta6)"
    mlm.user_defined_metadata.update({k: json.dumps(v) if not isinstance(v, str) else v for k, v in meta.items()})
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.name or f"{name}_{H}x{W}" + ("" if e2e else "_raw")
    pkg = out_dir / f"{stem}.mlpackage"
    if pkg.exists():
        shutil.rmtree(pkg)
    mlm.save(str(pkg))
    (out_dir / f"{stem}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"[export] 轉換 {time.time() - t0:.1f} s → {pkg}  輸出形狀 {ref_shape}")

    if not args.no_verify:
        _verify(w, pkg, H, W, e2e, in_dtype)
    return 0


def _verify(w, pkg: Path, H: int, W: int, e2e: bool, in_dtype) -> None:
    """用 ultralytics 內附的 bus.jpg 比對 PyTorch 與 Core ML 的輸出。"""
    import numpy as np
    import torch

    import coremltools as ct

    try:
        import cv2
        import ultralytics

        img = cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg"))
    except Exception:  # noqa: BLE001
        img = None
    if img is None:
        print("[verify] 找不到 bus.jpg，略過")
        return
    h0, w0 = img.shape[:2]
    r = min(W / w0, H / h0)
    nw, nh = int(round(w0 * r)), int(round(h0 * r))
    canvas = np.full((H, W, 3), 114, np.uint8)
    px, py = (W - nw) // 2, (H - nh) // 2
    canvas[py : py + nh, px : px + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    x = canvas.transpose(2, 0, 1)[None]
    with torch.no_grad():
        ref = w(torch.from_numpy(x.astype(np.float32))).numpy()
    m = ct.models.MLModel(str(pkg), compute_units=ct.ComputeUnit.CPU_AND_NE)
    out = m.predict({"image": x.astype(in_dtype)})
    got = next(iter(out.values()))
    if e2e:
        a, b = ref[0], got[0]
        ka, kb = a[a[:, 4] > 0.3], b[b[:, 4] > 0.3]
        print(f"[verify] PyTorch {len(ka)} 個、Core ML {len(kb)} 個（conf>0.3）")
        for row in kb:
            d = np.abs(ka[:, :4] - row[:4]).max(axis=1) if len(ka) else np.array([np.inf])
            j = int(np.argmin(d))
            print(f"  cls={int(row[5]):2d} conf={row[4]:.2f}  與 PyTorch 最大框差 {d[j]:.1f} px")
    else:
        diff = np.abs(ref - got)
        print(f"[verify] 原始輸出最大差 {diff.max():.3f}、平均差 {diff.mean():.4f}")


if __name__ == "__main__":
    raise SystemExit(main())
