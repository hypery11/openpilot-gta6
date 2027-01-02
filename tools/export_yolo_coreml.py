"""Export Ultralytics YOLO to Core ML (FP16 ML Program): without options the two the bridge uses, yolo26m at 544x960 (everything on
the road) and yolo26n at 384x640 (enlarged pieces around red lamps).

Usage (ultralytics/torch are needed only for the export; at runtime only coremltools is used):

    uv run python tools/export_yolo_coreml.py
    uv run python tools/export_yolo_coreml.py --model yolo26s --imgsz 384 640 --max-det 100
    uv run python tools/export_yolo_coreml.py --model yolo11n --raw

Design notes:
- The input is a float16 tensor (1, 3, H, W), BGR, 0..255 (not a Core ML ImageType), so the runtime needs no Pillow
  and feeds numpy arrays straight to coremltools; BGR→RGB and /255 happen inside the model.
- YOLO26's one-to-one (end-to-end) head needs no NMS by design: top-k runs inside the model, output (1, max_det, 6)
  = [x1, y1, x2, y2, conf, cls] (input image pixel coordinates). That is "NMS inside the model".
- YOLO11 or --raw: outputs raw predictions (1, 4+nc, N) [cx, cy, w, h, class scores…]; the runtime does NMS with cv2.
- Fixed versions (PINS), fetched by re-running this script through `uv run --with …` (pyproject/uv.lock untouched): the ones
  the detector of all our recorded drives was made with. torch 2.16 has no torch.jit.trace any more, and coremltools 9.0's
  torch frontend does not work with numpy ≥ 2.4 (apple/coremltools#2633).
- Output: models/yolo/<name>_<H>x<W>.mlpackage plus a .json with the same name (classes, input format, output format).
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
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "yolo"
DEFAULT = (("yolo26m", (544, 960)), ("auto", (384, 640)))  # opgta6/vision/detector.py: LARGE, SMALL
REEXEC_ENV = "OPGTA6_EXPORT_REEXEC"
PINS = {"torch": "2.15.0", "ultralytics": "8.4.215", "numpy": "2.3.5"}


def _pinned() -> bool:
    """Are the pinned versions the ones running? (torch adds a build tag on some systems: 2.15.0+cpu)"""
    try:
        return all(metadata.version(p).split("+")[0] == v for p, v in PINS.items())
    except metadata.PackageNotFoundError:
        return False


def _reexec_pinned() -> None:
    uv, pins = shutil.which("uv"), [f"{p}=={v}" for p, v in PINS.items()]
    if uv is None:
        sys.exit(f"uv not found (brew install uv). Without it, install {' '.join(pins)} and run this again")
    cmd = [uv, "run", *(x for p in pins for x in ("--with", p)), "python", str(Path(__file__).resolve()), *sys.argv[1:]]
    print(f"[export] running with {', '.join(pins)}", flush=True)
    env = dict(os.environ, **{REEXEC_ENV: "1"})
    env.pop("VIRTUAL_ENV", None)  # the outer uv's temporary environment; keeping it only makes the inner uv print warnings
    sys.exit(subprocess.call(cmd, cwd=str(ROOT), env=env))


def _load_ultralytics(model_name: str):
    """Return (YOLO object, name of the model actually used). Weights are downloaded to models/yolo/."""
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")  # do not let ultralytics pip install things on its own
    os.environ.setdefault("YOLO_OFFLINE", "false")
    from ultralytics import YOLO

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    candidates = [model_name] if model_name != "auto" else ["yolo26n", "yolo11n"]
    last_err: Exception | None = None
    for name in candidates:
        w = MODEL_DIR / f"{name}.pt"
        try:
            if not w.exists():
                # ultralytics downloads from the official assets by file name; download inside models/yolo
                cwd = os.getcwd()
                os.chdir(MODEL_DIR)
                try:
                    y = YOLO(f"{name}.pt")
                finally:
                    os.chdir(cwd)
            else:
                y = YOLO(str(w))
            return y, name
        except Exception as e:  # noqa: BLE001 - this ultralytics version may not know yolo26
            print(f"[export] cannot load {name}: {e}", flush=True)
            last_err = e
    raise SystemExit(f"no usable YOLO weights: {last_err}")


def _prepare(model, imgsz: tuple[int, int], max_det: int, end2end: bool):
    """Mirror the ultralytics Exporter preparation: fuse, export flags, int32 gather."""
    import torch
    from ultralytics.nn.modules import C2f, SPPF
    from ultralytics.nn.modules.head import Detect

    try:
        from ultralytics.utils.export.coreml import _coreml_gather
    except ImportError:  # older ultralytics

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
    ap.add_argument("--model", default="auto", help="one model, e.g. yolo26n; auto (default) = the two the bridge uses")
    ap.add_argument("--imgsz", type=int, nargs=2, default=None, metavar=("H", "W"), help="input height width (multiples of 32); default 384 640")
    ap.add_argument("--max-det", type=int, default=100, help="top-k count of the end-to-end head")
    ap.add_argument("--raw", action="store_true", help="output raw predictions (NMS at runtime) even if the model has an end-to-end head")
    ap.add_argument("--fp32-input", action="store_true", help="float32 input (default float16)")
    ap.add_argument("--out", default=str(MODEL_DIR), help="output folder")
    ap.add_argument("--name", default="", help="output file name (no extension); default <model>_<H>x<W>[_raw]")
    ap.add_argument("--no-verify", action="store_true", help="skip the comparison with the PyTorch output")
    args = ap.parse_args()

    if not _pinned() and not os.environ.get(REEXEC_ENV):
        _reexec_pinned()
    if args.model == "auto" and not (args.imgsz or args.name or args.raw):
        for model, size in DEFAULT:
            _export(args, model, *size)
    else:
        _export(args, args.model, *(args.imgsz or (384, 640)))
    return 0


def _export(args, model_name: str, H: int, W: int) -> None:
    import numpy as np
    import torch

    import coremltools as ct

    if H % 32 or W % 32:
        sys.exit("imgsz must be multiples of 32")
    y, name = _load_ultralytics(model_name)
    import ultralytics

    names = {int(k): v for k, v in y.model.names.items()}
    model, e2e = _prepare(y.model, (H, W), args.max_det, end2end=not args.raw)
    print(f"[export] {name}  end2end={e2e}  imgsz={H}x{W}  ultralytics={ultralytics.__version__} torch={torch.__version__} coremltools={ct.__version__}")

    class Wrap(torch.nn.Module):
        """Input BGR 0..255 → the RGB 0..1 the model expects."""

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
    print(f"[export] converted in {time.time() - t0:.1f} s → {pkg}  output shape {ref_shape}")

    if not args.no_verify:
        _verify(w, pkg, H, W, e2e, in_dtype)


def _verify(w, pkg: Path, H: int, W: int, e2e: bool, in_dtype) -> None:
    """Compare PyTorch and Core ML outputs on the bus.jpg bundled with ultralytics."""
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
        print("[verify] bus.jpg not found, skipping")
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
        print(f"[verify] PyTorch {len(ka)}, Core ML {len(kb)} detections (conf>0.3)")
        for row in kb:
            d = np.abs(ka[:, :4] - row[:4]).max(axis=1) if len(ka) else np.array([np.inf])
            j = int(np.argmin(d))
            print(f"  cls={int(row[5]):2d} conf={row[4]:.2f}  max box difference from PyTorch {d[j]:.1f} px")
    else:
        diff = np.abs(ref - got)
        print(f"[verify] raw output max difference {diff.max():.3f}, mean difference {diff.mean():.4f}")


if __name__ == "__main__":
    raise SystemExit(main())
