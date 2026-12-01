#!/usr/bin/env python3
"""Per-step time (preprocess + inference) of each openpilot driving-model backend, plus an estimate for a 13" MacBook Pro M1.

    uv run tools/bench_openpilot.py                       # ort-cpu, ort-cpu with 4 threads, each CoreML variant
    uv run tools/bench_openpilot.py --rounds 7 --steps 300 --json logs/bench_openpilot.json
    uv run --with "tinygrad @ git+https://github.com/tinygrad/tinygrad.git@ec91b74b5b6b0fc924b72d3f27689679ca2438b9" \\
        tools/bench_openpilot.py --backends tinygrad      # tinygrad METAL (leaves the project venv alone)

Other builds run on this machine at the same time, so each setting runs several rounds and reports the "median of per-round medians", along with the load average.

M1 estimates (not measurements):
- CPU: measured with 4 threads (the M1 has only 4 performance cores) × 1.67 (M4 Pro / M1 single-core ratio, Geekbench 6 single-core about 3950 / 2370).
- GPU / ANE (CoreML, tinygrad METAL): × 2–3.5 (M1 8-core GPU 2.6 TFLOPS vs M4 Pro 20-core about 8 TFLOPS;
  ANE fp16 about 1.7–3.5x; small batch-1 models are mostly bound by fixed overhead, so the real ratio usually sits near the low end).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from opgta6.models.op_backends import README_TINYGRAD  # noqa: E402
from opgta6.models.openpilot import DEFAULT_MODEL_PATH, CameraModel, OpenpilotDriver  # noqa: E402
from opgta6.protocol import FMT_NV12  # noqa: E402
from opgta6.types import Frame, bgr_to_nv12  # noqa: E402

CPU_M1_FACTOR = 1.67
GPU_M1_FACTOR = (2.0, 3.5)
ONNX_DTYPES = {1: "float32", 2: "uint8", 10: "float16"}
COREML_VARIANTS = ("MLProgram:ALL", "MLProgram:CPUAndGPU", "MLProgram:CPUAndNeuralEngine", "MLProgram:CPUOnly")


def machine_info() -> dict:
    def sysctl(k: str) -> str:
        try:
            return subprocess.run(["sysctl", "-n", k], capture_output=True, text=True).stdout.strip()
        except OSError:
            return "?"

    gpu = "?"
    try:
        out = subprocess.run(["system_profiler", "SPDisplaysDataType"], capture_output=True, text=True, timeout=20).stdout
        m = re.search(r"Total Number of Cores:\s*(\d+)", out)
        gpu = m.group(1) if m else "?"
    except (OSError, subprocess.TimeoutExpired):
        pass
    return {"cpu": sysctl("machdep.cpu.brand_string"), "p_cores": sysctl("hw.perflevel0.physicalcpu"),
            "e_cores": sysctl("hw.perflevel1.physicalcpu"), "gpu_cores": gpu,
            "mem_gb": round(int(sysctl("hw.memsize") or 0) / 2**30)}


def coreml_partition_report(model: Path, fmt: str, units: str) -> dict:
    """Capture the CoreML EP partitioning from ORT's verbose log in a separate process (the C++ log goes straight to stderr; this is the only way to get it)."""
    code = (
        "import onnxruntime as ort, sys\n"
        "so = ort.SessionOptions(); so.log_severity_level = 0\n"
        f"ort.InferenceSession({str(model)!r}, so, providers=[('CoreMLExecutionProvider', "
        f"{{'ModelFormat': {fmt!r}, 'MLComputeUnits': {units!r}, 'RequireStaticInputShapes': '1'}}), "
        "'CPUExecutionProvider'])\n"
    )
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
    log = p.stdout + p.stderr
    caps = list(re.finditer(r"number of partitions supported by CoreML: (\d+) number of nodes in the graph: (\d+) "
                            r"number of nodes supported by CoreML: (\d+)", log))
    if not caps:
        return {"error": (log.strip().splitlines() or ["?"])[-1][:200]}
    last = caps[-1]
    # node decisions after the previous GetCapability and before the last one
    start = caps[-2].end() if len(caps) > 1 else 0
    seg = log[start:last.start()]
    unsupported = re.findall(r"Operator type: \[(\w+)\] index: \[\d+\] name: \[([^\]]*)\] supported: \[0\]", seg)
    reasons = sorted(set(re.findall(r"\[(\w+)\] Input type: \[(\d+)\] is not", seg)))
    return {"partitions": int(last.group(1)), "nodes": int(last.group(2)), "coreml_nodes": int(last.group(3)),
            "cpu_nodes": [f"{op}:{name}" for op, name in unsupported],
            "reasons": [f"{op} input type {ONNX_DTYPES.get(int(t), t)}" for op, t in reasons]}


def make_frames(args: argparse.Namespace, n: int) -> list:
    """Test frames: real footage with --video, otherwise random noise (inference time does not depend on content)."""
    if args.video:
        import cv2

        cap = cv2.VideoCapture(str(args.video))
        imgs = []
        while len(imgs) < n:
            ok, img = cap.read()
            if not ok:
                break
            imgs.append(cv2.resize(img, (args.width, args.height)))
        cap.release()
    else:
        rng = np.random.default_rng(0)
        imgs = [rng.integers(0, 256, (args.height, args.width, 3), dtype=np.uint8) for _ in range(min(n, 8))]
    if args.fmt == "nv12":
        return [Frame(i, 0, args.width, args.height, FMT_NV12, bgr_to_nv12(im)) for i, im in enumerate(imgs)]
    return imgs


def run_config(label: str, backend: str, opts: dict, args: argparse.Namespace, frames: list) -> dict:
    cam = CameraModel.from_hfov(args.width, args.height, 70.0)
    t0 = time.perf_counter()
    drv = OpenpilotDriver(args.model, cam, backend, backend_options=opts)
    load_s = time.perf_counter() - t0
    t_ns = 0

    def step(i: int):
        nonlocal t_ns
        t_ns += 50_000_000
        return drv.step(frames[i % len(frames)], t_ns=t_ns)

    t1 = time.perf_counter()
    first = step(0)
    first_ms = (time.perf_counter() - t1) * 1e3
    for i in range(1, args.warmup):
        step(i)
    rounds, pre_all, inf_all, tot_all = [], [], [], []
    for _ in range(args.rounds):
        pre, inf, tot = [], [], []
        for i in range(args.steps):
            res = step(i)
            pre.append(res.preprocess_ms)
            inf.append(res.inference_ms)
            tot.append(res.total_ms)
        rounds.append(float(np.median(tot)))
        pre_all += pre
        inf_all += inf
        tot_all += tot
        if args.pause:
            time.sleep(args.pause)
    out = {
        "label": label, "backend": drv.runner.name, "load_s": round(load_s, 2), "first_step_ms": round(first_ms, 1),
        "pre_ms": round(float(np.median(pre_all)), 2), "inf_ms": round(float(np.median(inf_all)), 2),
        "total_ms": round(float(np.median(rounds)), 2), "round_medians": [round(x, 2) for x in rounds],
        "p10": round(float(np.percentile(tot_all, 10)), 2), "p90": round(float(np.percentile(tot_all, 90)), 2),
        "min": round(float(np.min(tot_all)), 2), "load_avg": round(os.getloadavg()[0], 2),
    }
    del first
    return out


def accuracy_vs_cpu(backend: str, opts: dict, args: argparse.Namespace, frames: list, n: int = 30) -> dict:
    """Same frame sequence from reset; compare action / plan against ort-cpu (after warm-up)."""
    cam = CameraModel.from_hfov(args.width, args.height, 70.0)
    a = OpenpilotDriver(args.model, cam, "ort-cpu")
    b = OpenpilotDriver(args.model, cam, backend, backend_options=opts)
    d_lat, d_acc, d_plan = [], [], []
    for i in range(n):
        ra = a.step(frames[i % len(frames)], t_ns=(i + 1) * 50_000_000)
        rb = b.step(frames[i % len(frames)], t_ns=(i + 1) * 50_000_000)
        if ra.valid:
            d_lat.append(abs(ra.desired_lat_accel - rb.desired_lat_accel))
            d_acc.append(abs(ra.desired_accel_raw - rb.desired_accel_raw))
            d_plan.append(float(np.abs(ra.plan_xyz - rb.plan_xyz).max()))
    return {"max_d_lat_accel": round(max(d_lat), 4), "max_d_accel": round(max(d_acc), 4),
            "max_d_plan_m": round(max(d_plan), 3)}


def m1_estimate(row: dict, cpu4: dict | None) -> str:
    if row["label"].startswith("ort-cpu"):
        base = cpu4 if cpu4 is not None else row
        est = base["total_ms"] * CPU_M1_FACTOR
        return f"~{est:.0f} ms (measured {base['total_ms']:.1f} with 4 threads × {CPU_M1_FACTOR})"
    lo, hi = (row["inf_ms"] * f for f in GPU_M1_FACTOR)
    cpu_part = row["pre_ms"] * CPU_M1_FACTOR
    return f"~{lo + cpu_part:.0f}–{hi + cpu_part:.0f} ms"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    ap.add_argument("--backends", default="ort-cpu,ort-coreml", help="comma-separated: ort-cpu, ort-coreml, tinygrad")
    ap.add_argument("--coreml-variants", default=",".join(COREML_VARIANTS), help="ModelFormat:MLComputeUnits, comma-separated")
    ap.add_argument("--steps", type=int, default=200, help="steps per round")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--pause", type=float, default=1.0, help="seconds to rest between rounds")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fmt", default="bgr", choices=("bgr", "nv12"), help="source frame format (Remote Play is nv12)")
    ap.add_argument("--video", type=Path, help="use real frames from a video")
    ap.add_argument("--no-partition", action="store_true", help="skip the CoreML partition report")
    ap.add_argument("--no-accuracy", action="store_true")
    ap.add_argument("--json", type=Path, help="also save results as JSON")
    args = ap.parse_args(argv)

    info = machine_info()
    print(f"machine: {info['cpu']}, {info['p_cores']}P+{info['e_cores']}E CPU, {info['gpu_cores']}-core GPU, {info['mem_gb']} GB; "
          f"load avg {os.getloadavg()[0]:.1f}")
    print(f"frames {args.width}x{args.height} {args.fmt}; {args.rounds} rounds × {args.steps} steps (warm-up {args.warmup})\n")
    frames = make_frames(args, 64)
    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    configs: list[tuple[str, str, dict]] = []
    if "ort-cpu" in backends:
        configs += [("ort-cpu", "ort-cpu", {}), ("ort-cpu(4 threads)", "ort-cpu", {"intra_threads": 4})]
    if "ort-coreml" in backends:
        for v in args.coreml_variants.split(","):
            fmt, units = v.split(":")
            configs.append((f"ort-coreml {fmt}/{units}", "ort-coreml", {"coreml_format": fmt, "coreml_units": units}))
    if "tinygrad" in backends:
        try:
            import tinygrad  # noqa: F401

            configs.append(("tinygrad", "tinygrad", {}))
        except ImportError:
            print("(skipping tinygrad: not installed)\n" + README_TINYGRAD)

    results = []
    for label, backend, opts in configs:
        print(f"== {label}", flush=True)
        try:
            row = run_config(label, backend, opts, args, frames)
        except Exception as e:  # one backend failing does not affect the others
            print(f"   failed: {type(e).__name__}: {e}")
            results.append({"label": label, "error": f"{type(e).__name__}: {e}"})
            continue
        if backend != "ort-cpu" and not args.no_accuracy:
            row["accuracy_vs_cpu"] = accuracy_vs_cpu(backend, opts, args, frames)
        if backend == "ort-coreml" and not args.no_partition:
            row["partition"] = coreml_partition_report(args.model, opts["coreml_format"], opts["coreml_units"])
        results.append(row)
        print(f"   load {row['load_s']} s, first step {row['first_step_ms']} ms; median per step {row['total_ms']} ms"
              f" (preprocess {row['pre_ms']}, inference {row['inf_ms']}; p10 {row['p10']} / p90 {row['p90']}; "
              f"rounds {row['round_medians']}; load {row['load_avg']})", flush=True)
        if "accuracy_vs_cpu" in row:
            print(f"   difference vs ort-cpu: {row['accuracy_vs_cpu']}")
        if "partition" in row:
            p = row["partition"]
            if "error" in p:
                print(f"   partition report failed: {p['error']}")
            else:
                print(f"   CoreML nodes {p['coreml_nodes']}/{p['nodes']}, {p['partitions']} partitions; left on CPU: "
                      f"{', '.join(p['cpu_nodes'])}")
                if p["reasons"]:
                    print(f"   reasons: {'; '.join(p['reasons'])}")

    cpu4 = next((r for r in results if r.get("label") == "ort-cpu(4 threads)" and "error" not in r), None)
    print("\n| Backend | Median per step (ms) | Preprocess | Inference | p90 | Max diff vs ort-cpu (lateral accel m/s²) | M1 estimate |")
    print("|---|---|---|---|---|---|---|")
    for r in results:
        if "error" in r:
            print(f"| {r['label']} | failed: {r['error'][:60]} | | | | | |")
            continue
        r["m1_estimate"] = m1_estimate(r, cpu4)
        acc = r.get("accuracy_vs_cpu", {}).get("max_d_lat_accel", "—")
        flag = " (inaccurate)" if isinstance(acc, float) and acc > 0.1 else ""
        print(f"| {r['label']} | {r['total_ms']} | {r['pre_ms']} | {r['inf_ms']} | {r['p90']} | {acc}{flag} "
              f"| {r['m1_estimate']} |")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"machine": info, "args": {k: str(v) for k, v in vars(args).items()},
                                         "results": results}, indent=2, ensure_ascii=False) + "\n")
        print(f"\nsaved {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
