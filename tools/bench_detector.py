"""YOLO Core ML detector benchmark: prints milliseconds per frame (preprocess/inference/postprocess/total).

Usage:
    uv run python tools/bench_detector.py                      # default model, CPU_AND_NE, 1280x720
    uv run python tools/bench_detector.py --units CPU_AND_NE ALL CPU_AND_GPU CPU_ONLY
    uv run python tools/bench_detector.py --image some_frame.png --size 1920x1080 --repeat 7
    uv run python tools/bench_detector.py --all                # also time minimap, lane lines, optical flow (simulator frames)

Numbers jump around when other work runs on the same machine: each setting runs --repeat rounds of --n frames and reports the median of the per-round medians.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from opgta6.vision.detector import DetectorConfig, ObjectDetector, find_model  # noqa: E402


def _sample_frame(path: str | None, w: int, h: int) -> np.ndarray:
    if path:
        img = cv2.imread(path)
        if img is None:
            sys.exit(f"cannot read image {path}")
        return cv2.resize(img, (w, h)) if img.shape[:2] != (h, w) else img
    samples = sorted((ROOT / "logs" / "sim_samples").glob("*.png")) + sorted((ROOT / "logs" / "sim_samples").glob("*.jpg"))
    if samples:
        img = cv2.imread(str(samples[0]))
        if img is not None:
            print(f"using simulator sample {samples[0].name}")
            return cv2.resize(img, (w, h)) if img.shape[:2] != (h, w) else img
    # synthetic: sky, road, a few box "cars"
    rng = np.random.default_rng(0)
    img = np.zeros((h, w, 3), np.uint8)
    img[: h // 3] = (200, 160, 120)
    img[h // 3 :] = (70, 70, 70)
    img = cv2.add(img, rng.integers(0, 25, img.shape, dtype=np.uint8))
    for i in range(4):
        x = int(w * (0.2 + 0.18 * i))
        cv2.rectangle(img, (x, int(h * 0.45)), (x + w // 12, int(h * 0.55)), (40 + 50 * i, 30, 160), -1)
    return img


def bench(units: str, model: str, frame: np.ndarray, n: int, repeat: int, warmup: int) -> dict[str, float]:
    t0 = time.perf_counter()
    det = ObjectDetector(DetectorConfig(model_path=model, compute_units=units))
    load_s = time.perf_counter() - t0
    for _ in range(warmup):
        det.process(frame)
    per_round: dict[str, list[float]] = {"pre": [], "infer": [], "post": [], "total": []}
    p90s = []
    n_det = 0
    for _ in range(repeat):
        rows = []
        for _ in range(n):
            r = det.process(frame)
            rows.append((r.ms_pre, r.ms_infer, r.ms_post, r.ms_total))
            n_det = len(r.detections)
        a = np.array(rows)
        for k, i in (("pre", 0), ("infer", 1), ("post", 2), ("total", 3)):
            per_round[k].append(float(np.median(a[:, i])))
        p90s.append(float(np.percentile(a[:, 3], 90)))
    out = {k: statistics.median(v) for k, v in per_round.items()}
    out["p90"] = statistics.median(p90s)
    out["load_s"] = load_s
    out["n_det"] = n_det
    out["spread"] = max(per_round["total"]) - min(per_round["total"])
    return out


def _sim_sequence(w: int, h: int, n: int = 40) -> list[tuple[np.ndarray, int]]:
    """Consecutive simulator (opgta6.sim) frames; synthetic frames if the simulator is unavailable. Returns [(BGR, t_ns)]."""
    try:
        from opgta6.sim import Renderer, SimWorld, WorldConfig

        world = SimWorld(config=WorldConfig(seed=1, npc_count=6, start_speed=14.0))
        rend = Renderer(world.course, w, h, "chase")
        out = []
        for _ in range(n):
            for _ in range(4):
                world.step(1 / 120, 0.0, 0.3, 0.0)
            gt = world.ground_truth()
            out.append((rend.render(world.render_view()).copy(), int(gt["sim_t"] * 1e9)))
        print(f"using simulator frames {w}x{h} × {n}")
        return out
    except Exception as e:  # noqa: BLE001
        from opgta6.vision.minimap import demo_route, render_demo_frame

        print(f"simulator unavailable ({e}), using synthetic frames")
        base = render_demo_frame(demo_route("right_turn"), w, h)
        out = []
        for i in range(n):
            img = np.roll(base, i * 3, axis=0)
            img[int(0.73 * h) :, : int(0.18 * w)] = base[int(0.73 * h) :, : int(0.18 * w)]
            out.append((img, int(i * 1e9 / 30)))
        return out


def bench_modules(w: int, h: int, n: int, repeat: int) -> None:
    from opgta6.vision.camera_model import CameraModel
    from opgta6.vision.flow import FlowSpeedEstimator
    from opgta6.vision.lanes import LaneDetector
    from opgta6.vision.minimap import MinimapRoute

    seq = _sim_sequence(w, h)
    cam = CameraModel.sim_chase(w, h)
    mods = {
        "minimap": (MinimapRoute(), lambda m, img, t: m.process(img)),
        "lanes": (LaneDetector(cam=cam), lambda m, img, t: m.process(img)),
        "flow": (FlowSpeedEstimator(cam=cam), lambda m, img, t: m.process(img, t_ns=t)),
        "flow(Y)": (FlowSpeedEstimator(cam=cam), lambda m, img, t: m.process(gray[id(img)], t_ns=t)),
    }
    gray = {id(img): cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for img, _ in seq}  # the Y plane of NV12 frames needs no conversion
    print(f"{'module':<12} {'median':>7} {'p90':>7} {'spread':>7}  (ms/frame, {repeat} rounds × {n} frames, median of per-round medians)")
    for name, (m, fn) in mods.items():
        meds, p90s = [], []
        k = 0
        for _ in range(repeat):
            ts = []
            for _ in range(n):
                img, t = seq[k % len(seq)]
                t += (k // len(seq)) * len(seq) * int(1e9 / 30)  # time keeps moving forward
                k += 1
                t0 = time.perf_counter()
                fn(m, img, t)
                ts.append((time.perf_counter() - t0) * 1e3)
            meds.append(float(np.median(ts)))
            p90s.append(float(np.percentile(ts, 90)))
        print(f"{name:<12} {statistics.median(meds):7.2f} {statistics.median(p90s):7.2f} {max(meds) - min(meds):7.2f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="", help="mlpackage path (default: find models/yolo automatically)")
    ap.add_argument("--units", nargs="+", default=["CPU_AND_NE"], help="CPU_ONLY CPU_AND_GPU CPU_AND_NE ALL")
    ap.add_argument("--image", default=None)
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--n", type=int, default=100, help="frames per round")
    ap.add_argument("--repeat", type=int, default=5, help="number of rounds")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--all", action="store_true", help="also time minimap, lane lines, optical flow")
    # arguments shared with the other tools (unused here)
    ap.add_argument("--shm", default=None)
    ap.add_argument("--cmd-port", type=int, default=None)
    ap.add_argument("--telem-port", type=int, default=None)
    args = ap.parse_args()

    model = args.model or str(find_model() or "")
    if not model or not Path(model).exists():
        sys.exit("model not found; run uv run --with ultralytics python tools/export_yolo_coreml.py first")
    w, h = (int(v) for v in args.size.lower().split("x"))
    frame = _sample_frame(args.image, w, h)
    print(f"model {Path(model).name}  frames {w}x{h}  {args.n} frames per round × {args.repeat} rounds")
    print(f"{'compute units':<13} {'pre':>6} {'infer':>6} {'post':>6} {'total':>6} {'p90':>6} {'spread':>6}  (ms, median of per-round medians)")
    for u in args.units:
        r = bench(u, model, frame, args.n, args.repeat, args.warmup)
        print(
            f"{u:<13} {r['pre']:6.2f} {r['infer']:6.2f} {r['post']:6.2f} {r['total']:6.2f} {r['p90']:6.2f} {r['spread']:6.2f}"
            f"  loaded {r['load_s']:.1f} s, {int(r['n_det'])} detections"
        )
    if args.all:
        bench_modules(w, h, args.n, args.repeat)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
