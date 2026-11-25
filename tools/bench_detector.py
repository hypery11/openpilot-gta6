"""YOLO Core ML 偵測器基準測試：印出每張影格的毫秒數（前處理／推論／後處理／總計）。

用法：
    uv run python tools/bench_detector.py                      # 預設模型、CPU_AND_NE、1280x720
    uv run python tools/bench_detector.py --units CPU_AND_NE ALL CPU_AND_GPU CPU_ONLY
    uv run python tools/bench_detector.py --image some_frame.png --size 1920x1080 --repeat 7
    uv run python tools/bench_detector.py --all                # 另外量小地圖、車道線、光流（模擬器畫面）

同一台機器上有其他工作時數字會跳動：每個設定跑 --repeat 輪，每輪 --n 張，回報各輪中位數的中位數。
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
            sys.exit(f"讀不到影像 {path}")
        return cv2.resize(img, (w, h)) if img.shape[:2] != (h, w) else img
    samples = sorted((ROOT / "logs" / "sim_samples").glob("*.png")) + sorted((ROOT / "logs" / "sim_samples").glob("*.jpg"))
    if samples:
        img = cv2.imread(str(samples[0]))
        if img is not None:
            print(f"使用模擬器樣本 {samples[0].name}")
            return cv2.resize(img, (w, h)) if img.shape[:2] != (h, w) else img
    # 合成：天空、路面、幾個方塊「車」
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
    """模擬器（opgta6.sim）連續影格；沒有模擬器時用合成畫面。回傳 [(BGR, t_ns)]。"""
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
        print(f"使用模擬器畫面 {w}x{h} × {n}")
        return out
    except Exception as e:  # noqa: BLE001
        from opgta6.vision.minimap import demo_route, render_demo_frame

        print(f"模擬器不可用（{e}），改用合成畫面")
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
    gray = {id(img): cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for img, _ in seq}  # NV12 影格的 Y 平面不用轉換
    print(f"{'module':<12} {'median':>7} {'p90':>7} {'spread':>7}  (ms/影格，{repeat} 輪 × {n} 張，各輪中位數的中位數)")
    for name, (m, fn) in mods.items():
        meds, p90s = [], []
        k = 0
        for _ in range(repeat):
            ts = []
            for _ in range(n):
                img, t = seq[k % len(seq)]
                t += (k // len(seq)) * len(seq) * int(1e9 / 30)  # 時間一直往前
                k += 1
                t0 = time.perf_counter()
                fn(m, img, t)
                ts.append((time.perf_counter() - t0) * 1e3)
            meds.append(float(np.median(ts)))
            p90s.append(float(np.percentile(ts, 90)))
        print(f"{name:<12} {statistics.median(meds):7.2f} {statistics.median(p90s):7.2f} {max(meds) - min(meds):7.2f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="", help="mlpackage 路徑（預設自動找 models/yolo）")
    ap.add_argument("--units", nargs="+", default=["CPU_AND_NE"], help="CPU_ONLY CPU_AND_GPU CPU_AND_NE ALL")
    ap.add_argument("--image", default=None)
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--n", type=int, default=100, help="每輪張數")
    ap.add_argument("--repeat", type=int, default=5, help="輪數")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--all", action="store_true", help="另外量小地圖、車道線、光流")
    # 與其他工具一致的參數（本工具不使用）
    ap.add_argument("--shm", default=None)
    ap.add_argument("--cmd-port", type=int, default=None)
    ap.add_argument("--telem-port", type=int, default=None)
    args = ap.parse_args()

    model = args.model or str(find_model() or "")
    if not model or not Path(model).exists():
        sys.exit("找不到模型；先執行 uv run --with ultralytics python tools/export_yolo_coreml.py")
    w, h = (int(v) for v in args.size.lower().split("x"))
    frame = _sample_frame(args.image, w, h)
    print(f"模型 {Path(model).name}  影格 {w}x{h}  每輪 {args.n} 張 × {args.repeat} 輪")
    print(f"{'compute units':<13} {'pre':>6} {'infer':>6} {'post':>6} {'total':>6} {'p90':>6} {'spread':>6}  (ms，各輪中位數的中位數)")
    for u in args.units:
        r = bench(u, model, frame, args.n, args.repeat, args.warmup)
        print(
            f"{u:<13} {r['pre']:6.2f} {r['infer']:6.2f} {r['post']:6.2f} {r['total']:6.2f} {r['p90']:6.2f} {r['spread']:6.2f}"
            f"  載入 {r['load_s']:.1f} s、偵測 {int(r['n_det'])} 個"
        )
    if args.all:
        bench_modules(w, h, args.n, args.repeat)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
