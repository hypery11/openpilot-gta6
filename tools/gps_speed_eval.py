"""Ground-truth speed from the GPS route-distance label vs. speed estimators (live log, flow-only, odometry-only)."""
import sys, json, cv2, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1])); sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from gps_speed_eval_lib import read_label
from opgta6.vision.camera_model import CameraModel
from opgta6.vision.flow import FlowSpeedEstimator
from opbridge import profiles
CO_SCALE = profiles.get("gta-vcam").co_scale
d = sys.argv[1]
runs = [json.loads(l) for l in open(f"{d}/run.jsonl")]
fps = 20
cap = cv2.VideoCapture(f"{d}/frames.mp4")
n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fl = FlowSpeedEstimator(cam=CameraModel(width=1920, height=1080, hfov_deg=70.0, cam_height_m=3.1, pitch_deg=6.2, x_m=-9.6))
SUB = {"3": "58", "9": "5", "8": "6", "6": "8", "5": "39"}
dist, flow = [], []
prev = None
for i in range(n):
    ok, bgr = cap.read()
    if not ok: break
    r = fl.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), t_ns=int(i / fps * 1e9))
    if r.valid and r.v_mps is not None:
        flow.append((i / fps, r.v_mps))
    if i % 5: continue
    lab = read_label(bgr)
    if lab is None: continue
    m, unit = lab
    cands = [m]
    if unit == "km":  # 5 is often read as 3/9: try swapping one digit and pick the one closest to the previous reading
        s = f"{m/1000:.2f}"
        for k, ch in enumerate(s):
            for alt in SUB.get(ch, ""):
                cands.append(float(s[:k] + alt + s[k+1:]) * 1000)
    if prev is not None:
        best = min(cands, key=lambda c: abs(c - prev[1]))
        if abs(best - prev[1]) > 150 + 30 * (i / fps - prev[0]):
            continue
        m = best
    prev = (i / fps, m)
    dist.append(prev)
dist = np.array(dist); flow = np.array(flow)
# ground truth: linear regression over 10 s windows (10 m resolution → about ±1 m/s)
rows = []
for tc in np.arange(dist[0, 0] + 5, dist[-1, 0] - 5, 2.5):
    w = (dist[:, 0] >= tc - 5) & (dist[:, 0] <= tc + 5)
    if w.sum() < 20: continue
    coef = np.polyfit(dist[w, 0], dist[w, 1], 1)
    slope = -coef[0]
    resid = dist[w, 1] - np.polyval(coef, dist[w, 0])
    if np.std(resid) > 12.0 or not (0.0 <= slope < 45.0):  # navigation reroute (distance jump) or OCR misread → skip this window
        continue
    lw = [x for x in runs if tc - 5 <= x["t"] <= tc + 5]
    if not lw or not all(x.get("active") for x in lw): continue
    v_live = np.mean([x["v"] for x in lw])
    co = [x["co_v"] / (x.get("co_ratio") or CO_SCALE) for x in lw if x.get("co_v") is not None]
    fw = (flow[:, 0] >= tc - 5) & (flow[:, 0] <= tc + 5)
    v_flow = float(np.median(flow[fw, 1])) if fw.sum() > 20 else np.nan
    v_co = np.mean(co) if co else np.nan
    rows.append((tc, slope, v_live, v_co, v_flow, np.nanmean([v_co, v_flow]), np.nanmedian([v_co, v_flow, v_live])))
rows = np.array(rows)
print(f"windows {len(rows)}  (10 s, all engaged)")

for name, k in (("live (cross-check)", 2), ("odometry only", 3), ("flow only (median)", 4), ("mean(flow, odo)", 5)):
    e = (rows[:, k] - rows[:, 1]) * 3.6
    e = e[np.isfinite(e)]
    print(f"{name:20s} bias {np.mean(e):+5.1f} km/h  rmse {np.sqrt(np.mean(e**2)):5.1f}  p90|e| {np.percentile(np.abs(e), 90):5.1f}")
print("gt km/h:", np.round(rows[:, 1] * 3.6, 0)[:40])
print(f"gt speed: mean {np.mean(rows[:, 1]) * 3.6:.1f} km/h, sd {np.std(rows[:, 1]) * 3.6:.1f} (10 s windows)")
