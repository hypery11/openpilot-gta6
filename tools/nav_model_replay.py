#!/usr/bin/env python3
"""Offline replay of the N16 navigation model: recorded intersection clips → virtual camera → openpilot's warp → nav model, comparing paths for different `navigation` inputs.

Not connected to openpilot (no msgq/VisionIPC, no control output): loads the two pkl files modeld uses directly and follows modeld's ModelState
(pinned 4973478a + the navigation inputs from patch 0006) to pack inputs, carry recurrent state and slice outputs. Every condition starts from zero state on the same frames,
and only `navigation` differs → any difference in output comes from the navigation input.

  Conditions: none (all 0), right:20 / left:20 ("turn right/left in 20 m", fixed for the whole clip), keep-right:300, gps (the instruction read during recording),
       map-right:20 (hand-drawn nav_map: intersection 20 m ahead, route turns right), desire-right (turn signal → turnRight desire); combine with +
  Path: plan y (openpilot coordinates, right positive) at 1/2/3 s; action[0] = desired lateral acceleration, curvature = action[0] / max(2.5, v)² (right positive)

Frames: logs/opbridge_xxx/frames.mp4 (chase camera, run.sh --record) + frames.jsonl; pitch, ego box, calibration and speed come from run.jsonl.
Uses the GPU (about 35–45 ms per frame): pauses while openpilot is engaged (latest run.jsonl has active = true); --no-guard skips this.

  uv run python tools/nav_model_replay.py logs/opbridge_20261120_104006 --start 90 --frames 120
  uv run python tools/nav_model_replay.py logs/opbridge_20261120_104006 --cond none right:20 gps --bench 20 \\
      --bench-pkl $OPENPILOT_DIR/openpilot/selfdrive/modeld/models/driving_tinygrad.big.pkl
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import io
import json
import math
import pickle
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from opbridge.opdir import openpilot_dir  # noqa: E402

OP = openpilot_dir()
MODELS = OP / "openpilot/selfdrive/modeld/models"

NAV_INPUTS = ("nav_map", "navigation")
T_IDXS = np.array([10.0 * (i / 32) ** 2 for i in range(33)])  # ModelConstants.T_IDXS
DESIRE_LEN = 8
DT_MDL = 0.05


# ---------------------------------------------------------------- openpilot geometry (common/transformations, pure numpy copy)
def _rot_from_euler(rpy) -> np.ndarray:
    r, p, y = rpy
    rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    return rz @ ry @ rx


_VIEW_FROM_DEVICE = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]).T
_MED_K = np.array([[910.0, 0.0, 256.0], [0.0, 910.0, 47.6], [0.0, 0.0, 1.0]])
_SBIG_K = np.array([[455.0, 0.0, 256.0], [0.0, 455.0, 0.5 * (256 + 47.6)], [0.0, 0.0, 1.0]])


def get_warp_matrix(rpy_calib, intrinsics: np.ndarray, bigmodel_frame: bool) -> np.ndarray:
    """= openpilot.common.transformations.model.get_warp_matrix (camera pixels ← model input pixels)."""
    calib_from_model = np.linalg.inv((_SBIG_K if bigmodel_frame else _MED_K) @ _VIEW_FROM_DEVICE)
    return intrinsics @ _VIEW_FROM_DEVICE @ _rot_from_euler(rpy_calib) @ calib_from_model


# ---------------------------------------------------------------- modeld's ModelState (Mac: METAL, not chestnut)
class _OnlySlices(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("builtins", "slice"):
            return slice
        raise pickle.UnpicklingError(f"output_slices: unexpected {module}.{name}")


class NavModelState:
    """Offline copy of modeld.ModelState: pack_inputs, state queues (outputs written straight back to the input buffers), run (with patch 0006's navigation inputs)."""

    def __init__(self, pkl: Path, warp_pkl: Path, cam_w: int = 1928, cam_h: int = 1208):
        from tinygrad import Context, Tensor
        try:
            from tinygrad.codegen.compile import lower_and_compile  # openpilot 1.0
        except ImportError:
            from tinygrad.engine.realize import lower_and_compile

        from examples.openpilot.helpers import load_pickle
        from opbridge.frames import nv12_info

        # these two pkl files are tinygrad JITs compiled on this machine (modeld unpickles them the same way); only use files you built yourself
        with Context(DEV="METAL"):  # = modeld helpers.load_oob (Darwin)
            jits = load_pickle(str(pkl), out_of_band=True)
        self.jits = jits
        self.model_device = jits["input_specs"]["new_img"][2]
        self.input_shapes = {name: (shape, np.dtype(dtype)) for name, (shape, dtype, _) in jits["input_specs"].items()}
        self.state_pairs = {name: f"next_{name}" for name in self.input_shapes
                            if f"next_{name}" in jits["metadata"]["output_shapes"]}
        self.vision_input_names = ("img", "big_img")
        self.output_slices = _OnlySlices(io.BytesIO(base64.b64decode(jits["metadata"]["metadata"]["output_slices"]))).load()
        self.prev_desire = np.zeros(DESIRE_LEN, dtype=np.float32)
        stride, y_height, uv_height, _ = nv12_info(cam_w, cam_h)
        self.frame_copy_size = stride * (y_height + uv_height)
        self.pack_inputs()
        with open(warp_pkl, "rb") as f:
            self.run_warp = pickle.load(f)["run"]
        self.run_warp.captured._linear = lower_and_compile(self.run_warp.captured._linear)
        self.run_model = jits["run"]
        self.run_model.captured._linear = lower_and_compile(self.run_model.captured._linear)
        self.outputs = {name: Tensor(np.zeros(shape, dtype=dtype), device=device).realize()
                        for name, (shape, dtype, device) in jits["output_specs"].items()}
        self.swap_state = hasattr(Tensor, "export")  # openpilot 1.0: the new state has its own buffer, swapped after each run
        for name, next_name in self.state_pairs.items():
            if self.swap_state:
                break
            state = self.input_queues[name]
            self.outputs[next_name] = _input_view(state._buffer(), state.shape, state.dtype, 0)
        self.copy_outputs = _compile_copy(self.outputs["outputs"].to("CPU"))

    def pack_inputs(self) -> None:
        from tinygrad import Tensor
        from tinygrad.dtype import dtypes
        from tinygrad.helpers import round_up

        self.input_queues = {name: Tensor(np.zeros(shape, dtype=dtype), device=self.model_device).realize()
                             for name, (shape, dtype) in self.input_shapes.items() if name in self.state_pairs}
        shapes = {"tfm": (2, 3, 3)} | {name: shape for name, (shape, _) in self.input_shapes.items()
                                       if name not in self.state_pairs and name != "new_img"}
        npy_size = sum(round_up(math.prod(shape) * 4, 128) for shape in shapes.values())
        self.packed_input = np.zeros(npy_size + 2 * self.frame_copy_size, dtype=np.uint8)
        self.input_host = Tensor(self.packed_input, device="NPY")
        self.input_device = self.input_host.to(self.model_device)
        self.copy_inputs = _compile_copy(self.input_device)
        self.copy_inputs()
        self.npy = {}
        offset = 0
        for name, shape in shapes.items():
            self.npy[name] = np.ndarray(shape, dtype=np.float32, buffer=self.packed_input, offset=offset)
            self.input_queues[name] = _input_view(self.input_device._buffer(), shape, dtypes.float32, offset)
            offset += round_up(self.npy[name].nbytes, 128)
        self.frames = self.packed_input[npy_size:].reshape(2, self.frame_copy_size)
        self.warp_inputs = {"input_frame": _input_view(self.input_device._buffer(), self.frames.shape, dtypes.uint8, npy_size),
                            "M_inv": self.input_queues.pop("tfm")}

    def reset(self) -> None:
        """Return to the freshly loaded state (recurrent state, desire pulse, packed buffers all 0).
        Clears state with a host → GPU copy rather than assign(0): that would compile a kernel on the fly, which on a Mac needs the HCQ_RUNTIME_DEV compiler."""
        from tinygrad.device import Buffer

        self.packed_input[:] = 0
        for key in self.state_pairs:
            buf = self.input_queues[key]._buffer()
            buf.copy_from(Buffer("NPY", buf.nbytes, opaque=memoryview(bytearray(buf.nbytes))))
        self.prev_desire[:] = 0

    def run(self, bufs: dict, transforms: dict, inputs: dict) -> np.ndarray:
        for i, key in enumerate(self.vision_input_names):
            np.copyto(self.frames[i], np.frombuffer(bufs[key], dtype=np.uint8, count=self.frame_copy_size))
            self.npy["tfm"][i] = transforms[key]
        inputs["desire_pulse"][0] = 0
        self.npy["desire"][:] = np.where(inputs["desire_pulse"] - self.prev_desire > .99, inputs["desire_pulse"], 0)
        self.prev_desire[:] = inputs["desire_pulse"]
        self.npy["traffic_convention"][:] = inputs["traffic_convention"]
        self.npy["action_t"][:] = inputs["action_t"]
        for name in NAV_INPUTS:  # patch 0006: only the nav model has these two inputs; not given → 0
            if name in self.npy:
                self.npy[name][:] = inputs.get(name, 0)
        self.copy_inputs()
        self.input_queues["new_img"] = self.run_warp(**self.warp_inputs)
        self.run_model(output_buffers=self.outputs, **self.input_queues)
        out = self.copy_outputs().numpy()[0]
        if self.swap_state:
            for name, next_name in self.state_pairs.items():
                self.input_queues[name], self.outputs[next_name] = self.outputs[next_name], self.input_queues[name]
        return out

    def describe(self) -> dict:
        md = self.jits["metadata"]
        return {"input_specs": {k: [list(s), d] for k, (s, d, _) in self.jits["input_specs"].items()},
                "output_shapes": {k: list(v) for k, v in md["output_shapes"].items()},
                "output_slices": {k: [v.start, v.stop] for k, v in self.output_slices.items()},
                "checkpoint": md["metadata"].get("model_checkpoint"), "state_pairs": list(self.state_pairs)}


def _input_view(buffer, shape, dtype, offset):
    from tinygrad import Tensor
    from tinygrad.uop.ops import UOp

    view = buffer.view(math.prod(shape) * dtype.itemsize, offset).ensure_allocated()
    return Tensor(UOp.from_buffer(view, dtype)).reshape(shape)


def _compile_copy(tensor):
    from tinygrad import Tensor
    from tinygrad.engine.jit import CapturedJit
    if hasattr(Tensor, "export"):  # openpilot 1.0, as in its modeld.compile_copy
        fn, externs = Tensor.export(tensor)
        jit = CapturedJit(tensor, Tensor.compile(fn), externs, [], [], {})
        return lambda: jit([], {})
    from tinygrad.engine.realize import compile_linear

    jit = CapturedJit(tensor, compile_linear(tensor.schedule_linear()), [], [])
    return lambda: jit([], {})


# ---------------------------------------------------------------- outputs → metrics
def metrics(raw: np.ndarray, sl: dict, v_ego: float) -> dict:
    plan = raw[sl["plan"]][: 33 * 15].reshape(33, 15)  # parse_mdn: the first half is the mean
    ds = raw[sl["desire_state"]].astype(np.float64)
    ds = np.exp(ds - ds.max())
    ds /= ds.sum()
    act = raw[sl["action"]]
    out = {f"y{t}s": float(np.interp(t, T_IDXS, plan[:, 1])) for t in (1, 2, 3)}
    out.update({"x3s": float(np.interp(3, T_IDXS, plan[:, 0])), "yaw2s": float(np.interp(2, T_IDXS, plan[:, 11])),
                "lat_acc": float(act[0]), "curv": float(act[0]) / max(2.5, v_ego) ** 2,
                "p_turn_left": float(ds[1]), "p_turn_right": float(ds[2]), "p_none": float(ds[0])})
    return out


# ---------------------------------------------------------------- recordings
def _read_jsonl(p: Path) -> list[dict]:
    rows = []
    for line in open(p):
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass
    return rows


def _nearest(rows: list[dict], tms: np.ndarray, t: float) -> dict:
    return rows[int(np.clip(np.searchsorted(tms, t), 0, len(rows) - 1))]


def bgr_to_nv12(bgr: np.ndarray) -> np.ndarray:
    import cv2

    h, w = bgr.shape[:2]
    yuv = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
    u = yuv[h: h + h // 4].reshape(h // 2, w // 2)
    v = yuv[h + h // 4:].reshape(h // 2, w // 2)
    return np.concatenate([yuv[:h], np.stack([u, v], axis=-1).reshape(h // 2, w)], axis=0)


def load_segment(drive: Path, start: int, n: int, profile_name: str, frame_copy_size: int) -> dict:
    """Recording frames [start, start+n) → virtual camera (same code as run.py) → the NV12 openpilot receives (only the parts modeld reads)."""
    import cv2

    from opbridge import profiles
    from opbridge.frames import VirtualCamera

    meta = _read_jsonl(drive / "frames.jsonl")
    rows = [r for r in _read_jsonl(drive / "run.jsonl") if "tm" in r]
    tms = np.array([r["tm"] for r in rows])
    if start + n > len(meta):
        raise SystemExit(f"[nav_replay] {drive.name} has {len(meta)} recorded frames, asked for {start}..{start + n}")
    r0 = _nearest(rows, tms, meta[start]["t"])
    prof = profiles.get(profile_name)
    if prof.vcam is None:
        raise SystemExit(f"[nav_replay] profile {profile_name} has no virtual camera")
    chase = dataclasses.replace(prof.chase(), pitch_deg=float(r0.get("src_pitch") or prof.src_pitch_deg))
    vc = VirtualCamera(chase, prof.vcam, ego_boxes=prof.ego_boxes, temporal=True,
                       ego_rect=tuple(r0["ego_rect"]) if r0.get("ego_rect") else None)
    rpy = r0.get("rpy") or [0.0, 0.0, 0.0]
    focal = float(prof.op_env()["OPGTA6_PC_FOCAL"])
    K = np.array([[focal, 0.0, 1928 / 2], [0.0, focal, 1208 / 2], [0.0, 0.0, 1.0]])
    cap = cv2.VideoCapture(str(drive / "frames.mp4"))
    frames, info, last_t = [], [], None
    for i in range(start + n):
        ok, bgr = cap.read()
        if not ok:
            raise SystemExit(f"[nav_replay] frames.mp4 ended at frame {i}")
        if i < start:
            continue
        t = meta[i]["t"]
        r = _nearest(rows, tms, t)
        # same as during recording: online calibration changed the pitch, YOLO measured a new ego box → rebuild the virtual camera tables
        if r.get("src_pitch") is not None and abs(float(r["src_pitch"]) - vc.src_pitch_deg) > 1e-6:
            vc.set_src_pitch(float(r["src_pitch"]), background=False)
        if r.get("ego_rect") and tuple(r["ego_rect"]) != vc.ego_rect_wanted:
            vc.set_ego_rect(tuple(r["ego_rect"]), background=False)
        dt = 0.0 if last_t is None else min(0.2, max(0.0, t - last_t))
        last_t = t
        packed = vc.pack(bgr_to_nv12(bgr), (float(r["v"]) * dt, float(r["yaw"]) * dt) if dt > 0 else None)
        frames.append(np.frombuffer(packed, dtype=np.uint8, count=frame_copy_size).copy())
        nav = r.get("nav")
        gps = (nav[1], nav[2]) if nav and nav[1] in ("left", "right") and nav[2] is not None else None
        info.append({"frame": i, "t": round(t - meta[start]["t"], 2), "v_ego": float(r.get("v_ego") or 0.0), "gps": gps})
    lat_delay = float(r0.get("lat_delay") or 1.0)
    return {"frames": frames, "info": info, "rpy": rpy, "focal": focal,
            "src_pitch": [chase.pitch_deg, vc.src_pitch_deg], "ego_rect": [r0.get("ego_rect"), vc.ego_rect_wanted],
            "lat_delay": lat_delay,
            "M_main": get_warp_matrix(rpy, K, False).astype(np.float32),
            "M_extra": get_warp_matrix(rpy, K, True).astype(np.float32)}


# ---------------------------------------------------------------- safety: do not compete for the GPU while openpilot is engaged
def openpilot_engaged() -> bool:
    runs = sorted((ROOT / "logs").glob("opbridge_*/run.jsonl"), key=lambda p: p.stat().st_mtime)
    if not runs or time.time() - runs[-1].stat().st_mtime > 5.0:
        return False  # run.py is not running
    with open(runs[-1], "rb") as f:
        f.seek(max(0, runs[-1].stat().st_size - 16384))
        lines = f.read().decode(errors="ignore").strip().splitlines()
    for line in reversed(lines):
        try:
            return bool(json.loads(line).get("active"))
        except ValueError:
            continue
    return False


def wait_not_engaged(enabled: bool) -> None:
    if not enabled:
        return
    t0, said = time.monotonic(), False
    while openpilot_engaged():
        if not said:
            print("[nav_replay] openpilot is engaged: pausing GPU work until it disengages", flush=True)
            said = True
        if time.monotonic() - t0 > 600:
            raise SystemExit("[nav_replay] openpilot still engaged after 10 min: giving up")
        time.sleep(1.0)
    if said:
        print("[nav_replay] openpilot disengaged: resuming", flush=True)


# ---------------------------------------------------------------- conditions
DESIRE_TURN = {"left": 1, "right": 2}  # log.Desire.turnLeft / turnRight


def synthetic_nav_map(side: str, dist_m: float, road_px: float = 15.0) -> np.ndarray:
    """Hand-drawn `nav_map` (in the format of the pinned navigation/renderer.py): 1 m/px, ego at (128, 192) facing up, background 0,
    roads 255 (width road_px, about a secondary arterial), route 128 (5 px, drawn over the road), ego as a white arrow with a black outline.
    Intersection dist_m ahead; the route runs straight from the bottom edge to the intersection, then turns to `side`. Only for checking whether the model turns "when it has a map"."""
    import cv2

    img = np.zeros((256, 256), np.uint8)
    ego, cy = (128, 192), int(round(192 - dist_m))
    w = max(1, int(round(road_px)))
    cv2.line(img, (128, 255), (128, 0), 255, w, cv2.LINE_AA)  # road straight ahead
    cv2.line(img, (0, cy), (255, cy), 255, w, cv2.LINE_AA)  # cross road
    end = (255, cy) if side == "right" else (0, cy)
    cv2.polylines(img, [np.array([(128, 255), (128, cy), end], np.int32)], False, 128, 5, cv2.LINE_AA)
    arrow = (np.array([(0, -9), (7, 7), (0, 3), (-7, 7)], np.float64) + ego).round().astype(np.int32)
    cv2.fillPoly(img, [arrow], 255, cv2.LINE_AA)
    cv2.polylines(img, [arrow], True, 0, 2, cv2.LINE_AA)
    return img


def parse_cond(cond: str) -> dict:
    """'none', 'gps', 'right:20', 'keep-left:300', 'map-right:20' (map only), 'desire-right' (turn desire); combine with +:
    'right:20+map-right:20+desire-right'."""
    out = {"nav": None, "map": None, "desire": None}
    for part in cond.split("+"):
        if part == "none":
            continue
        if part == "gps":
            out["nav"] = "gps"
        elif part.startswith("map-"):
            side, dist = part[4:].split(":")
            out["map"] = (side, float(dist))
        elif part.startswith("desire-"):
            out["desire"] = part[7:]
        else:
            kind_side, dist = part.split(":")
            kind, side = ("keep", kind_side[5:]) if kind_side.startswith("keep-") else ("turn", kind_side)
            out["nav"] = (kind, side, float(dist))
    return out


def nav_vector_for(spec: dict, gps) -> np.ndarray | None:
    from opbridge.navinstr import TurnInstr
    from opbridge.navmodel import navigation_vector

    if spec["nav"] is None:
        return None
    if spec["nav"] == "gps":
        return navigation_vector(TurnInstr(gps[0], float(gps[1]), "turn")) if gps else None
    kind, side, dist = spec["nav"]
    return navigation_vector(TurnInstr(side, dist, kind))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("drive", type=Path, help="logs/opbridge_xxx with frames.mp4 + frames.jsonl + run.jsonl")
    ap.add_argument("--start", type=int, default=0, help="first recorded frame")
    ap.add_argument("--frames", type=int, default=120, help="frames per condition (20 Hz)")
    ap.add_argument("--cond", nargs="+", default=["none", "right:20", "left:20"])
    ap.add_argument("--pkl", type=Path, default=MODELS / "driving_tinygrad.nav.pkl")
    ap.add_argument("--warp", type=Path, default=MODELS / "driving_warp_1928x1208_tinygrad.pkl")
    ap.add_argument("--tinygrad", type=Path, default=OP / "tinygrad_repo", help="openpilot's pinned tinygrad checkout")
    ap.add_argument("--profile", default="gta-vcam")
    ap.add_argument("--tail", type=int, default=20, help="summary = mean of the last N frames")
    ap.add_argument("--bench", type=int, default=0, help="extra timed runs on one frame (nav pkl and --bench-pkl)")
    ap.add_argument("--bench-pkl", type=Path, nargs="*", default=[], help="other driving pkls to time on the same frame")
    ap.add_argument("--json", type=Path, help="write per-frame results here")
    ap.add_argument("--no-guard", action="store_true", help="run even while openpilot is engaged")
    args = ap.parse_args()
    sys.dont_write_bytecode = True  # tinygrad loads from the openpilot checkout: do not leave __pycache__ there
    sys.path.insert(0, str(args.tinygrad))
    sys.path.insert(0, str(ROOT))
    drive = args.drive if args.drive.is_absolute() or args.drive.exists() else ROOT / args.drive
    guard = not args.no_guard

    wait_not_engaged(guard)
    t0 = time.perf_counter()
    model = NavModelState(args.pkl, args.warp)
    desc = model.describe()
    print(f"[nav_replay] loaded {args.pkl.name} in {time.perf_counter() - t0:.1f} s; checkpoint {desc['checkpoint']}", flush=True)
    for k, (shape, dt) in desc["input_specs"].items():
        print(f"  in  {k:30s} {str(tuple(shape)):22s} {dt}")
    print(f"  out outputs {desc['output_shapes']['outputs']}; state pairs {desc['state_pairs']}")
    has_nav = all(n in model.input_shapes for n in NAV_INPUTS)
    if not has_nav:
        print("[nav_replay] this pkl has no navigation inputs: every condition gives the same output", flush=True)

    seg = load_segment(drive, args.start, args.frames, args.profile, model.frame_copy_size)
    print(f"[nav_replay] {drive.name} frames {args.start}..{args.start + args.frames - 1}: rpy {seg['rpy']}, "
          f"focal {seg['focal']:.1f}, src pitch {seg['src_pitch'][0]:.2f} -> {seg['src_pitch'][1]:.2f}, "
          f"ego rect {seg['ego_rect'][0]} -> {seg['ego_rect'][1]}, lateral delay {seg['lat_delay']:.2f} s", flush=True)
    lat_t = seg["lat_delay"] + DT_MDL + DT_MDL / 2
    long_t = 0.5 + 0.3 + DT_MDL + DT_MDL / 2  # OPGTA6_LONG_DELAY 0.5 + LONG_SMOOTH 0.3
    bufs_tf = {"img": seg["M_main"], "big_img": seg["M_extra"]}

    results, times = {}, []
    for cond in args.cond:
        spec = parse_cond(cond)
        nav_map = None if spec["map"] is None else synthetic_nav_map(*spec["map"]).astype(np.float32)[None, None]
        wait_not_engaged(guard)
        model.reset()
        rows = []
        for k, fr in enumerate(seg["frames"]):
            if k % 40 == 0:
                wait_not_engaged(guard)
            inf = seg["info"][k]
            inputs = {"desire_pulse": np.zeros(DESIRE_LEN, dtype=np.float32),
                      "traffic_convention": np.array([1.0, 0.0], dtype=np.float32),
                      "action_t": np.array([lat_t, long_t], dtype=np.float32)}
            if spec["desire"] is not None:  # turn signal stays on: modeld gives the model a pulse only on the rising edge
                inputs["desire_pulse"][DESIRE_TURN[spec["desire"]]] = 1.0
            nv = nav_vector_for(spec, inf["gps"])
            if nv is not None:
                inputs["navigation"] = nv
            if nav_map is not None:
                inputs["nav_map"] = nav_map
            st = time.perf_counter()
            raw = model.run({"img": fr, "big_img": fr}, bufs_tf, inputs)
            times.append(time.perf_counter() - st)
            m = metrics(raw, model.output_slices, inf["v_ego"])
            rows.append({**inf, **m, "nav_code": int(np.argmax(nv[:46])) if nv is not None else None,
                         "nav_dist": float(nv[46] * 100) if nv is not None else None,
                         "finite": bool(np.isfinite(raw).all())})
        results[cond] = rows

    keys = ["y1s", "y2s", "y3s", "yaw2s", "lat_acc", "curv", "p_turn_right", "p_turn_left"]
    cw = max(12, *(len(c) for c in results))
    print(f"\n[nav_replay] mean of the last {args.tail} frames (openpilot frame: y right +, curvature right +)")
    print(f"  {'condition':{cw}s}" + "".join(f"{k:>13s}" for k in keys))
    summary = {}
    for cond, rows in results.items():
        tail = rows[-args.tail:]
        summary[cond] = {k: statistics.fmean(r[k] for r in tail) for k in keys}
        summary[cond]["all_finite"] = all(r["finite"] for r in rows)
        print(f"  {cond:{cw}s}" + "".join(f"{summary[cond][k]:13.4f}" for k in keys))
    if "none" in summary:
        print("  difference vs none:")
        for cond in summary:
            if cond != "none":
                print(f"  {cond:{cw}s}" + "".join(f"{summary[cond][k] - summary['none'][k]:+13.4f}" for k in keys))
    if not all(s["all_finite"] for s in summary.values()):
        print("[nav_replay] WARNING: non-finite model outputs", flush=True)
    ms = sorted(t * 1000 for t in times)
    print(f"\n[nav_replay] modeld-equivalent run (inputs + warp + model + outputs): n={len(ms)} "
          f"median {statistics.median(ms):.1f} ms, p90 {ms[int(0.9 * (len(ms) - 1))]:.1f} ms, max {ms[-1]:.1f} ms")

    bench = {}
    if args.bench:
        fr = seg["frames"][-1]
        inputs = lambda: {"desire_pulse": np.zeros(DESIRE_LEN, dtype=np.float32),  # noqa: E731
                          "traffic_convention": np.array([1.0, 0.0], dtype=np.float32),
                          "action_t": np.array([lat_t, long_t], dtype=np.float32)}
        others = []
        for p in args.bench_pkl:
            wait_not_engaged(guard)
            others.append((p.name, NavModelState(p, args.warp)))
        for name, m in [(args.pkl.name, model)] + others:
            bench[name] = []
        for _ in range(args.bench):  # interleaved: compare under the same GPU load
            wait_not_engaged(guard)
            for name, m in [(args.pkl.name, model)] + others:
                st = time.perf_counter()
                m.run({"img": fr, "big_img": fr}, bufs_tf, inputs())
                bench[name].append((time.perf_counter() - st) * 1000)
        print(f"[nav_replay] benchmark, {args.bench} interleaved runs each:")
        for name, ts in bench.items():
            s = sorted(ts)
            print(f"  {name:32s} median {statistics.median(s):6.1f} ms  min {s[0]:6.1f}  max {s[-1]:6.1f}")

    if args.json:
        args.json.write_text(json.dumps({"drive": str(drive), "start": args.start, "frames": args.frames,
                                         "pkl": str(args.pkl), "model": desc, "segment": {k: seg[k] for k in (
                                             "rpy", "focal", "src_pitch", "ego_rect", "lat_delay")},
                                         "summary": summary, "per_frame": results, "run_ms": ms, "bench_ms": bench},
                                        indent=1))
        print(f"[nav_replay] wrote {args.json}")


if __name__ == "__main__":
    main()
