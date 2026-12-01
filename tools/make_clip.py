#!/usr/bin/env python3
"""Cut demo clips from opbridge recordings (logs/opbridge_*/frames.mp4 + run.jsonl [+ hud.jsonl]).

Draws openpilot's view (planned path, lane lines, lead car, status) over the game image with the same code as the live overlay in tools/rp_view.py
(opbridge/hud.draw) and writes a silent H.264 MP4 (the recording has no audio anyway: no radio music). Nothing is uploaded; output goes to
media/clips/ in the working folder (external drive, not the system disk).

Overlay sources:
  hud.jsonl (HUD packets run.py saves every 0.1 s when --record is on) → identical to the live view
  older recordings without hud.jsonl → rebuilt from run.jsonl: path = openpilot's planned curvature at that moment, lane lines = the model's left/right lane-line distances
  (approximate; the footer says "approx. overlay")

  uv run python tools/make_clip.py --find                       # latest completed recording: list the best assist segments
  uv run python tools/make_clip.py --find --all                 # all recordings
  uv run python tools/make_clip.py --best 15                    # pick the best 15 seconds automatically → media/clips/
  uv run python tools/make_clip.py --log logs/opbridge_X --start 312.5 --dur 15
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from opbridge import hud  # noqa: E402

FPS = 20.0  # run.py's record_loop always writes at 20 fps (one line per frame in frames.jsonl)
SRC_W, SRC_H = 1920, 1080
OUT_DIR = ROOT / "media" / "clips"
README_LIMIT_MB = 10.0  # GitHub free plan: size limit for videos dragged into a README/issue
CAPTION = "openpilot driving from the video only  |  real time, unedited"


# ---------------------------------------------------------------- reading recordings
@dataclass
class Recording:
    dir: Path
    frame_ids: np.ndarray  # video frame i → camera frame id
    tel: dict[int, dict]  # frame id → that run.jsonl row (only the needed fields)
    hud: list[tuple[int, dict]] | None  # (frame id, HUD packet), sorted by frame
    profile: str


KEEP = ("t", "frame", "active", "engageable", "state", "v_ego", "v", "v_cruise", "md_curv", "curv", "rec", "alert",
        "guard", "block", "lane_probs", "ll", "lz", "lead", "aeb", "src_pitch", "nav", "keep", "ego_rect")


def video_ok(p: Path) -> bool:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                       capture_output=True, text=True)
    return r.returncode == 0 and r.stdout.strip() not in ("", "N/A")


def finished_logs() -> list[Path]:
    """Recordings with a complete frames.mp4 (moov atom written = the run ended normally), newest first."""
    out = []
    for d in sorted((ROOT / "logs").glob("opbridge_*"), reverse=True):
        mp4 = d / "frames.mp4"
        if mp4.exists() and (d / "run.jsonl").exists() and (d / "frames.jsonl").exists() and video_ok(mp4):
            out.append(d)
    return out


def load(d: Path) -> Recording:
    ids = []
    with open(d / "frames.jsonl") as fh:
        for line in fh:
            try:
                ids.append(json.loads(line)["frame"])
            except (ValueError, KeyError):
                break  # the last line may be half-written
    tel = {}
    with open(d / "run.jsonl") as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            tel[r["frame"]] = {k: r.get(k) for k in KEEP}
    hud_pkts = None
    if (d / "hud.jsonl").exists():
        hud_pkts = []
        with open(d / "hud.jsonl") as fh:
            for line in fh:
                try:
                    p = json.loads(line)
                except ValueError:
                    continue
                hud_pkts.append((int(p.get("frame", 0)), p))
        hud_pkts.sort(key=lambda x: x[0])
    try:
        profile = json.loads((d / "args.json").read_text()).get("profile") or "gta-vcam"
    except (OSError, ValueError):
        profile = "gta-vcam"
    return Recording(d, np.asarray(ids, np.int64), tel, hud_pkts, profile)


# ---------------------------------------------------------------- picking segments
@dataclass
class Segment:
    start: float  # video time (s)
    dur: float
    score: float
    v_kph: float
    lat_g: float
    lead_frac: float
    dist_m: float


def per_frame(rec: Recording) -> dict[str, np.ndarray]:
    """Telemetry per frame (missing → previous row)."""
    n = len(rec.frame_ids)
    act, v, lat, lead, bad = (np.zeros(n) for _ in range(5))
    last = None
    for i, fid in enumerate(rec.frame_ids):
        r = rec.tel.get(int(fid), last)
        if r is None:
            continue
        last = r
        ve = float(r.get("v_ego") or 0.0)
        act[i] = 1.0 if r.get("active") else 0.0
        v[i] = ve
        lat[i] = abs(float(r.get("md_curv") or 0.0)) * ve * ve
        lead[i] = 1.0 if r.get("lead") else 0.0
        aeb = r.get("aeb")  # [mode, gap, name, ...]: mode None = only tracking; brake = AEB is braking
        bad[i] = 1.0 if (r.get("rec") or r.get("alert") or (isinstance(aeb, list) and aeb and aeb[0] == "brake")) else 0.0
    return {"active": act, "v": v, "lat": lat, "lead": lead, "bad": bad}


def find_segments(rec: Recording, dur: float, top: int = 5, min_kph: float = 15.0) -> list[Segment]:
    """Windows of dur seconds fully engaged with openpilot and no recovery/alert/AEB; score = speed + curves (lateral acceleration) + a lead car."""
    f = per_frame(rec)
    n, w = len(rec.frame_ids), int(round(dur * FPS))
    if n < w:
        return []
    # where the recording dropped frames (frame id jumps too far) cannot count as a continuous segment
    gap = np.r_[0, np.diff(rec.frame_ids) > 3].astype(float)
    ok = (f["active"] > 0) & (f["bad"] == 0) & (gap == 0)
    cs = lambda a: np.r_[0.0, np.cumsum(a)]  # noqa: E731
    c_ok, c_v, c_lat, c_lead = cs(ok), cs(f["v"]), cs(np.minimum(f["lat"], 3.0)), cs(f["lead"])
    idx = np.arange(0, n - w + 1)
    full = (c_ok[idx + w] - c_ok[idx]) == w
    mv = (c_v[idx + w] - c_v[idx]) / w
    ml = (c_lat[idx + w] - c_lat[idx]) / w
    mlead = (c_lead[idx + w] - c_lead[idx]) / w
    score = np.where(full & (mv * 3.6 >= min_kph),
                     np.minimum(mv / 14.0, 1.0) + 0.6 * np.minimum(ml / 1.2, 1.0) + 0.3 * mlead, -1.0)
    segs: list[Segment] = []
    taken = np.zeros(n, bool)
    for i in np.argsort(-score):
        if score[i] <= 0 or len(segs) >= top:
            break
        if taken[i:i + w].any():
            continue
        taken[max(0, i - w // 2):i + w + w // 2] = True
        segs.append(Segment(i / FPS, dur, float(score[i]), float(mv[i] * 3.6), float(ml[i] / 9.81), float(mlead[i]),
                            float(mv[i] * dur)))
    return segs


def longest_run(rec: Recording) -> tuple[float, float, float]:
    """Longest continuous engaged stretch (no recovery in between): (start s, length s, distance m)."""
    f = per_frame(rec)
    ok = (f["active"] > 0)
    best = (0.0, 0.0, 0.0)
    i, n = 0, len(ok)
    while i < n:
        if not ok[i]:
            i += 1
            continue
        j = i
        while j < n and ok[j]:
            j += 1
        L = (j - i) / FPS
        if L > best[1]:
            best = (i / FPS, L, float(f["v"][i:j].sum() / FPS))
        i = j
    return best


# ---------------------------------------------------------------- drawing
class Overlay:
    def __init__(self, rec: Recording) -> None:
        self.rec = rec
        self.approx = rec.hud is None
        if rec.hud:
            self.hud_frames = np.array([f for f, _ in rec.hud])
        else:
            from opbridge import profiles

            prof = profiles.get(rec.profile)
            ch = prof.chase()
            vc = prof.vcam
            self.geo = {"chase": {"hfov": ch.hfov_deg, "h": ch.height_m, "x": ch.x_m},
                        "vcam": {"x": vc.x_m if vc else ch.x_m, "h": vc.height_m if vc else ch.height_m},
                        "r2c": round(prof.ego_front_m - prof.cam_x_m(), 2), "pitch": ch.pitch_deg}

    def packet(self, fid: int) -> dict | None:
        if self.rec.hud:
            k = int(np.searchsorted(self.hud_frames, fid, side="right")) - 1
            if k < 0 or fid - self.hud_frames[k] > 10:  # no new packet within 0.5 s = HUD was not being sent then
                return None
            return self.rec.hud[k][1]
        r = self.rec.tel.get(fid)
        if r is None:
            return None
        return self._synth(r)

    def _synth(self, r: dict) -> dict:
        """Older recordings: rebuild the HUD packet from run.jsonl. Path = arc of the planned curvature; lane lines = the left/right lane-line lateral distances extended along the same arc."""
        v = float(r.get("v_ego") or 0.0)
        curv = float(r.get("md_curv") or r.get("curv") or 0.0)
        # the planned curvature only covers the next second or two: extrapolating too far draws off the road in curves. Draw only about 3.5 seconds of distance
        xmax = float(np.clip(v * 3.5, 12.0, 45.0))
        xs = np.linspace(0.0, xmax, 17)
        bend = -0.5 * curv * xs * xs  # curvature positive left; device frame y positive right
        path = [xs.round(2).tolist(), bend.round(2).tolist(), [0.0] * len(xs)]
        lanes, probs = [], []
        ll, lz, lp = r.get("ll"), r.get("lz"), r.get("lane_probs") or []
        if ll and lz and len(lp) == 4:
            xl = np.linspace(0.0, xmax, 17)
            bl = -0.5 * curv * xl * xl
            for k, (y0, z0) in enumerate(zip(ll, lz)):
                lanes.append([xl.round(2).tolist(), (y0 + bl).round(2).tolist(), [round(float(z0), 2)] * len(xl)])
                probs.append(float(lp[1 + k]))
        lead = r.get("lead")
        pkt = dict(self.geo)
        pkt.update({
            "state": "engaged" if r.get("active") else ("ready" if r.get("engageable") else "not_ready"),
            "v_kph": v * 3.6, "set_kph": float(r.get("v_cruise") or 0.0),
            "lead": [float(lead[0]), float(lead[1])] if isinstance(lead, list) and len(lead) >= 2 else None,
            "path": path, "lanes": lanes, "lane_probs": probs, "rec": r.get("rec") or "",
            "alert": r.get("alert") or "", "guard": r.get("guard") or "",
            "pitch": float(r.get("src_pitch") or self.geo["pitch"]), "ego_rect": r.get("ego_rect"),
        })
        return pkt


def caption(img: np.ndarray, text: str) -> None:
    h, w = img.shape[:2]
    s = w / 1280.0
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * s, 1)
    x, y = w - tw - int(16 * s), h - int(14 * s)
    ov = img.copy()
    cv2.rectangle(ov, (x - int(8 * s), y - th - int(8 * s)), (w - int(8 * s), y + int(8 * s)), (0, 0, 0), -1)
    cv2.addWeighted(ov, 0.45, img, 0.55, 0, img)
    hud._text(img, text, (x, y), 0.5 * s, (235, 235, 235), 1)


def hud_frames(rec: Recording, start: float, dur: float, debug: bool = False):
    """Recording [start, start + dur) → 1920×1080 BGR frames (with openpilot's HUD drawn): yield (frame index, frame)."""
    i0, n = int(round(start * FPS)), int(round(dur * FPS))
    n = min(n, len(rec.frame_ids) - i0)
    if n <= 0:
        raise SystemExit(f"[clip] {start:.1f} s is past the end of {rec.dir.name}")
    ov = Overlay(rec)
    if ov.approx:
        print("[clip] no hud.jsonl in this recording: overlay rebuilt from run.jsonl (approximate)")
    dec = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", f"{i0 / FPS:.3f}", "-i", str(rec.dir / "frames.mp4"),
                            "-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    fsz = SRC_W * SRC_H * 3
    try:
        for k in range(n):
            buf = dec.stdout.read(fsz)
            if len(buf) < fsz:
                break
            img = np.frombuffer(buf, np.uint8).reshape(SRC_H, SRC_W, 3).copy()
            pkt = ov.packet(int(rec.frame_ids[i0 + k]))
            if pkt is not None:
                hud.draw(img, pkt, debug=debug)
            yield k, img
    finally:
        dec.stdout.close()
        dec.wait()


def encode(frames, out: Path, size: tuple[int, int], crf: int, max_mb: float | None, fps: float = FPS) -> Path:
    """BGR frames (size = size) → silent H.264 MP4. Saves a high-quality intermediate first; if over max_mb, re-encodes only the intermediate, crf +3 each time."""
    w, h = size
    out.parent.mkdir(parents=True, exist_ok=True)
    master = out.with_name(f".{out.stem}.master.mp4")  # same folder (external drive), not the system disk
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                            "-r", f"{fps:g}", "-i", "-", "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "12",
                            "-pix_fmt", "yuv420p", str(master)], stdin=subprocess.PIPE)
    done = 0
    for img in frames:
        enc.stdin.write(img.tobytes())
        done += 1
        if done % 200 == 0:
            print(f"[clip] {done} frames", flush=True)
    enc.stdin.close()
    if enc.wait() != 0 or done == 0:
        raise SystemExit("[clip] could not decode/encode any frames")
    while True:
        r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(master), "-an", "-c:v", "libx264", "-preset", "slow",
                            "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)])
        if r.returncode != 0:
            raise SystemExit("[clip] ffmpeg encode failed")
        mb = out.stat().st_size / 1e6
        if max_mb is None or mb <= max_mb or crf >= 40:
            break
        crf += 3
        print(f"[clip] {mb:.1f} MB > {max_mb:g} MB: re-encoding at crf {crf}")
    master.unlink(missing_ok=True)
    print(f"[clip] {out}  ({done / fps:.1f} s, {w}x{h}, {out.stat().st_size / 1e6:.1f} MB, crf {crf})")
    return out


def render(rec: Recording, start: float, dur: float, out: Path, width: int, crf: int, cap: str | None,
           debug: bool, max_mb: float | None, poster: bool) -> Path:
    height = int(round(width * SRC_H / SRC_W / 2)) * 2
    n = int(round(dur * FPS))
    poster_path = out.with_suffix(".poster.jpg")
    approx = rec.hud is None

    def frames():
        for k, img in hud_frames(rec, start, dur, debug):
            img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
            if cap:
                caption(img, cap + ("  |  approx. overlay" if approx and debug else ""))
            if poster and k == n // 2:
                out.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(poster_path), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            yield img

    encode(frames(), out, (width, height), crf, max_mb)
    if poster:
        print(f"[clip] poster: {poster_path}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Cut a demo clip with openpilot's overlay from an opbridge recording.")
    ap.add_argument("--log", type=Path, help="logs/opbridge_* folder (default: newest finished recording)")
    ap.add_argument("--find", action="store_true", help="list the best engaged stretches and exit")
    ap.add_argument("--all", action="store_true", help="with --find: scan every finished recording")
    ap.add_argument("--best", type=float, metavar="SEC", help="render the best stretch of this length")
    ap.add_argument("--longest", action="store_true",
                    help="render the longest continuous engaged run, unedited (no size limit)")
    ap.add_argument("--start", type=float, help="start time in the recording (s)")
    ap.add_argument("--dur", type=float, default=15.0, help="clip length (s)")
    ap.add_argument("--width", type=int, default=1280, help="output width (16:9)")
    ap.add_argument("--crf", type=int, default=23, help="x264 quality (lower = better, bigger)")
    ap.add_argument("--max-mb", type=float, default=README_LIMIT_MB * 0.95,
                    help="re-encode smaller until under this size (0 = no limit)")
    ap.add_argument("--caption", default=CAPTION, help="bottom-right caption ('' = none)")
    ap.add_argument("--debug", action="store_true", help="keep detection boxes and the calibration footer")
    ap.add_argument("--no-poster", dest="poster", action="store_false", help="skip the poster JPEG")
    ap.add_argument("--out", type=Path, help="output file (default: media/clips/<recording>_<start>s.mp4)")
    a = ap.parse_args()

    if a.log is not None:
        logs = [a.log.resolve()]
        if not video_ok(logs[0] / "frames.mp4"):
            raise SystemExit(f"[clip] {logs[0] / 'frames.mp4'} is incomplete (recording still running or crashed)")
    else:
        logs = finished_logs()
        if not logs:
            raise SystemExit("[clip] no finished recordings in logs/ (run assist with --record)")
        if not a.all:
            logs = logs[:1]

    if a.find:
        dur = a.best or a.dur
        for d in logs:
            rec = load(d)
            s0, L, dist = longest_run(rec)
            print(f"{d.name}: {len(rec.frame_ids) / FPS / 60:.1f} min recorded, longest engaged run "
                  f"{L / 60:.1f} min / {dist / 1000:.2f} km at {s0:.0f} s{'' if rec.hud else '  (no hud.jsonl)'}")
            for s in find_segments(rec, dur):
                print(f"   --start {s.start:7.1f}  score {s.score:.2f}  {s.v_kph:4.0f} km/h  "
                      f"lat {s.lat_g:.2f} g  lead {s.lead_frac * 100:3.0f}%  {s.dist_m:4.0f} m")
        return

    rec = load(logs[0]) if len(logs) == 1 else None
    if a.longest:
        best = None
        for d in logs:
            r = load(d)
            s0, L, dist = longest_run(r)
            if best is None or dist > best[3]:
                best = (r, s0, L, dist)
        if best is None or best[2] <= 0:
            raise SystemExit("[clip] no engaged stretch found")
        rec, s0, L, dist = best
        start = max(0.0, s0 - 3.0)  # keep 3 seconds on each side: shows the Create double-press taking over and handing back
        dur = min(L + 6.0, len(rec.frame_ids) / FPS - start)
        a.max_mb = 0
        print(f"[clip] longest engaged run: {rec.dir.name} at {s0:.0f} s, {L / 60:.1f} min, {dist / 1000:.2f} km")
    elif a.best:
        best = None
        for d in logs:
            r = load(d)
            segs = find_segments(r, a.best, top=1)
            if segs and (best is None or segs[0].score > best[1].score):
                best = (r, segs[0])
        if best is None:
            raise SystemExit(f"[clip] no {a.best:g} s stretch with openpilot engaged the whole time")
        rec, seg = best
        start, dur = seg.start, a.best
        print(f"[clip] best {a.best:g} s: {rec.dir.name} at {start:.1f} s ({seg.v_kph:.0f} km/h, score {seg.score:.2f})")
    else:
        if a.start is None:
            raise SystemExit("[clip] give --start (see --find), --best SEC or --longest")
        start, dur = a.start, a.dur
    out = a.out or OUT_DIR / f"{rec.dir.name.removeprefix('opbridge_')}_{start:.0f}s_{dur:.0f}s.mp4"
    render(rec, start, dur, out, a.width, a.crf, a.caption or None, a.debug, a.max_mb or None, a.poster)


if __name__ == "__main__":
    main()
