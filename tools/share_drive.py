#!/usr/bin/env python3
"""Turn one drive into things you can post: a 16:9 clip, a 9:16 clip for phones, a stats card and a ready post.

Everything is made from your own recording (logs/opbridge_*/ with --record) and stays on your Mac in
media/share/<run>/. Nothing is uploaded, and nothing here belongs in git: game footage stays on your own channels.

  uv run python tools/share_drive.py                          # newest finished recording, its best 20 s
  uv run python tools/share_drive.py --log logs/opbridge_X --start 312 --dur 20
  uv run python tools/share_drive.py --only card              # just the stats card (fast)

What you get:
  <run>_16x9.mp4    1280x720, under 9.5 MB: fits a README, an issue, X, Discord
  <run>_9x16.mp4    1080x1920 for Shorts, Reels and TikTok: the drive in the middle, live speed and distance below
  <run>_card.png    1200x630 stats card (link previews use this size)
  <run>_post.txt    post text in English and Chinese, with the link and a short disclaimer
  <run>_report.md   a filled-in Drive Report: paste it into a new issue to put your run on the board

The watermark, link and hashtags come from configs/share.toml (or --watermark / --url). Clips have no sound, so no
radio music: that is what most often gets gameplay videos claimed.
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import make_clip as mc  # noqa: E402

OUT_DIR = ROOT / "media" / "share"
CONFIG = ROOT / "configs" / "share.toml"
WIDE = (1280, 720)
TALL = (1080, 1920)
CARD = (1200, 630)
ACCENT = (52, 211, 153)  # RGB: openpilot-ish green
TEXT = (245, 245, 245)
MUTED = (165, 170, 178)


# ---------------------------------------------------------------- config, fonts
@dataclass
class ShareConfig:
    watermark: str = ""
    url: str = ""
    title: str = "openpilot is driving"
    subtitle: str = "stock console · video only · single-player"
    hashtags: tuple[str, ...] = ("openpilot", "selfdriving", "opensource")


def load_config(path: Path = CONFIG) -> ShareConfig:
    cfg = ShareConfig()
    if path.exists():
        data = tomllib.loads(path.read_text()).get("share", {})
        for k, v in data.items():
            if not hasattr(cfg, k):
                raise SystemExit(f"[share] unknown key share.{k} in {path}")
            setattr(cfg, k, tuple(v) if isinstance(v, list) else v)
    return cfg


def font(size: int, weight: str = "Regular") -> ImageFont.FreeTypeFont:
    """macOS system font (SF, variable weight); falls back to Helvetica Neue → Pillow's built-in font."""
    try:
        f = ImageFont.truetype("/System/Library/Fonts/SFNS.ttf", size)
        f.set_variation_by_name(weight)
        return f
    except (OSError, ValueError):
        pass
    try:
        return ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", size, index=1 if weight != "Regular" else 0)
    except OSError:
        return ImageFont.load_default(size)


# ---------------------------------------------------------------- this drive's numbers
@dataclass
class DriveStats:
    minutes: float
    km: float
    engaged_km: float
    engaged_pct: float  # by distance
    longest_min: float
    longest_km: float
    recoveries: int
    top_kph: float
    disengagements: int


def drive_stats(d: Path) -> DriveStats:
    rows = []
    for ln in (d / "run.jsonl").read_text().splitlines():
        try:
            rows.append(json.loads(ln))
        except ValueError:
            continue
    rows = [r for r in rows if r.get("t") is not None]
    if len(rows) < 2:
        return DriveStats(0, 0, 0, 0, 0, 0, 0, 0, 0)
    km = ekm = top = 0.0
    run_t = run_m = best_t = best_m = 0.0
    dis = 0
    for a, b in zip(rows, rows[1:]):
        dt = min(0.5, max(0.0, b["t"] - a["t"]))
        v = max(0.0, float(b.get("v_ego") or 0.0))
        km += v * dt
        if b.get("active"):
            ekm += v * dt
            top = max(top, v * 3.6)
            run_t += dt
            run_m += v * dt
            if run_m > best_m:
                best_t, best_m = run_t, run_m
        else:
            if a.get("active"):
                dis += 1
            run_t = run_m = 0.0
    rec = max(int(r.get("rec_count") or 0) for r in rows)
    return DriveStats((rows[-1]["t"] - rows[0]["t"]) / 60.0, km / 1000.0, ekm / 1000.0,
                      100.0 * ekm / km if km > 1 else 0.0, best_t / 60.0, best_m / 1000.0, rec, top, dis)


# ---------------------------------------------------------------- drawing text
def _rgba_layer(size: tuple[int, int]) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    im = Image.new("RGBA", size, (0, 0, 0, 0))
    return im, ImageDraw.Draw(im)


def _blend(bgr: np.ndarray, layer: Image.Image) -> np.ndarray:
    """Composite an RGBA layer onto a BGR frame."""
    a = np.asarray(layer, dtype=np.float32)
    alpha = a[..., 3:4] / 255.0
    rgb = a[..., :3][..., ::-1]
    return (bgr.astype(np.float32) * (1 - alpha) + rgb * alpha).astype(np.uint8)


def pill(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, f, pad: int = 12, fill=(0, 0, 0, 150)) -> int:
    x, y = xy
    l, t, r, b = draw.textbbox((x + pad, y + pad // 2), text, font=f)
    draw.rounded_rectangle((x, y, r + pad, b + pad // 2 + 4), radius=(b - t + pad) // 2, fill=fill)
    draw.text((x + pad, y + pad // 2), text, font=f, fill=TEXT)
    return r + pad


def wide_layer(cfg: ShareConfig) -> Image.Image:
    im, d = _rgba_layer(WIDE)
    f = font(22, "Semibold")
    if cfg.watermark:
        # bottom right: the game's minimap sits bottom left
        tw = d.textlength(cfg.watermark, font=f)
        pill(d, (int(WIDE[0] - 20 - tw - 24), WIDE[1] - 58), cfg.watermark, f)
    return im


def tall_static(cfg: ShareConfig, stats: DriveStats) -> np.ndarray:
    """The static parts of the portrait frame: background, title, watermark (the video goes in the middle; live numbers are drawn separately)."""
    w, h = TALL
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    top, bot = np.array([18, 20, 24], np.float32), np.array([6, 7, 9], np.float32)
    bg = (top * (1 - y) + bot * y)[:, None, :].repeat(w, axis=1)
    im = Image.fromarray(bg.astype(np.uint8))  # RGB (PIL); converted back to BGR at the end
    d = ImageDraw.Draw(im)
    d.text((64, 300), cfg.title, font=font(76, "Heavy"), fill=TEXT)
    d.text((64, 400), cfg.subtitle, font=font(38, "Medium"), fill=MUTED)
    d.rounded_rectangle((64, 480, 64 + 210, 530), radius=25, fill=ACCENT)
    d.text((88, 486), "REAL TIME", font=font(30, "Bold"), fill=(10, 20, 15))
    d.text((296, 486), "unedited · no mods", font=font(30, "Medium"), fill=MUTED)
    if cfg.watermark:
        f = font(40, "Semibold")
        tw = d.textlength(cfg.watermark, font=f)
        d.text(((w - tw) / 2, h - 190), cfg.watermark, font=f, fill=TEXT)
    if cfg.url and cfg.url not in cfg.watermark:
        f = font(32, "Regular")
        tw = d.textlength(cfg.url, font=f)
        d.text(((w - tw) / 2, h - 130), cfg.url, font=f, fill=MUTED)
    return np.asarray(im)[..., ::-1].copy()


def tall_frame(static: np.ndarray, video: np.ndarray, kph: float, km: float, engaged: bool) -> np.ndarray:
    w, h = TALL
    img = static.copy()
    vh = int(round(w * mc.SRC_H / mc.SRC_W))
    y0 = 600
    img[y0:y0 + vh] = cv2.resize(video, (w, vh), interpolation=cv2.INTER_AREA)
    layer, d = _rgba_layer((w, 420))
    big, small = font(110, "Heavy"), font(34, "Medium")
    cols = [(f"{kph:.0f}", "km/h"), (f"{km:.2f}", "km driven"), ("ON" if engaged else "OFF", "openpilot")]
    for i, (val, lab) in enumerate(cols):
        x = 64 + i * 330
        d.text((x, 40), val, font=big, fill=ACCENT if (i == 2 and engaged) else TEXT)
        d.text((x + 4, 175), lab, font=small, fill=MUTED)
    band = img[y0 + vh + 40:y0 + vh + 40 + 420]
    img[y0 + vh + 40:y0 + vh + 40 + 420] = _blend(band, layer.crop((0, 0, w, band.shape[0])))
    return img


def card(cfg: ShareConfig, stats: DriveStats, poster: np.ndarray | None) -> Image.Image:
    w, h = CARD
    if poster is not None:
        # crop off the HUD status bar at the top (it would overlap the title), then pad to the card aspect ratio
        crop = poster[int(poster.shape[0] * 0.12):]
        bg = cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA)
        im = Image.fromarray(cv2.cvtColor(bg, cv2.COLOR_BGR2RGB))
    else:
        im = Image.new("RGB", (w, h), (14, 16, 19))
    shade, d0 = _rgba_layer((w, h))
    for x in range(w):  # dark on the left, the image visible on the right
        a = int(235 - 170 * min(1.0, x / (w * 0.85)))
        d0.line([(x, 0), (x, h)], fill=(8, 9, 11, a))
    im = Image.alpha_composite(im.convert("RGBA"), shade)
    d = ImageDraw.Draw(im)
    d.text((56, 48), cfg.title, font=font(54, "Heavy"), fill=TEXT)
    d.text((58, 116), cfg.subtitle, font=font(26, "Medium"), fill=MUTED)
    items = [(f"{stats.km:.1f} km", f"driven in {stats.minutes:.0f} min"),
             (f"{stats.engaged_pct:.0f}%", "of the distance by openpilot"),
             (f"{stats.longest_km:.1f} km", f"longest stretch without help ({stats.longest_min:.0f} min)"),
             (f"{stats.recoveries}", "stuck recoveries (reverse, camera on R3)")]
    for i, (val, lab) in enumerate(items):
        y = 190 + i * 88
        d.text((56, y), val, font=font(50, "Bold"), fill=ACCENT if i == 1 else TEXT)
        d.text((300, y + 16), lab, font=font(26, "Regular"), fill=TEXT)
    if cfg.watermark:
        pill(d, (56, h - 66), cfg.watermark, font(24, "Semibold"), fill=(0, 0, 0, 170))
    return im.convert("RGB")


# ---------------------------------------------------------------- text
def post_text(cfg: ShareConfig, stats: DriveStats) -> str:
    tags = " ".join(f"#{t}" for t in cfg.hashtags)
    link = f"\n{cfg.url}" if cfg.url else ""
    return (f"openpilot drove {stats.km:.1f} km on a stock console from the video alone: {stats.engaged_pct:.0f}% of "
            f"the distance, {stats.longest_km:.1f} km in one stretch, {stats.recoveries} stuck recoveries. "
            f"Real time, unedited, single-player.{link}\n{tags}\n\n"
            f"openpilot 只看畫面，在原廠主機上開了 {stats.km:.1f} 公里：{stats.engaged_pct:.0f}% 的路程由它開，"
            f"最長一次連續 {stats.longest_km:.1f} 公里，卡住脫困 {stats.recoveries} 次。即時、未剪接、單機模式。{link}\n\n"
            "Unofficial fan project, not affiliated with the game's publisher, the console maker or comma.ai.\n")


def report_md(d: Path, stats: DriveStats) -> str:
    try:
        args = json.loads((d / "args.json").read_text())
    except (OSError, ValueError):
        args = {}
    return (f"### Drive report: {d.name}\n\n"
            f"| | |\n|---|---|\n"
            f"| Duration | {stats.minutes:.1f} min |\n| Distance | {stats.km:.2f} km |\n"
            f"| Driven by openpilot | {stats.engaged_km:.2f} km ({stats.engaged_pct:.0f}%) |\n"
            f"| Longest stretch without help | {stats.longest_km:.2f} km, {stats.longest_min:.1f} min |\n"
            f"| Disengagements | {stats.disengagements} |\n| Stuck recoveries | {stats.recoveries} |\n"
            f"| Top speed engaged | {stats.top_kph:.0f} km/h |\n"
            f"| Profile | {args.get('profile', '?')} |\n\n"
            "Attach `run.jsonl` and `config.json` from the log folder (telemetry only, no video).\n")


# ---------------------------------------------------------------- main
def pick_segment(rec: mc.Recording, dur: float) -> float:
    for d in (dur, 15.0, 10.0):
        segs = mc.find_segments(rec, d, top=1)
        if segs:
            return segs[0].start
    raise SystemExit("[share] no stretch where openpilot was engaged the whole time; give --start")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", type=Path, help="logs/opbridge_* folder (default: newest finished recording)")
    ap.add_argument("--start", type=float, help="start of the clip in the recording (s); default: the best stretch")
    ap.add_argument("--dur", type=float, default=20.0, help="clip length (s)")
    ap.add_argument("--only", choices=["wide", "tall", "card"], help="make just one thing")
    ap.add_argument("--watermark", help="text in the corner (default: configs/share.toml)")
    ap.add_argument("--url", help="link in the post and on the clips (default: configs/share.toml)")
    ap.add_argument("--out", type=Path, help="output folder (default: media/share/<run>/)")
    a = ap.parse_args()
    cfg = load_config()
    if a.watermark is not None:
        cfg.watermark = a.watermark
    if a.url is not None:
        cfg.url = a.url
    d = a.log.resolve() if a.log else (mc.finished_logs() or [None])[0]
    if d is None:
        raise SystemExit("[share] no finished recording in logs/ (drive with --record drive)")
    stats = drive_stats(d)
    out = a.out or OUT_DIR / d.name.removeprefix("opbridge_")
    out.mkdir(parents=True, exist_ok=True)
    stem = d.name.removeprefix("opbridge_")
    has_video = mc.video_ok(d / "frames.mp4")
    rec = mc.load(d) if has_video else None
    start = a.start if a.start is not None else (pick_segment(rec, a.dur) if rec else 0.0)
    print(f"[share] {d.name}: {stats.km:.2f} km in {stats.minutes:.0f} min, {stats.engaged_pct:.0f}% by openpilot, "
          f"{stats.recoveries} recoveries; clip from {start:.1f} s")

    poster = None
    if rec is not None:
        for _, img in mc.hud_frames(rec, start + a.dur / 2, 1.0 / mc.FPS):  # exactly one frame: ffmpeg exits on its own without a broken pipe
            poster = img
    if a.only in (None, "card"):
        p = out / f"{stem}_card.png"
        card(cfg, stats, poster).save(p, optimize=True)
        print(f"[share] {p}")
    if a.only is None:
        (out / f"{stem}_post.txt").write_text(post_text(cfg, stats))
        (out / f"{stem}_report.md").write_text(report_md(d, stats))
        print(f"[share] {out / (stem + '_post.txt')}\n[share] {out / (stem + '_report.md')}")
    if rec is None:
        if a.only in ("wide", "tall"):
            raise SystemExit(f"[share] {d / 'frames.mp4'} is missing or incomplete: no clips")
        return
    if a.only in (None, "wide"):
        layer = wide_layer(cfg)
        mc.encode((_blend(cv2.resize(img, WIDE, interpolation=cv2.INTER_AREA), layer)
                   for _, img in mc.hud_frames(rec, start, a.dur)),
                  out / f"{stem}_16x9.mp4", WIDE, 23, mc.README_LIMIT_MB * 0.95)
    if a.only in (None, "tall"):
        static = tall_static(cfg, stats)
        f = mc.per_frame(rec)
        i0 = int(round(start * mc.FPS))
        dist0 = float(np.sum(f["v"][:i0]) / mc.FPS / 1000.0)

        def frames():
            km = dist0
            for k, img in mc.hud_frames(rec, start, min(a.dur, 30.0)):
                i = min(i0 + k, len(f["v"]) - 1)
                km += f["v"][i] / mc.FPS / 1000.0
                yield tall_frame(static, img, f["v"][i] * 3.6, km, bool(f["active"][i]))

        mc.encode(frames(), out / f"{stem}_9x16.mp4", TALL, 23, 30.0)


if __name__ == "__main__":
    main()
