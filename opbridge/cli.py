"""Command-line arguments for opbridge/run.py (all defined here; each
can also be set in the [run] section of configs/opbridge*.toml)."""

from __future__ import annotations

import argparse
from opbridge.engage import BUTTONS as ARM_BUTTONS

# measured 2026-12-19 from 7 drives with the in-game setting at 4: the car reacts from stick 0.240 on, then linearly
# (0.25 gave every small command an extra ~1.5% steering effect)
GAME_DEADZONE = 0.24


def game_deadzone(arg: float | None, sim: bool) -> float:
    """--game-deadzone, or the default for the profile: the simulator's stick has no deadzone. Compensating one it
    does not have turns every small steering command into a large one (2026-12-01: the simulator test left the road
    at 16 km/h)."""
    if arg is not None:
        return arg
    return 0.0 if sim else GAME_DEADZONE


def build_parser(doc: str | None = None) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--live", action="store_true", help="rpbridge shared memory")
    src.add_argument("--replay", type=str, help="logs/drive_* directory with frames.mkv")
    ap.add_argument("--start-s", type=float, default=0.0, help="replay start offset (s)")
    ap.add_argument("--drive", action="store_true", help="closed loop: send pad commands to rpbridge")
    ap.add_argument("--bike", action="store_true",
                    help="the player rides a motorcycle/bicycle: YOLO often misses the bike behind the rider, so "
                         "'on foot' needs 15 s of evidence and no ego-car box is needed to count as back on the bike")
    ap.add_argument("--no-engage", dest="engage", action="store_false", help="never engage openpilot")
    ap.add_argument("--engage-delay-s", type=float, default=3.0)
    ap.add_argument("--cruise-kph", type=float, default=None, help="set openpilot cruise speed after engaging")
    ap.add_argument("--profile", default=None,
                    help="opbridge profile (opbridge/profiles.py); default = the one openpilot was launched with")
    ap.add_argument("--pitch-deg", type=float, default=None, help="camera pitch for IMU frames (default: from the profile)")
    ap.add_argument("--ego-boxes", choices=["profile", "gta", "sim"], default="profile",
                    help="virtual camera: ego-car occlusion model (gta = pickup-sized, conservative)")
    ap.add_argument("--arm", choices=["auto", "gesture"], default="auto",
                    help="auto: engage on start; gesture: stand by until the driver double-presses the arm button")
    ap.add_argument("--arm-button", choices=sorted(ARM_BUTTONS), default="create",
                    help="controller button for the engage gesture (create is intercepted by rpbridge: no game effect)")
    ap.add_argument("--lead-veto", choices=["on", "off"], default="off",
                    help="drop openpilot vision leads that YOLO does not confirm (virtual-camera seam artifacts); off: in "
                         "recorded drives with a low car every lead it dropped was a real obstacle")
    ap.add_argument("--turn-assist", choices=["on", "off"], default="on",
                    help="read the game's GPS turn instruction, slow down and use the blinker so openpilot turns")
    ap.add_argument("--speed-calib", choices=["on", "off"], default="on",
                    help="learn the flow speed scale from the GPS route distance on the minimap (needs tesseract)")
    ap.add_argument("--route-speed-guard", choices=["on", "off"], default="on",
                    help="when the GPS route distance shrinks much faster than the estimated speed (unlit roads at night: "
                         "only our own headlight pool is visible), release the throttle and raise the speed estimate; "
                         "needs --speed-calib on and a GPS route")
    ap.add_argument("--speed-gains", type=float, nargs=3, metavar=("KP", "KI", "BAND"), default=None,
                    help="SpeedTracker gains override (A/B tests)")
    ap.add_argument("--aeb", choices=["on", "off"], default="on",
                    help="vehicle/pedestrian emergency braking from YOLO on the chase camera (the car's own AEB)")
    ap.add_argument("--ego-mask", choices=["auto", "boxes"], default="auto",
                    help="virtual camera: measure the ego car in the chase view with YOLO while driving (auto) "
                         "or always use the 3D boxes")
    ap.add_argument("--ego-rect", type=float, nargs=4, default=None, metavar=("X0", "Y0", "X1", "Y1"),
                    help="virtual camera: fixed normalized ego-car rect in the chase view (skips the YOLO measurement)")
    ap.add_argument("--no-temporal", action="store_true", help="virtual camera: fill the occluded road with gray only")
    ap.add_argument("--vcam-height", type=float, default=None, help="virtual camera height above the road (default: profile)")
    ap.add_argument("--vcam-y", type=float, default=None,
                    help="virtual camera sideways position, metres left of the car's centre line (default: profile, 0). "
                         "openpilot keeps the camera ~0.17 m left of its lane-line middle (2026-12-25 census); a positive "
                         "value moves the car that much to the right")
    ap.add_argument("--src-pitch", type=float, default=None,
                    help="virtual camera: starting chase-cam pitch (deg; default: config). Autopitch still corrects it")
    ap.add_argument("--no-vcam-autopitch", dest="vcam_autopitch", action="store_false",
                    help="virtual camera: keep the configured chase-cam pitch (no online correction from odometry)")
    ap.add_argument("--mask", type=float, nargs=4, default=None, metavar=("X0", "Y0", "X1", "Y1"),
                    help="normalized source rect to gray out (e.g. ego roof 0.36 0.48 0.64 0.58)")
    ap.add_argument("--duration-s", type=float, default=0.0)
    ap.add_argument("--start-from-map", action="store_true",
                    help="the game is paused on its map: let openpilot start up first, then close the map and drive")
    ap.add_argument("--exit-on-foot-s", type=float, default=0.0,
                    help="end the run after the player has been on foot this long (autonomous testing; exit code 3)")
    ap.add_argument("--exit-on-wanted-s", type=float, default=0.0,
                    help="end the run after the HUD has shown a wanted level this long (autonomous testing; exit code 5)")
    ap.add_argument("--throttle-max", type=float, default=0.5, help="R2 cap (GTA throttle is strong)")
    ap.add_argument("--lat-min-speed", type=float, default=2.0,
                    help="full steering from this speed (m/s) on, less below it, none at standstill. 6 until 2026-12-19: openpilot "
                         "could not steer at all below 14 km/h")
    ap.add_argument("--game-deadzone", type=float, default=None,
                    help="the game's left-stick deadzone as a fraction of full travel; steering is sent just past it. "
                         f"Default {GAME_DEADZONE} on live profiles (GTA6's default, Settings > Controller > Deadzone "
                         "(left stick) = 4) and 0 on simulator profiles (the simulator has none); "
                         "set 0 if you turned the in-game deadzone off")
    ap.add_argument("--speed-xcheck", choices=["fill", "legacy", "strict", "off"], default="fill",
                    help="how openpilot's camera odometry is used next to the optical-flow speed: fill = only while the "
                         "flow has no reading, following the odometry's relative change; legacy = replace the flow when "
                         "they disagree; strict = legacy, but only if the odometry is steady; off = flow only. "
                         "The odometry can read several times the true speed in GTA")
    ap.add_argument("--speed-predict", choices=["on", "off"], default="off",
                    help="experimental: add the speed change our own throttle/brake should have caused but the camera "
                         "has not seen yet (about 1.3 s). Off by default: with one fixed car model it made the surge "
                         "worse on a live drive (2026-11-30)")
    ap.add_argument("--speed-lead-s", type=float, default=0.0,
                    help="older, weaker alternative to --speed-predict: extrapolate the measured speed (v + a*t); "
                         "only used with --speed-predict off (0 = off)")
    ap.add_argument("--cones", choices=["on", "off"], default="on",
                    help="treat orange traffic cones/barrels/barricades (colour, daylight) as AEB obstacles")
    ap.add_argument("--auto-exposure", type=float, default=None, metavar="Y",
                    help="brighten the virtual camera (gamma on luma) so the road below the horizon averages Y "
                         "(0-255); for night driving. Default: off")
    ap.add_argument("--path-check", choices=["act", "log", "off"], default="log",
                    help="minimap look-ahead: when openpilot's path runs onto terrain a few metres ahead, 'act' disengages "
                         "and brakes, 'log' only prints it (default: the minimap's roads are too imprecise at night)")
    ap.add_argument("--steer-boost", type=float, default=1.0,
                    help="multiply openpilot's curvature before mapping it to the stick (the game car under-turns)")
    ap.add_argument("--steer-slew", type=float, default=3.0,
                    help="max stick change per second while openpilot steers (full travel = 1)")
    ap.add_argument("--style", choices=["normal", "aggressive"], default="normal",
                    help="driving style: aggressive adds configs/style_aggressive.toml (sharper, faster steering, "
                         "higher speeds) under your own --settings files")
    ap.add_argument("--no-recovery", dest="recovery", action="store_false", help="disable stuck recovery (R3 reverse)")
    ap.add_argument("--no-pace-check", dest="pace_check", action="store_false",
                    help="do not stop when openpilot gets fewer than 13 pictures a second (another program uses the computer)")
    ap.add_argument("--record", nargs="?", const="all", default="off", choices=["off", "all", "drive", "turns"],
                    help="save the frames sent to openpilot (frames.mp4 + frames.jsonl + hud.jsonl) for replay A/B "
                         "and tools/make_clip.py; 'drive' = only while openpilot is engaged or the car is moving, "
                         "'turns' = only while a GPS turn / route following is active")
    ap.add_argument("--engage-gate", choices=["on", "off"], default="on",
                    help="only engage when the model sees a lane aligned with the car (and the minimap route, if any)")
    ap.add_argument("--gate-lane-deg", type=float, default=25.0)
    ap.add_argument("--gate-route-deg", type=float, default=35.0)
    ap.add_argument("--shm", default=None, help="frame shared memory name (default rpbridge /rpb_frames; opgta6.sim --shm)")
    ap.add_argument("--cmd-port", type=int, default=None, help="pad command UDP port (default rpbridge 47001)")
    ap.add_argument("--gt-port", type=int, default=None, help="opgta6.sim ground-truth UDP port -> gt.jsonl")
    ap.add_argument("--config", action="append", default=None,
                    help="opgta6 config files (repeatable); default: the profile's configs")
    ap.add_argument("--lost-lane-s", type=float, default=2.5,
                    help="no lane or road edge for this long while moving -> --lost-lane-action (0 = off)")
    # 2026-11-20: in tight bends the camera lag skews the model's lane angle. 2026-12-20: below about 6° the arrow is
    # mostly wrong, so only a quarter of it is used there (navinstr.camera_turn)
    ap.add_argument("--vcam-yaw", choices=["on", "off"], default="on",
                    help="virtual camera: turn the view to the car heading (minimap arrow) instead of the chase cam's")
    # 2026-11-20 recording A/B (tools/vcam_ab.py, 1200 frames on a queueing stretch): lead detection 0.70 → 0.97, false
    # leads 0.22 → 0.28, model lead distance ≈ 0.76 of the YOLO estimate
    # (more conservative following); lane metrics on empty roads unchanged
    ap.add_argument("--lat-gain-adapt", choices=["on", "off"], default="on",
                    help="learn this vehicle's steering gain per speed band while openpilot steers (actual / requested curvature)")
    ap.add_argument("--lat-turn-bias", choices=["on", "off"], default="on",
                    help="correct a constant steering error to one side while openpilot steers (car pulls left or right)")
    ap.add_argument("--vcam-bb", choices=["on", "off"], default="on",
                    help="virtual camera: draw YOLO-detected vehicles as upright planes instead of flattening them")
    ap.add_argument("--lost-lane-action", choices=["limit", "disengage"], default="limit",
                    help="limit: keep following the model path at --unmarked-kph (like openpilot itself); "
                         "disengage: hand back (old behaviour; GPS route following takes over if a route is set)")
    ap.add_argument("--unmarked-kph", type=float, default=25.0, help="speed cap on roads without lane markings")
    ap.add_argument("--wrong-way", choices=["on", "off"], default="on",
                    help="yellow line on our right = oncoming lane -> take over and move back right; no left lane "
                         "changes across a yellow line")
    ap.add_argument("--gate-lane-prob", type=float, default=0.10,
                    help="min model lane-line probability to count as a lane (chase view at standstill: ~0.1-0.15)")
    ap.add_argument("--settings", action="append", default=[], metavar="FILE",
                    help="extra settings TOML on top of configs/opbridge.toml and configs/opbridge.local.toml "
                         "(one file per A/B variant)")
    ap.add_argument("--set", dest="set_", action="append", default=[], metavar="SECTION.KEY=VALUE",
                    help="override one setting, e.g. --set recovery.reverse_s=4 (repeatable; list them all with "
                         "'python -m opbridge.settings template')")
    return ap
