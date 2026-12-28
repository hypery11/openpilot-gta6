"""Environment health check: run it once before driving tonight.

  uv run python tools/doctor.py            # Remote Play variant
  uv run python tools/doctor.py --camera   # also check what the camera variant needs
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OK, WARN, FAIL = "\033[32m✔\033[0m", "\033[33m!\033[0m", "\033[31m✘\033[0m"


def line(mark: str, msg: str, hint: str = "") -> None:
    print(f" {mark} {msg}" + (f"\n     → {hint}" if hint else ""))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--show-private", action="store_true", help="show the console nickname and address (hidden by default so the report is safe to paste)")
    ap.add_argument("--camera", action="store_true")
    args = ap.parse_args()
    bad = 0

    print("System")
    line(OK if platform.machine() == "arm64" else FAIL, f"{platform.mac_ver()[0]} {platform.machine()}")

    print("rpbridge")
    # same order as scripts/rpbridge_bin.sh: $RPBRIDGE → bridge/build (same folder) → third_party/rpbridge/build (downloaded)
    cands = [Path(p) for p in (os.environ.get("RPBRIDGE"),) if p] + [
        ROOT / "bridge" / "build" / "rpbridge", ROOT / "third_party" / "rpbridge" / "build" / "rpbridge"]
    rp = next((c for c in cands if c.exists()), cands[-1])
    if rp.exists():
        line(OK, str(rp.relative_to(ROOT)) if ROOT in rp.parents else str(rp))
    else:
        bad += 1
        build = "bash scripts/build_bridge.sh" if (ROOT / "bridge").is_dir() else "bash scripts/get_rpbridge.sh"
        line(FAIL, "rpbridge is not built", build)
    reg = Path("~/.config/rpbridge/ps5_registration.json").expanduser()  # rpbridge's default path
    host = None
    if reg.exists():
        try:
            d = json.loads(reg.read_text())
            host = d.get("host") or d.get("host_addr") or d.get("ip")
            nick = d.get("nickname") or d.get("server_nickname") or "?"
            line(OK, f"PS5 registered ({nick} @ {host})" if args.show_private else "PS5 registered (nickname and address hidden; --show-private shows them)")
        except Exception as e:  # noqa: BLE001
            line(WARN, f"could not read the registration file: {e}")
    else:
        bad += 1
        line(FAIL, "PS5 not registered yet", "README section 2: rpbridge register --host … --psn-account-id … --pin …")
    if rp.exists():
        try:
            out = subprocess.run([str(rp), "discover", "--timeout", "2"], capture_output=True, text=True, timeout=10)
            txt = (out.stdout + out.stderr).strip()
            found = [ln for ln in txt.splitlines() if "PS5" in ln or "PS4" in ln]
            if found:
                for ln in found[:3]:
                    line(OK, f"discover: {ln.strip()}" if args.show_private else "discover: found a PS5 on the local network (details hidden; --show-private)")
            else:
                line(WARN, "no PS5 found on the local network", "the PS5 must be on or in standby (with network wake allowed) and on the same subnet as the Mac")
        except Exception as e:  # noqa: BLE001
            line(WARN, f"discover failed: {e}")

    print("Models")
    op = ROOT / "models" / "openpilot" / "driving_supercombo.onnx"
    line(OK if op.exists() else WARN, f"openpilot model {'OK' if op.exists() else 'missing'}",
         "" if op.exists() else "uv run python tools/fetch_openpilot_model.py")
    yolo = sorted((ROOT / "models" / "yolo").glob("*.mlpackage"))
    line(OK if yolo else FAIL, f"YOLO Core ML{': ' + yolo[0].name if yolo else ' missing: openpilot will not engage (no emergency braking)'}",
         "" if yolo else "uv run python tools/export_yolo_coreml.py (or copy models/yolo/ from another Mac)")

    print("Settings")
    for p, hint in (
        ("configs/local.toml", "create it per README section 4 (latency, camera parameters, speed scale)"),
        ("configs/minimap.json", "uv run python tools/minimap_tune.py --shm rpb_frames"),
        ("configs/gains.json", "uv run python tools/sysid.py record / fit"),
    ):
        ok = (ROOT / p).exists()
        line(OK if ok else WARN, f"{p} {'OK' if ok else 'not created yet (defaults will be used)'}", "" if ok else hint)

    if args.camera:
        print("Camera variant")
        try:
            from opgta6.sources.camera import camera_authorization_status, list_cameras

            cams = list_cameras()
            line(OK if cams else FAIL, "cameras: " + (", ".join(c.name for c in cams) if cams else "none"))
            st = camera_authorization_status()
            line(OK if str(st).lower().endswith("authorized") else WARN, f"camera permission: {st}",
                 "System Settings → Privacy & Security → Camera → allow your terminal app")
        except Exception as e:  # noqa: BLE001
            line(WARN, f"camera check failed: {e}")
        sc = ROOT / "configs" / "screen_calib.json"
        line(OK if sc.exists() else WARN, f"screen calibration {'OK' if sc.exists() else 'not created yet'}",
             "" if sc.exists() else "uv run python tools/camera_preview.py --device FaceTime --layout side, then press s once locked")

    print()
    print("Ready to drive." if bad == 0 else f"{bad} required item(s) still missing.")


if __name__ == "__main__":
    main()
