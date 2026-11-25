"""環境健康檢查：今晚開車前跑一次。

  uv run python tools/doctor.py            # Remote Play 版
  uv run python tools/doctor.py --camera   # 另外檢查鏡頭版需要的東西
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

    print("系統")
    line(OK if platform.machine() == "arm64" else FAIL, f"{platform.mac_ver()[0]} {platform.machine()}")

    print("rpbridge")
    # 跟 scripts/rpbridge_bin.sh 同樣的順序：$RPBRIDGE → bridge/build（同一個資料夾）→ third_party/rpbridge/build（下載的）
    cands = [Path(p) for p in (os.environ.get("RPBRIDGE"),) if p] + [
        ROOT / "bridge" / "build" / "rpbridge", ROOT / "third_party" / "rpbridge" / "build" / "rpbridge"]
    rp = next((c for c in cands if c.exists()), cands[-1])
    if rp.exists():
        line(OK, str(rp.relative_to(ROOT)) if ROOT in rp.parents else str(rp))
    else:
        bad += 1
        build = "bash scripts/build_bridge.sh" if (ROOT / "bridge").is_dir() else "bash scripts/get_rpbridge.sh"
        line(FAIL, "rpbridge is not built", build)
    reg = Path("~/.config/rpbridge/ps5_registration.json").expanduser()  # rpbridge 的預設路徑
    host = None
    if reg.exists():
        try:
            d = json.loads(reg.read_text())
            host = d.get("host") or d.get("host_addr") or d.get("ip")
            nick = d.get("nickname") or d.get("server_nickname") or "?"
            line(OK, f"PS5 已註冊（{nick} @ {host}）" if args.show_private else "PS5 已註冊（暱稱與位址已隱藏；--show-private 顯示）")
        except Exception as e:  # noqa: BLE001
            line(WARN, f"註冊檔讀取失敗：{e}")
    else:
        bad += 1
        line(FAIL, "PS5 還沒註冊", "README 第 2 節：rpbridge register --host … --psn-account-id … --pin …")
    if rp.exists():
        try:
            out = subprocess.run([str(rp), "discover", "--timeout", "2"], capture_output=True, text=True, timeout=10)
            txt = (out.stdout + out.stderr).strip()
            found = [ln for ln in txt.splitlines() if "PS5" in ln or "PS4" in ln]
            if found:
                for ln in found[:3]:
                    line(OK, f"discover：{ln.strip()}" if args.show_private else "discover：found a PS5 on the local network (details hidden; --show-private)")
            else:
                line(WARN, "區網上找不到 PS5", "PS5 要開機或待機（允許從網路開啟），而且跟 Mac 在同一個網段")
        except Exception as e:  # noqa: BLE001
            line(WARN, f"discover 失敗：{e}")

    print("模型")
    op = ROOT / "models" / "openpilot" / "driving_supercombo.onnx"
    line(OK if op.exists() else WARN, f"openpilot 模型 {'OK' if op.exists() else '缺少'}",
         "" if op.exists() else "uv run python tools/fetch_openpilot_model.py")
    yolo = sorted((ROOT / "models" / "yolo").glob("*.mlpackage"))
    line(OK if yolo else WARN, f"YOLO Core ML {'：' + yolo[0].name if yolo else '缺少'}",
         "" if yolo else "uv run --with ultralytics python tools/export_yolo_coreml.py（或從另一台 Mac 複製 models/yolo/）")

    print("設定")
    for p, hint in (
        ("configs/local.toml", "照 README 第 4 節建立（延遲、鏡頭參數、車速尺度）"),
        ("configs/minimap.json", "uv run python tools/minimap_tune.py --shm rpb_frames"),
        ("configs/gains.json", "uv run python tools/sysid.py record / fit"),
    ):
        ok = (ROOT / p).exists()
        line(OK if ok else WARN, f"{p} {'OK' if ok else '尚未建立（會用預設值）'}", "" if ok else hint)

    if args.camera:
        print("鏡頭版")
        try:
            from opgta6.sources.camera import camera_authorization_status, list_cameras

            cams = list_cameras()
            line(OK if cams else FAIL, "鏡頭：" + (", ".join(c.name for c in cams) if cams else "沒有"))
            st = camera_authorization_status()
            line(OK if str(st).lower().endswith("authorized") else WARN, f"鏡頭權限：{st}",
                 "系統設定 → 隱私權與安全性 → 相機 → 允許你的終端機 App")
        except Exception as e:  # noqa: BLE001
            line(WARN, f"鏡頭檢查失敗：{e}")
        sc = ROOT / "configs" / "screen_calib.json"
        line(OK if sc.exists() else WARN, f"螢幕校正 {'OK' if sc.exists() else '尚未建立'}",
             "" if sc.exists() else "uv run python tools/camera_preview.py --device FaceTime --layout side，鎖定後按 s")

    print()
    print("可以開車了。" if bad == 0 else f"還有 {bad} 個必要項目沒完成。")


if __name__ == "__main__":
    main()
