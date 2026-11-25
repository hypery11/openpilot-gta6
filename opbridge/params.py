#!/usr/bin/env python3
"""寫入 openpilot 參數（在 openpilot 的 venv 裡執行）：條款、啟用開關、openpilot 縱向，以及追尾鏡頭的校正。

照 openpilot/tools/sim 的做法預先寫入一份有效的 CalibrationParams，只是 rpy 換成實測值：
GTA6 追尾鏡頭往下約 9.3°（1080p 畫面地平線在 y ≈ 315、水平視角 70°）。
正負號已驗證：rpyCalib 俯仰 +9.3° → 地平線落在 1208 緩衝的 y = 379.5（= 315 + 64）。
"""

from __future__ import annotations

import argparse
import math

from openpilot.cereal import messaging
from openpilot.common.params import Params
from openpilot.selfdrive.test.helpers import set_params_enabled


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pitch-deg", type=float, default=9.3)
    ap.add_argument("--yaw-deg", type=float, default=0.0)
    args = ap.parse_args()

    set_params_enabled()
    params = Params()
    msg = messaging.new_message("extrinsicsCalibration")
    msg.extrinsicsCalibration.validBlocks = 20
    msg.extrinsicsCalibration.rpyCalib = [0.0, math.radians(args.pitch_deg), math.radians(args.yaw_deg)]
    params.put("CalibrationParams", msg.to_bytes(), block=True)
    params.put_bool("AlphaLongitudinalEnabled", True, block=True)
    params.put_bool("IsMetric", True, block=True)  # 巡航速度按鈕每按 1 km/h
    # excessiveActuation 會寫入持久的離線警示並擋住下次上路；等同在 openpilot UI 上按「確認」。
    # 回放（開環）時錄影裡的車不聽 openpilot 的指令，猛煞就會觸發，所以每次啟動前確認一次並印出來。
    ea = params.get("Offroad_ExcessiveActuation")
    if ea is not None:
        print(f"[params] WARNING: clearing latched Offroad_ExcessiveActuation alert: {ea!r}")
        params.remove("Offroad_ExcessiveActuation")
    print(f"[params] calibration pitch {args.pitch_deg:.2f} deg, yaw {args.yaw_deg:.2f} deg; openpilot longitudinal on")


if __name__ == "__main__":
    main()
