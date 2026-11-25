#!/usr/bin/env python3
"""開車時旁聽 openpilot：找出 commIssue（哪個服務沒活著／頻率不對／不 valid）與 locationdTemporaryError 的原因。

和 selfdrived 用同一份 SubMaster 清單與忽略規則（SIMULATION）；另外比對送進去的陀螺儀偏航率與模型的相機里程計偏航率
（locationd 以 30 × 相機里程計 std 為門檻，超過就丟掉陀螺儀量測，累積太多 → inputsOK = False）。
用法（openpilot venv）：opbridge/run.sh 之外另開：python opbridge/diag.py --duration-s 60 > diag.log
"""

from __future__ import annotations

import argparse
import collections
import json
import time

import numpy as np
from openpilot.cereal import messaging


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration-s", type=float, default=60.0)
    args = ap.parse_args()

    camera_packets = ["narrowRoadCameraState", "driverCameraState", "wideRoadCameraState"]
    sensor_packets = ["accelerometer", "gyroscope"]
    gps_packets = ["gpsLocationExternal"]
    services = ['deviceState', 'pandaStates', 'peripheralState', 'modelV2', 'extrinsicsCalibration',
                'carOutput', 'driverMonitoringState', 'longitudinalPlan', 'deviceMotion', 'lateralDelay',
                'managerState', 'vehicleParameters', 'radarState', 'lateralTorqueParameters',
                'controlsState', 'carControl', 'driverAssistance', 'alertDebug', 'userBookmark',
                'lateralManeuverPlan']
    services = [s for s in services if s in messaging.SERVICE_LIST]
    cams = [c for c in camera_packets if c in messaging.SERVICE_LIST]
    ignore = sensor_packets + gps_packets + ['alertDebug', 'lateralManeuverPlan', 'cabinCameraState', 'managerState']
    sm = messaging.SubMaster(services + cams + sensor_packets + gps_packets, ignore_alive=ignore,
                             ignore_avg_freq=ignore, ignore_valid=ignore, frequency=100)
    aux = messaging.SubMaster(["cameraOdometry", "selfdriveState", "onroadEvents"])
    gyro_sock = messaging.sub_sock("gyroscope", conflate=True)

    fails: collections.Counter = collections.Counter()
    yaw_pairs = []
    t_end = time.monotonic() + args.duration_s
    t_print = 0.0
    last_gyro = None
    while time.monotonic() < t_end:
        sm.update(10)
        aux.update(0)
        g = messaging.recv_one_or_none(gyro_sock)
        if g is not None:
            v = g.gyroscope.gyroUncalibrated.v
            last_gyro = -v[0]  # locationd：device z = −v0（右正）
        if not sm.all_checks():
            for s in sm.data:
                if s in ignore:
                    continue
                if not sm.alive[s]:
                    fails[f"{s}:dead"] += 1
                elif not sm.freq_ok[s]:
                    fails[f"{s}:freq"] += 1
                elif not sm.valid[s]:
                    fails[f"{s}:invalid"] += 1
        if aux.updated["cameraOdometry"] and last_gyro is not None:
            co = aux["cameraOdometry"]
            yaw_pairs.append((last_gyro, float(co.rot[2]), float(co.rotStd[2])))
        now = time.monotonic()
        if now - t_print > 2.0:
            t_print = now
            ev = [str(e.name) for e in aux["onroadEvents"]]
            out = {"t": round(now, 1), "fails": fails.most_common(6), "events": ev}
            if yaw_pairs:
                a = np.array(yaw_pairs[-40:])
                rel = np.abs(a[:, 0] - a[:, 1]) / np.maximum(a[:, 2], 1e-4)
                out["gyro_vs_camodo"] = {"gyro": round(float(a[-1, 0]), 4), "camodo": round(float(a[-1, 1]), 4),
                                         "std": round(float(a[-1, 2]), 4), "err/std_p50": round(float(np.median(rel)), 1),
                                         "reject_frac(>30std)": round(float(np.mean(rel > 30)), 2)}
            print(json.dumps(out), flush=True)
            fails.clear()


if __name__ == "__main__":
    main()
