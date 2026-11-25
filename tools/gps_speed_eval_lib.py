#!/usr/bin/env python3
"""車速真值：OCR 小地圖左上的導航剩餘距離（GTA6「X.XX 公里」／「NNN 公尺」）→ 10 s 窗口回歸出真實車速，
和 opbridge 錄影裡的車速估計（即時值、只用光流、只用模型里程計、兩者平均）比較。

  uv run python tools/gps_speed_eval.py logs/opbridge_XXXX

注意：導航重算路線時剩餘距離會跳（看起來像高速），10 m 解析度 → 10 s 窗口約 ±1 m/s。需要 tesseract。
"""
import re, subprocess, tempfile, os
import cv2, numpy as np

def read_label(bgr, thr=215):
    crop = bgr[886:922, 36:240]
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    m = (g >= thr).astype(np.uint8)
    cols = m.sum(axis=0)
    xs = np.where(cols > 0)[0]
    if len(xs) < 5:
        return None
    # 由左往右找第一個寬度 ≥ 6 px 的空白：數字結束、「公里／公尺」開始
    end = None
    run = 0
    for x in range(xs[0], xs[-1] + 1):
        run = run + 1 if cols[x] == 0 else 0
        if run >= 6:
            end = x - run + 1
            break
    if end is None:
        return None
    num = m[:, max(0, xs[0] - 3): end + 2] * 255
    num = 255 - cv2.resize(num, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
    num = cv2.copyMakeBorder(num, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
    fd, path = tempfile.mkstemp(suffix=".png"); os.close(fd)
    cv2.imwrite(path, num)
    out = subprocess.run(["tesseract", path, "-", "--psm", "7", "-c", "tessedit_char_whitelist=0123456789."],
                         capture_output=True, text=True).stdout.strip()
    os.unlink(path)
    if re.fullmatch(r"\d+\.\d{2}", out):
        return float(out) * 1000.0, "km"
    if re.fullmatch(r"\d{1,3}", out):
        return float(out), "m"
    return None
