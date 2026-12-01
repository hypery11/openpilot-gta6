#!/usr/bin/env python3
"""Ground-truth speed: OCR the remaining navigation distance at the top left of the minimap (GTA6 "X.XX" kilometers / "NNN" meters) → regress the true speed over 10 s windows,
and compare it with the speed estimates in the opbridge recording (live value, optical flow only, model odometry only, mean of the two).

  uv run python tools/gps_speed_eval.py logs/opbridge_XXXX

Note: the remaining distance jumps when navigation reroutes (looks like high speed); 10 m resolution → about ±1 m/s over a 10 s window. Needs tesseract.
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
    # scan left to right for the first gap ≥ 6 px wide: the digits end and the unit (kilometers/meters) begins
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
