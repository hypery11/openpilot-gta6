"""opbridge 共用的小東西：專案根目錄、單位、鏡頭幾何常數、框的 IoU。"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KPH = 3.6
EGO_X_M = 9.6  # 追尾鏡頭在車身中心後方的距離（configs/local.toml cam_x_m）


def box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0

