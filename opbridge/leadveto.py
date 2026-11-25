#!/usr/bin/env python3
"""假前車過濾：用 YOLO 確認 openpilot 的視覺前車（真車上 openpilot 用雷達確認）。

虛擬擋風玻璃相機（opbridge/frames.VirtualCamera）把追尾鏡頭裡被自己的車擋住的路面（約到前方 11 m）用之前的
畫面補起來。補洞區的遠端接縫常被模型當成一台「和我們同速、在前方 8–15 m」的車：2026-11-20 的紀錄裡，行駛中
0–19% 的時間有這種前車，距離中位數 11.5 m，YOLO 卻完全沒看到。openpilot 會跟著它減速（MPC 跟車、e2e 縱向也一起
煞車），於是低速走走停停。

判定：模型的前車（modelV2.leadsV3[0]）在接縫區、速度和自車差不多，而 YOLO 在它那麼近的路徑上什麼都沒偵測到，
持續 0.4 s 就判定是假前車。這時寫 veto 檔（opbridge/patches/0007）：radard 丟掉比 max_x 近的視覺前車，
longitudinal planner 這段時間不用 e2e 縱向。YOLO 一看到東西、或前車離開接縫區，就立刻解除。
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

VETO_FILE = os.getenv("OPGTA6_LEAD_VETO_FILE", "/tmp/opgta6_lead_veto")  # launch_op.sh 給 openpilot 同一個路徑


@dataclass
class LeadVetoConfig:
    x_min: float = 6.0  # 模型前車 x（m，虛擬相機座標）：接縫區
    x_max: float = 18.0
    max_dv: float = 1.2  # |前車速度 − 自車速度|（m/s）：跟著我們一起動
    max_y: float = 1.5
    min_prob: float = 0.4
    confirm_margin_m: float = 6.0  # YOLO 在 x + 這麼多以內的路徑上有東西 → 前車是真的
    on_s: float = 0.4
    yolo_max_age_s: float = 0.5  # YOLO 結果太舊（執行緒卡住）→ 不否決
    margin_x: float = 3.0  # 否決範圍 = 前車 x + 這麼多（更遠的真前車照常保留）


class LeadVeto:
    def __init__(self, cfg: LeadVetoConfig | None = None) -> None:
        self.cfg = cfg or LeadVetoConfig()
        self.since: float | None = None
        self.max_x = 0.0
        self.count = 0  # 判定過幾次（記錄用）

    def update(self, now: float, lead: tuple[float, float, float, float] | None, v_ego: float,
               yolo_t: float, yolo_gap: float | None) -> float:
        """lead：模型前車 (x, y, v, prob) 或 None；yolo_t：最近一次 YOLO 結果的時間（Aeb.obs_t）；
        yolo_gap：那次結果裡路徑上最近障礙物的間距（m，自車車頭起算），沒有則 None。回傳 max_x（> 0 = 否決中）。"""
        c = self.cfg
        cand = False
        if lead is not None and now - yolo_t <= c.yolo_max_age_s:
            x, y, v, p = lead
            cand = (p >= c.min_prob and c.x_min <= x <= c.x_max and abs(y) <= c.max_y and abs(v - v_ego) <= c.max_dv
                    and (yolo_gap is None or yolo_gap > x + c.confirm_margin_m))
        if not cand:
            self.since, self.max_x = None, 0.0
            return 0.0
        if self.since is None:
            self.since = now
        if now - self.since >= c.on_s:
            if self.max_x == 0.0:
                self.count += 1
            self.max_x = lead[0] + c.margin_x
        return self.max_x


def write_veto(max_x: float, path: str = VETO_FILE) -> None:
    """openpilot（opgta6_veto.py）讀 "<time.monotonic()> <max_x>"，0.3 s 內有效。原子寫入（先寫暫存檔再改名）。"""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(f"{time.monotonic():.3f} {max_x:.2f}\n")
    os.replace(tmp, path)
