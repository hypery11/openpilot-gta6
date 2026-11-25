#!/usr/bin/env python3
"""虛擬相機的追尾鏡頭俯角線上校正：讓模型看到的路面坡度歸零（純邏輯；取樣條件與套用在 run.py）。

追尾鏡頭俯角假設錯時，重投影出來的地面是斜的，模型會把它看成上坡或下坡：
假設的俯角太大 → 坡度 > 0（模擬器 +1° → +0.45°；GTA 錄影 0.5–1.3°／°），太小 → < 0；對的時候 ≈ 0。
- 靜止時場景不變、訊號最穩：2 s 窗口、修正 = −坡度（每次最多 1°），大誤差在起步前修掉；
- 行駛中路面本身有起伏（GTA 回放每個窗口差 ±0.6°）：4 s 窗口、修正 = −0.6 × 坡度（每次最多 0.3°），只跟長期趨勢；
- |坡度| < 0.15° 算收斂。

**只在誤差小時成立**（2026-11-20 實測）：角色走路、坐公車時畫面不是追尾鏡頭，校正照樣在修，6.5° 一路修到上限 14°；
上了轎車（實際約 5.5°）以後，誤差 8° 的畫面遠處整片是天空和建築，模型反而看成上坡（坡度 −2 ~ −6°），
校正繼續往上推、卡在上限出不來。結果：模型看不到車道（2.5 s 後解除），AEB 用同一個俯角把 20 m 外的車算成 5.7 m、
一直煞住不放。所以：
- 只在「人在車上、鏡頭在車後」時取樣（run.py 判斷，不成立就 drop()）；
- 換車（重新上車）就 reset() 回到起始俯角重新校正；
- 最多離起始俯角 max_dev_deg（GTA 量到的車 5.4–7.4°，起始 6.5°）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class AutoPitchConfig:
    max_dev_deg: float = 3.0  # 離起始俯角最多這麼多
    lo_deg: float = 3.0
    hi_deg: float = 14.0
    ok_deg: float = 0.15  # |坡度| 小於這個 = 收斂
    still: tuple[float, int, float, float] = (2.0, 20, 1.0, 1.0)  # 靜止：窗口 s、最少樣本、增益、每次上限（度）
    moving: tuple[float, int, float, float] = (4.0, 40, 0.6, 0.3)  # 行駛中


class AutoPitch:
    def __init__(self, p0: float, cfg: AutoPitchConfig | None = None) -> None:
        self.cfg = cfg or AutoPitchConfig()
        c = self.cfg
        self.p0 = float(p0)
        self.lo = max(c.lo_deg, self.p0 - c.max_dev_deg)
        self.hi = min(c.hi_deg, self.p0 + c.max_dev_deg)
        self.reset()

    def reset(self) -> None:
        """重新校正（換車）：清掉樣本與狀態。俯角本身由呼叫端換回 p0。"""
        self.slopes: list[float] = []
        self.state = "unknown"  # unknown／correcting／converged
        self.still = True
        self.t0 = 0.0
        self.first_t: float | None = None  # 第一個樣本的時間：校正最多擋接合 30 s（run.py _pitch_block）
        self.step_t = -1e9
        self.gave_up = False
        self.last_slope: float | None = None
        self.at_limit = False

    def drop(self) -> None:
        """取樣條件不成立（不在車上、鏡頭不在車後）：累積到一半的窗口作廢。"""
        self.slopes = []

    def add(self, now: float, slope: float, still: bool, pitch: float) -> float | None:
        """一個坡度樣本（度）→ 該換成的俯角；None = 不用換。pitch = 目前的追尾鏡頭俯角。"""
        if not self.slopes or still != self.still:
            self.slopes, self.t0, self.still = [], now, still  # 靜止／行駛換了：重新累積
        self.slopes.append(float(slope))
        if self.first_t is None:
            self.first_t = now
        win, n_min, gain, lim = self.cfg.still if still else self.cfg.moving
        if now - self.t0 < win or len(self.slopes) < n_min:
            return None
        s = float(np.median(self.slopes))
        self.slopes = []
        self.last_slope = s
        if abs(s) < self.cfg.ok_deg:
            self.state = "converged"
            self.at_limit = False
            return None
        self.state = "correcting"
        self.step_t = now
        want = pitch - max(-lim, min(lim, gain * s))
        new = min(self.hi, max(self.lo, want))
        self.at_limit = new != want
        return new if abs(new - pitch) > 1e-6 else None
