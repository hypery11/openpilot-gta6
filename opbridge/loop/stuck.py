"""卡住脫困的輸入：障礙物在哪一邊、往後看時的後方 AEB。

從 opbridge/run.py 拆出來的 GTA6Bridge 的一部分：self 是 GTA6Bridge，狀態都在 GTA6Bridge.__init__ 建立。
"""

from __future__ import annotations

import math


class StuckMixin:
    def _stuck_side(self, now: float) -> float | None:
        """卡住脫困往哪邊繞（StuckRecovery 的 side_hint）：最近在車前近處看過的障礙物的另一邊。"""
        return self.aeb.stuck_side(now) if self.aeb is not None else None

    def _rear_obs(self) -> tuple[float, float] | None:
        """後方 AEB 的輸入：脫困時煞停階段起就按住 R3（鏡頭往後看），這時 YOLO 執行緒算出的「路徑上最近的障礙物」
        就是倒車路徑上的車、人（偵測時間, 距車尾 m；沒有 = inf）。StuckRecovery 只採用按 R3 之後的偵測。"""
        if self.aeb is None or not self.recovery.active:
            return None
        o = self.aeb.obs
        # 鏡頭真的轉到車後了沒：小地圖箭頭（車頭相對鏡頭）超過 120°。實測按下 R3 後 0.7–0.85 s 才轉過去
        a = self.arrow
        if a is not None and a[1] is not None and abs(a[1]) > 120.0:
            if self.look_back_t is None:
                self.look_back_t = a[0]
        else:
            self.look_back_t = None
        return (self.aeb.obs_t, o.gap_m if o is not None else math.inf, self.look_back_t)

    def _note_rear_abort(self) -> None:
        n = self.recovery.rear_aborts
        if n > self.rear_aborts_seen:
            self.rear_aborts_seen = n
            o = self.aeb.obs if self.aeb is not None else None
            what = f"{o.name} {o.gap_m:.1f} m" if o is not None else "an obstacle"
            print(f"[opbridge] {what} behind the car -> not reversing ({self.recovery.phase})", flush=True)
