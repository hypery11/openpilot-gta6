"""opbridge 的決策時機：什麼時候改用循線、等多久、放棄後停多久、鏡頭偏多少要用 R3 拉回來。

全部在設定的 [supervisor] 段（opbridge/settings.py），開車時改 configs/opbridge.local.toml 就生效，也可以
`--set supervisor.parked_wait_s=8` 做 A/B。用到的地方：opbridge/run.py、opbridge/loop/drive.py、nav.py、gates.py。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SupervisorConfig:
    # 脫困（opgta6/control/recovery.py）在 window_s 內試太多次、放棄之後：解除接合這麼久再試
    give_up_pause_s: float = 15.0
    # 因為看不到車道、鏡頭跑掉、逆向而解除接合時，先沿原方向煞停這麼久（2026-11-20：放手讓車滑行 26 km/h 滑進草地撞牆）
    brake_hold_s: float = 4.0
    # openpilot 自己退出（excessiveActuation、commIssue）而我們還想開：煞停這麼久（2026-11-20：沒人控制滑了 15 s）
    op_fault_brake_s: float = 6.0
    # 接合中停在看不到車道的地方（土坡、路口中間）這麼久、而且有導航 → 改用循線（2026-11-20 第十三輪：一直等）
    stall_to_route_s: float = 6.0
    # 停著、openpilot 一直不能接合（停車場、農場、路外）這麼久、而且有導航 → 改用循線
    noengage_to_route_s: float = 8.0
    # 循線時導航線不見這麼久 → 放棄這次轉彎／循線
    route_lost_s: float = 4.0
    # 導航路線在車後（要迴轉）持續這麼久才 K 字迴轉
    route_behind_s: float = 1.0
    # kturn_window_s 內最多 K 字迴轉幾次（防止原地一直掉頭）
    kturn_max: int = 5
    kturn_window_s: float = 60.0
    # 車流裡不掉頭，改往前直走這麼久：看到車道 openpilot 就接手，GTA 也會重新規劃路線
    # （2026-11-22 第九十三輪：車流裡 K 字迴轉撞上旁邊的車 → 司機下車打人）
    go_forward_s: float = 12.0
    # openpilot 這麼久以內接合過 → 當作在車流裡（不掉頭）
    traffic_after_engaged_s: float = 20.0
    # 循線被停著的障礙物擋住這麼久才倒車繞過去：路口排隊的前車會走（實測 2.5 s 就倒車，在車流裡把車倒歪）
    parked_wait_s: float = 15.0
    # 剛因為「openpilot 被停著的障礙物擋住」交過來：這麼久就繞（2026-11-21：25 s + 15 s 才開始倒車，太久）
    parked_wait_handoff_s: float = 3.0
    # 小地圖上的路線這麼久以內看過，就還算有導航
    route_memory_s: float = 180.0
    # 這麼久沒看到車道線 → 當作沒有標線的路，限速 --unmarked-kph（2026-11-20 第十八輪：田間小路照巡航開進菜園）
    no_lines_s: float = 3.0
    # 逆向回到右側這麼久沒有進展 → 放棄，逆向偵測暫停 wrong_way_mute_s
    wrong_way_stuck_s: float = 15.0
    wrong_way_mute_s: float = 30.0
    # 鏡頭（小地圖箭頭角）偏離車後超過這麼多度：不准接合
    cam_gate_deg: float = 12.0
    # 停著時偏這麼多就按 R3 把鏡頭拉回車後（2026-11-20 第二十輪：偏 24° 時兩邊都不動，停了 2 分鐘）
    cam_reset_deg_stopped: float = 25.0
    # 循線中偏這麼多就按 R3；接合中偏這麼多 1 s 就解除（鏡頭朝側面時 openpilot 看到的不是前方）
    cam_reset_deg_driving: float = 35.0
    # 兩次 R3 重設至少隔這麼久（循線中／停著）
    cam_reset_every_s: float = 3.0
    cam_reset_every_stopped_s: float = 4.0
    # 偏超過 cam_gate_deg、擋住接合這麼久，也按 R3
    cam_gate_reset_s: float = 3.0
    # R3 按住多久（GTA 要看到按下、放開，才會把追尾鏡頭拉回車後）
    cam_reset_press_s: float = 0.4
    # R3 重設後這麼久鏡頭才算回到車後（之前小地圖的轉角跟箭頭角對不上，路線看起來會在車後）
    cam_settle_s: float = 1.5
