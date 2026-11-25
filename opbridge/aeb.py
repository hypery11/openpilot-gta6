#!/usr/bin/env python3
"""車子自己的 AEB（自動緊急煞車）：真車的 AEB 跟 openpilot 無關，這裡也一樣，屬於「車」的相容層。

為什麼需要：虛擬相機（gta-vcam）把追尾鏡頭投影到地面。太近的前車有兩個問題：
- 下半部在追尾畫面裡被自己的車頂擋住，被時間補洞換成舊的路面；
- 車身被地面投影拉成一大片糊影。
結果 openpilot 的模型看不出那是一台車，紅燈排隊時判定「沒有前車」就給油撞上去（2026-11-20 實測）。

做法：在原始追尾畫面上用 YOLO 找前方路徑上的車、人，估計它和自己車頭的距離（gap）。
- 距離估計：看得到物體的底（著地點）就用地面幾何。底被自己的車擋住（< 約 20 m）時：
  - 車輛用寬度比：和自己的車寬比較，同寬的車越遠越窄；
  - 人、機車用頂端射線：假設身高 1.6 m。
- 決策：gap < max(最小距離, 車速 × TTC) → 煞車；稍遠 → 收油。條件消失後維持 hold_s 才放開。
- 靜止時不按 L2：GTA 裡停著按 L2 是倒車。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

Rect = tuple[float, float, float, float]  # 正規化 (x0, y0, x1, y1)
VEHICLES = ("car", "truck", "bus")
SMALL = ("person", "motorcycle", "bicycle")


@dataclass
class AebConfig:
    conf: float = 0.30
    car_width_m: float = 1.8  # 寬度比的假設車寬（卡車較寬 → 算得較近，偏保守）
    small_height_m: float = 1.6  # 人、機車（含騎士）的高度
    ego_len_m: float = 4.5  # 自己的車長（車尾到車頭）
    corridor_m: float = 1.0  # 路徑半寬：物體內緣離自己車中心線不到這麼多（自己的車半寬 0.9）
    max_half_w_m: float = 1.0  # 框寬換算的半寬上限：斜看的車框含側面、比實際寬（夜間實測隔壁車道的車被算進路徑）
    beside_m: float = 0.5  # 底看得到、卻比自己車頭還近超過這麼多 → 在旁邊或後面（隔壁車道並排的車），不算
    # 排隊時離前車要夠遠：2026-11-20 前車在 5–7 m 停下（被自己車頂擋住、YOLO 時有時無），openpilot 沒看到前車、
    # 要 +2 m/s² 起步 → 慢慢頂上去 → 前車駕駛下車把主角拖出來打（GTA 的路怒）。第二輪橋上也是同一回事
    min_gap_m: float = 4.0  # 這麼近一律煞停
    ttc_brake_s: float = 1.6  # gap < v × 這個 → 煞車
    ttc_cut_s: float = 2.6  # gap < v × 這個（或 < cut_gap_m）→ 收油
    cut_gap_m: float = 9.0
    # 低速時近處的車要記住一陣子：被車頂擋住的前車 YOLO 時有時無，偵測一斷 openpilot 的油門就送出去了
    near_m: float = 10.0
    near_memory_s: float = 2.0
    near_v: float = 4.0  # m/s 以下才用記憶
    hold_s: float = 0.6  # 條件消失後再維持這麼久
    max_age_s: float = 0.5  # 偵測結果太舊就不算（YOLO 執行緒卡住時不要一直煞）
    brake: float = 0.7  # 煞車力道（L2）
    still_v: float = 0.6  # 低於這個車速當作停著：不按 L2（會變倒車）
    hidden_margin: float = 0.02  # 框底比自己車頂低這麼多（畫面高比例）才確定是被自己的車擋住
    truncated_hw: float = 0.45  # 框高/寬小於這個 = 只看得到上半部（被擋住）；後看的車整台大約 0.6–0.9
    # 「被自己的車擋住」要左右大半落在自己的車框裡（重疊 ÷ 兩者較窄的寬度）。2026-11-20 實測：右前方隔壁車道的皮卡
    # 框中心剛好在自己車框邊上（重疊 47%），框底比車頂低 3% → 被當成擋住、用寬度比算成 0 m → 26 km/h 急煞
    hidden_overlap: float = 0.6
    own_part_w: float = 0.75  # 被擋住的框寬 ≥ 自車框寬 × 這個、又在自車框左右範圍內 →
    own_part_overlap: float = 0.01  # …而且框底伸進自車框至少這麼多（畫面高比例）→ 自己車子的另一半（聯結車上下兩截）
    # 高速時的急煞要有 openpilot 自己的前車佐證（像真車 AEB 的雷達＋鏡頭融合）。2026-11-20 70 km/h 實測：追尾鏡頭在彎道
    # 落後車頭、橫向估不準，隔壁車道 14 m 的車被算進路徑 → 72 km/h 急煞。近距離（被車頂擋住的前車）、低速照舊直接煞
    confirm_v: float = 8.0  # m/s 以上才要佐證
    confirm_free_m: float = 6.0  # 這麼近一律相信自己
    confirm_tol_m: float = 5.0  # openpilot 前車距離和我們的差在 max(這個, 40%) 以內 = 同一台
    # 卡住脫困往哪邊繞：最近 side_memo_s 秒內、side_memo_m 以內看過的障礙物偏一邊 → 往另一邊（stuck_side）。
    # 會觸發脫困時 AEB 已經沒在煞（不然不算「給油推不動」），擋住的東西通常被自己的車蓋住了 → 要用記憶。
    # 2026-11-23 實機 397 次脫困：54 次前 10 s 內看過 5 m 內的障礙物，大多在 3 s 以前；第一次往它另一邊繞的脫困率
    # 58%（15/26），往它那邊 47%（9/19）
    side_memo_s: float = 10.0
    side_memo_m: float = 5.0
    side_min_lat_m: float = 0.3  # 比這個還置中：不知道往哪邊繞


@dataclass(frozen=True)
class Cam:
    """追尾鏡頭（只需要投影參數）：焦距（px）、影像大小、離地高、俯角（向下正）。"""

    focal: float
    width: int
    height: int
    height_m: float
    pitch_deg: float

    def ground_dist(self, y_px: float) -> float:
        """影像列 y 的地面點離相機的水平距離（m）；在地平線以上 → inf。"""
        ang = math.radians(self.pitch_deg) + math.atan2(y_px - self.height / 2, self.focal)
        return self.height_m / math.tan(ang) if ang > math.radians(0.3) else math.inf


@dataclass(frozen=True)
class Obstacle:
    name: str
    conf: float
    gap_m: float  # 自己車頭到它的距離（≥ 0）
    lat_m: float  # 橫向偏移（右正）
    how: str  # "ground" / "width" / "top"
    box: Rect


def _iou(a: Rect, b: Rect) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _inside(a: Rect, b: Rect) -> float:
    """a 的面積有多少比例落在 b 裡。"""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1])
    return ix * iy / area if area > 0 else 0.0


class GroundMemo:
    """最近用著地點量過距離的框。底被自己的車擋住時只能用寬度比估距離，那個估法假設前車跟自己一樣寬、正對著我們；
    斜看的長車（油罐車、公車）框很寬 → 算得太近。2026-11-21 第七十輪：路口對面 15 m 的油罐車底部時而露出、時而被貨箱
    擋住，露出時著地點算 14–15 m、擋住時寬度比算 0 m → AEB 在路口煞住、循線起步不了。
    同一台（左右邊、頂邊都對得上）keep_s 內量過著地點 → 用那個距離。"""

    def __init__(self, keep_s: float = 1.5, x_tol: float = 0.02, top_tol: float = 0.025) -> None:
        self.keep_s, self.x_tol, self.top_tol = keep_s, x_tol, top_tol
        self.items: list[tuple[float, Rect, float]] = []  # (時間, 框（正規化）, 離鏡頭的地面距離 m)

    def add(self, t: float, box: Rect, dist: float) -> None:
        self.items = [it for it in self.items if t - it[0] <= self.keep_s][-60:]
        self.items.append((t, box, dist))

    def lookup(self, t: float, box: Rect) -> float | None:
        best = None
        for t0, b, dist in self.items:
            if t - t0 > self.keep_s or t0 > t:
                continue
            if abs(b[0] - box[0]) <= self.x_tol and abs(b[2] - box[2]) <= self.x_tol and abs(b[1] - box[1]) <= self.top_tol:
                if best is None or t0 > best[0]:
                    best = (t0, dist)
        return None if best is None else best[1]


def obstacles(dets, ego: Rect, cam: Cam, cfg: AebConfig, heading_deg: float = 0.0,
              curv: float = 0.0, memo: GroundMemo | None = None, t: float | None = None) -> list[Obstacle]:
    """偵測結果 → 前方路徑上的物體（由近到遠）。ego = 自己的車在畫面裡的 YOLO 框（正規化，不含額外的邊）。
    heading_deg：車頭相對鏡頭（小地圖箭頭角，右正）；curv：規劃的路徑曲率（1/m，右正）。
    路徑走廊沿著車頭方向、照曲率彎：彎道上鏡頭落後車頭幾度、路又在轉，直直往前的走廊會把隔壁車道的車算進來
    （2026-11-20 第四輪 28 次介入，一半的橫向位置在 ±1.8 m）、真的在彎道路徑上的車反而在走廊外。"""
    W, H, f = cam.width, cam.height, cam.focal
    d_rear = cam.ground_dist(ego[3] * H)  # 自己的車尾著地點
    if not math.isfinite(d_rear):
        return []
    d_front = d_rear + cfg.ego_len_m
    ego_w_px = max(1.0, (ego[2] - ego[0]) * W)
    ego_cx = 0.5 * (ego[0] + ego[2]) * W
    out: list[Obstacle] = []
    for d in dets:
        if d.conf < cfg.conf or d.name not in VEHICLES + SMALL:
            continue
        x0, y0, x1, y1 = (float(v) for v in d.xyxy)
        box = (x0 / W, y0 / H, x1 / W, y1 / H)
        if _iou(box, ego) > 0.35 or (box[3] >= ego[3] - 0.03 and abs(0.5 * (box[0] + box[2]) - 0.5 * (ego[0] + ego[2])) < 0.08):
            continue  # 自己的車
        if _inside(box, ego) > 0.6:
            continue  # 大半在自己的車框裡：後車窗裡的駕駛（玩家自己）、車頂上的東西
        if y1 > (ego[3] + 0.02) * H:
            continue  # 著地點比自己的車尾還靠近鏡頭 → 在旁邊或後面
        cx = 0.5 * (x0 + x1)
        # 底在自己的車頂以下、而且框中心落在自己的車左右範圍內 → 正前方被擋住（隔壁車道並排超車的車中心在外面）。
        # 框底只是剛好貼著車頂線（差不到 2% 畫面高）時還要看形狀：真的被擋住的車只看得到上半部，框很扁；
        # 形狀正常（看得到輪子）就是在車頂後方遠處，用著地點算。2026-11-20 實測：10 m 外斜停的 SUV 框底比車頂低 0.3%，
        # 被當成被擋住、用寬度比算成 0.1 m → AEB 煞住 8 秒不放
        ov = max(0.0, min(x1, ego[2] * W) - max(x0, ego[0] * W)) / max(1.0, min(x1 - x0, (ego[2] - ego[0]) * W))
        under_roof = y1 >= ego[1] * H and ego[0] * W <= cx <= ego[2] * W and ov >= cfg.hidden_overlap
        truncated = (y1 - y0) < cfg.truncated_hw * (x1 - x0)
        hidden = under_roof and (y1 >= (ego[1] + cfg.hidden_margin) * H or truncated)
        if hidden and d.name in VEHICLES and (x1 - x0) >= cfg.own_part_w * ego_w_px \
                and x0 >= (ego[0] - 0.005) * W and x1 <= (ego[2] + 0.005) * W \
                and y1 >= (ego[1] + cfg.own_part_overlap) * H:
            # 被車頂「擋住」、卻跟自己的車一樣寬（≥ 0.7 倍）又完全落在自己的車框左右範圍內：是自己車子的另一半。
            # 聯結車／高的車被 YOLO 切成上下兩個框（上半臥鋪 truck、下半 car），只挑到其中一個當自車 → 另一半算成 0 m 的前車、
            # AEB 煞住不放（2026-11-21 第五十五、五十六輪）。真的被車頂擋住的前車：在自己車頭前方，同寬的車看起來約 0.55–0.6 倍寬，
            # 而且被車頂切掉的框底就停在車頂線（不會伸進自己的車框裡）
            continue
        if not hidden:
            dist, how = cam.ground_dist(y1), "ground"
            if memo is not None and t is not None and math.isfinite(dist):
                memo.add(t, box, dist)
        elif d.name in VEHICLES:
            dist, how = d_rear * ego_w_px / max(1.0, x1 - x0), "width"
            seen = memo.lookup(t, box) if (memo is not None and t is not None) else None
            if seen is not None:
                dist, how = seen, "ground(seen)"
        else:
            ang = math.radians(cam.pitch_deg) + math.atan2(y0 - H / 2, f)
            dist = (cam.height_m - cfg.small_height_m) / math.tan(ang) if ang > math.radians(0.3) else d_front
            how = "top"
        if not math.isfinite(dist):
            continue
        if how == "ground" and dist < d_front - cfg.beside_m:
            continue  # 並排或在後面（底被擋住的物體一定在自己車尾之前、左右重疊 → 不套用這條）
        lat = (0.5 * (x0 + x1) - ego_cx) * dist / f
        s_ahead = max(0.0, dist - d_rear - 0.5 * cfg.ego_len_m)  # 在車身中心前方多遠（近似）
        # 曲率只外插到 2 m：遠處的路徑曲率會變（2026-11-20 錄影：35 m 外的彎道車被推出走廊 4 m）
        lat -= s_ahead * math.tan(math.radians(heading_deg)) + max(-2.0, min(2.0, 0.5 * curv * s_ahead * s_ahead))
        half_w = min(cfg.max_half_w_m, 0.5 * (x1 - x0) * dist / f)
        if abs(lat) - half_w > cfg.corridor_m:
            continue
        out.append(Obstacle(d.name, float(d.conf), max(0.0, dist - d_front), lat, how, box))
    out.sort(key=lambda o: o.gap_m)
    return out


class Aeb:
    """最近障礙物（由 YOLO 執行緒更新）+ 車速 → 模式：""（不介入）/ "cut"（收油）/ "brake"（煞車）。"""

    def __init__(self, cfg: AebConfig | None = None) -> None:
        self.cfg = cfg or AebConfig()
        self.obs: Obstacle | None = None
        self.obs_t = -1e9
        self.mode = ""
        self._until = {"brake": -1e9, "cut": -1e9}
        self.near_t = -1e9  # 最後一次看到近處（< near_m）的障礙物
        self.memo = GroundMemo()  # 給 obstacles()：底被擋住的框沿用剛剛量過的著地點距離
        self.near_obs: tuple[float, Obstacle] | None = None  # 最後一次在 side_memo_m 以內看到的障礙物

    def observe(self, t: float, obs: list[Obstacle], forward: bool = True) -> None:
        """forward = False：鏡頭沒朝車頭（脫困按住 R3 往後看）→ 看到的是車後的東西、左右相反，不記進 near_obs。"""
        self.obs = obs[0] if obs else None
        self.obs_t = t
        if forward and self.obs is not None and self.obs.gap_m < self.cfg.side_memo_m:
            self.near_obs = (t, self.obs)

    def stuck_side(self, now: float) -> float | None:
        """卡住脫困該往哪邊繞（StuckRecovery 的 side_hint）：最近看過的近處障礙物偏右 → +1（往左），偏左 → −1。"""
        c = self.cfg
        if self.near_obs is None or now - self.near_obs[0] > c.side_memo_s:
            return None
        lat = self.near_obs[1].lat_m
        return None if abs(lat) < c.side_min_lat_m else (1.0 if lat > 0 else -1.0)

    def update(self, now: float, v: float, op_lead_m: float | None = None) -> str:
        """op_lead_m：openpilot 的前車距離（radarState.leadOne.dRel；沒有 = None）。"""
        c = self.cfg
        o = self.obs if now - self.obs_t <= c.max_age_s else None
        v = max(0.0, v)
        if o is not None:
            confirmed = (v < c.confirm_v or o.gap_m < c.confirm_free_m
                         or (op_lead_m is not None and abs(op_lead_m - o.gap_m) <= max(c.confirm_tol_m, 0.4 * o.gap_m)))
            if o.gap_m < max(c.min_gap_m, v * c.ttc_brake_s) and confirmed:
                self._until["brake"] = now + c.hold_s
            if o.gap_m < max(c.cut_gap_m, v * c.ttc_cut_s):
                self._until["cut"] = now + c.hold_s
            if o.gap_m < c.near_m:
                self.near_t = now
        if v < c.near_v and now - self.near_t < c.near_memory_s:
            self._until["cut"] = max(self._until["cut"], now + 0.05)  # 剛剛還看到近處有車：先別給油
        self.mode = "brake" if now < self._until["brake"] else "cut" if now < self._until["cut"] else ""
        return self.mode

    def pedals(self, thr: float, brk: float, v: float) -> tuple[float, float]:
        """openpilot 的油門／煞車 → AEB 介入後的值（方向盤不動）。"""
        if self.mode == "brake":
            return 0.0, (self.cfg.brake if v > self.cfg.still_v else 0.0)
        if self.mode == "cut":
            return 0.0, brk
        return thr, brk

    def describe(self) -> str:
        if not self.mode or self.obs is None:
            return ""
        return f"AEB {self.mode}: {self.obs.name} {self.obs.gap_m:.1f} m ({self.obs.how})"


@dataclass
class ParkedObstacleHandoff:
    """openpilot 開著、AEB 頂著前面的東西停住太久 → 交給循線（倒車繞過去）。

    - 計時只看「停著（< 0.3 m/s）＋ AEB 最近 2 s 有煞」：AEB 偵測時有時無，不能讓計時歸零
      （2026-11-20 第十六輪：農場頂著拖拉機卡 100 s 以上）。
    - 車道線偶爾閃一下也不能歸零（2026-11-22 第八十九輪：違停廂型車擋在車道上，openpilot 時而看到車道，
      AEB 煞了 2 分多鐘都沒交出去）。最近 5 s 沒看到車道 → 25 s 交出；看得到車道（可能是在車道上排隊）→ 60 s。
    - 交出去之後 30 s 內不要因為看得到車道就交回 openpilot（不然又頂著同一台車停、再等 60 s，無限循環）。
    """

    no_lane_s: float = 25.0
    in_lane_s: float = 60.0
    lane_gap_s: float = 5.0
    aeb_gap_s: float = 2.0
    keep_route_s: float = 30.0
    hold_t: float | None = None
    lane_t: float = -1e9
    aeb_t: float = -1e9
    handoff_t: float = -1e9

    def update(self, now: float, engaged: bool, v: float, aeb_braking: bool, lane_visible: bool,
               can_fire: bool = True) -> str | None:
        """每一步呼叫；該交給循線時回傳原因（'no lane in sight' / 'in a lane'），並記下交出的時間。
        can_fire=False（已經在循線）：只更新計時，不交出。"""
        if aeb_braking:
            self.aeb_t = now
        if lane_visible:
            self.lane_t = now
        hold = engaged and v < 0.3 and now - self.aeb_t < self.aeb_gap_s
        self.hold_t = (self.hold_t if self.hold_t is not None else now) if hold else None
        held = self.held(now)
        no_lane = now - self.lane_t > self.lane_gap_s
        if can_fire and (held > self.no_lane_s and no_lane or held > self.in_lane_s):
            self.handoff_t = now
            self.hold_t = None
            return "no lane in sight" if no_lane else "in a lane"
        return None

    def held(self, now: float) -> float:
        return now - self.hold_t if self.hold_t is not None else 0.0

    @property
    def holding(self) -> bool:
        return self.hold_t is not None

    def keep_route(self, now: float) -> bool:
        """剛交出去：循線先倒車繞，不要馬上交回 openpilot。"""
        return now - self.handoff_t < self.keep_route_s
