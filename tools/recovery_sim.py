"""離線脫困模擬：GTA 式車輛模型（opgta6/sim/vehicle.py）＋靜止障礙物＋實機用的 StuckRecovery，比較不同脫困參數的脫困率。

不跑 openpilot、不用 PS5，幾秒跑完。脫困結束、交回一般控制之後怎麼開，用兩種簡化的控制器代表：
  straight：看不到車道的 openpilot（照目前車頭方向直走，目標曲率 ≈ 0）
  pursuit ：循線（pure pursuit 追導航線）

情境（每個都左右鏡像各一次）：
  pole    ：正前方的電線桿，橫向錯開 0–0.9 m
  parked  ：停著的車的車尾，重疊 0.3–1.3 m；parked_boxed 後面 1.5 m 還有一台
  wall    ：斜的牆，入射角 25–70°
  corner  ：循線右轉／左轉，pure pursuit 切彎撞上內側建築轉角
  rail    ：循線、車子偏出去斜撞路邊護欄

成功 = 最後一次脫困之後往前開了 12 m 以上（沒再卡住、沒有放棄）。這是運動學模型：碰撞沒有摩擦（斜撞會沿著牆滑），
GTA 的車會卡在路緣、石頭上，所以這裡的絕對數字比實機樂觀；用途是比較兩組參數，不是預測實機的脫困率。

用法：
  uv run python tools/recovery_sim.py                       # 舊（每次一樣、左右交替）vs 現在的設定
  uv run python tools/recovery_sim.py -v                    # 加上每個情境的結果
  uv run python tools/recovery_sim.py --try "rev3:reverse_s=3.0" --try "big2:escalate=[[1,1,1,1],[1.8,1.6,1.5,2.0]]"
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import sys
import tomllib
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from opgta6.app.config import load_config  # noqa: E402
from opgta6.control.recovery import RecoveryConfig, StuckRecovery  # noqa: E402
from opgta6.sim.vehicle import Vehicle, VehicleParams  # noqa: E402
from opgta6.sim.world import obb_overlap  # noqa: E402

DT = 0.05  # run.py 的控制週期約 20 Hz
DELAY_TICKS = 2  # 指令到遊戲約 100 ms
FREE_M = 12.0
NOSE_GAP = 0.3


@dataclass
class Box:
    x: float
    y: float
    psi: float
    length: float
    width: float


@dataclass
class Scenario:
    name: str
    family: str
    pose: tuple[float, float, float]  # 自車車身中心 x, y, 航向
    obstacles: list[Box]
    controller: str  # "straight" / "pursuit"
    path: list[tuple[float, float]] = field(default_factory=list)
    v_target: float = 5.0
    lookahead: float = 7.0
    t_max: float = 60.0
    seen: int | None = None  # 哪一個障礙物 YOLO 認得（車）→ AEB 知道它在左邊還是右邊（side_hint）


@dataclass
class Result:
    stuck: int = 0  # 觸發幾次脫困
    freed: bool = False
    gave_up: bool = False
    t_free: float | None = None
    reverse_m: float = 0.0


def mirror(sc: Scenario) -> Scenario:
    return dataclasses.replace(
        sc, name=sc.name + "/m", pose=(sc.pose[0], -sc.pose[1], -sc.pose[2]),
        obstacles=[Box(b.x, -b.y, -b.psi, b.length, b.width) for b in sc.obstacles],
        path=[(x, -y) for x, y in sc.path])


def scenarios(vp: VehicleParams) -> list[Scenario]:
    nose = 0.5 * vp.length
    out: list[Scenario] = []
    for o in (0.0, 0.3, 0.6, 0.9):
        out.append(Scenario(f"pole o={o}", "pole", (0, 0, 0), [Box(nose + NOSE_GAP + 0.3, o, 0, 0.6, 0.6)], "straight"))
    for o in (0.6, 1.2, 1.6):
        car = Box(nose + NOSE_GAP + 2.25, o, 0, 4.5, 1.9)
        out.append(Scenario(f"parked o={o}", "parked", (0, 0, 0), [car], "straight", seen=0))
        out.append(Scenario(f"parked_boxed o={o}", "parked_boxed", (0, 0, 0),
                            [car, Box(-(nose + 1.5 + 2.25), o, 0, 4.5, 1.9)], "straight", seen=0))
    for th in (25, 40, 55, 70):
        a = math.radians(th)
        # 牆的方向和車頭方向夾 th 度，近側的牆面通過車頭前 NOSE_GAP 的那一點
        px, py = nose + NOSE_GAP, 0.0
        nx, ny = math.sin(a), -math.cos(a)  # 牆的法向量、指向遠離自車那一側
        if nx * 1.0 < 0:
            nx, ny = -nx, -ny
        out.append(Scenario(f"wall {th}deg", "wall", (0, 0, 0),
                            [Box(px + 0.3 * nx, py + 0.3 * ny, a, 40.0, 0.6)], "straight"))
    for w in (2.2, 2.8):
        for la in (6.0, 9.0):
            # 往 +x 開到 (0, 0) 右轉往 −y；內側（右下）是建築：x < −w 且 y < −w
            path = [(x, 0.0) for x in range(-60, 1)] + [(0.0, -float(y)) for y in range(1, 60)]
            bld = Box(-w - 20.0, -w - 20.0, 0.0, 40.0, 40.0)
            out.append(Scenario(f"corner w={w} L={la}", "corner", (-18.0, 0.0, 0.0), [bld], "pursuit",
                                path=path, v_target=7.0, lookahead=la))
    for th in (80, 88):
        a = math.radians(th)
        out.append(Scenario(f"wall {th}deg", "wall_steep", (0, 0, 0),
                            [Box(nose + NOSE_GAP + 0.3 * math.sin(a), -0.3 * math.cos(a), a, 40.0, 0.6)], "straight"))
    # 循線：導航線直直穿過障礙物（路邊的電線桿、違停的車）。pure pursuit 繞過去之後又會拉回線上
    route = [(float(x), 0.0) for x in range(-20, 200)]
    for o in (0.0, 0.5, 1.0):
        out.append(Scenario(f"pole_route o={o}", "pole_route", (0, 0, 0), [Box(nose + NOSE_GAP + 0.3, o, 0, 0.6, 0.6)],
                            "pursuit", path=route))
    for o in (0.4, 1.0, 1.6):
        out.append(Scenario(f"parked_route o={o}", "parked_route", (0, 0, 0),
                            [Box(nose + NOSE_GAP + 2.25, o, 0, 4.5, 1.9)], "pursuit", path=route, seen=0))
    for w in (1.4, 1.8):
        path = [(x, 0.0) for x in range(-60, 1)] + [(0.0, -float(y)) for y in range(1, 60)]
        out.append(Scenario(f"corner w={w} L=9.0", "corner", (-18.0, 0.0, 0.0), [Box(-w - 20.0, -w - 20.0, 0.0, 40.0, 40.0)],
                            "pursuit", path=path, v_target=7.0, lookahead=9.0))
    # 死路：正前方一整面牆、後面也被擋（一定脫不了困）→ 要在 max_attempts 次之後放棄，不能一直撞
    out.append(Scenario("dead_end", "dead_end", (0, 0, 0),
                        [Box(nose + NOSE_GAP + 0.3, 0, 0, 0.6, 30.0), Box(-(nose + 1.0 + 0.3), 0, 0, 0.6, 30.0)], "straight"))
    for hd in (25, 45):
        path = [(float(x), 0.0) for x in range(-20, 200)]
        rail = Box(80.0, -3.5 - 0.3, 0.0, 200.0, 0.6)
        h = math.radians(hd)
        y0 = -3.5 + 0.5 * vp.width * math.cos(h) + nose * math.sin(h) + NOSE_GAP
        out.append(Scenario(f"rail {hd}deg", "rail", (0.0, y0, -h), [rail], "pursuit", path=path, lookahead=8.0))
    return out + [mirror(s) for s in out]


def _pursuit(veh: Vehicle, path: list[tuple[float, float]], la: float) -> float:
    """pure pursuit 的目標曲率（左正），從後軸算。"""
    s = veh.s
    i0 = min(range(len(path)), key=lambda i: (path[i][0] - s.x) ** 2 + (path[i][1] - s.y) ** 2)
    tx, ty = path[-1]
    for x, y in path[i0:]:
        if (x - s.x) ** 2 + (y - s.y) ** 2 >= la * la:
            tx, ty = x, y
            break
    dx, dy = tx - s.x, ty - s.y
    alpha = math.atan2(dy, dx) - s.psi
    alpha = (alpha + math.pi) % (2 * math.pi) - math.pi
    return 2.0 * math.sin(alpha) / max(1.0, math.hypot(dx, dy))


def _collide(veh: Vehicle, obstacles: list[Box]) -> None:
    """把自車推出障礙物外，去掉朝障礙物的速度分量（沒有反彈、沒有摩擦）。"""
    s, p = veh.s, veh.p
    for _ in range(3):
        hit_any = False
        for b in obstacles:
            cx, cy = veh.center()
            hit, nx, ny, depth = obb_overlap(cx, cy, s.psi, p.length, p.width, b.x, b.y, b.psi, b.length, b.width)
            if not hit:
                continue
            hit_any = True
            s.x += nx * depth
            s.y += ny * depth
            ux, uy = s.v * math.cos(s.psi), s.v * math.sin(s.psi)
            rel = ux * nx + uy * ny
            if rel < 0:
                ux, uy = ux - rel * nx, uy - rel * ny
                s.v = ux * math.cos(s.psi) + uy * math.sin(s.psi)
        if not hit_any:
            return


def _side_hint(veh: Vehicle, b: Box) -> float | None:
    """跟 run.py 的 _stuck_side 一樣：車前方看得到的障礙物偏右（> 0.3 m）→ 往左繞（+1）。"""
    cx, cy = veh.center()
    psi = veh.s.psi
    dx, dy = b.x - cx, b.y - cy
    if dx * math.cos(psi) + dy * math.sin(psi) <= 0:
        return None
    lat = dx * math.sin(psi) - dy * math.cos(psi)  # 右正
    return None if abs(lat) < 0.3 else math.copysign(1.0, lat)


def run(sc: Scenario, cfg: RecoveryConfig, vp: VehicleParams | None = None, hint: bool = True) -> Result:
    vp = vp or VehicleParams()
    veh = Vehicle(vp)
    veh.set_center_pose(*sc.pose)
    rec = StuckRecovery(dataclasses.replace(cfg))
    res = Result()
    queue = [(0.0, 0.0, 0.0)] * DELAY_TICKS
    fwd_since = 0.0  # 最後一次脫困（或開始）之後往前開的距離
    was_active = False
    t = 0.0
    while t < sc.t_max:
        s = veh.s
        k = _pursuit(veh, sc.path, sc.lookahead) if sc.controller == "pursuit" else 0.0
        delta = math.atan(k * vp.wheelbase)
        steer = max(-1.0, min(1.0, -delta / math.radians(vp.max_steer_deg)))
        thr = max(0.0, min(0.6, 0.35 + 0.15 * (sc.v_target - s.v)))
        side = _side_hint(veh, sc.obstacles[sc.seen]) if (hint and sc.seen is not None) else None
        out = rec.update(t, engaged=True, throttle_cmd=thr, v_est=abs(s.v), k_target=k, side_hint=side)
        if out is not None and out.give_up:
            res.gave_up = True
            break
        if rec.active and not was_active:
            res.stuck += 1
        if was_active and not rec.active:
            fwd_since = 0.0
        was_active = rec.active
        cmd = (out.steer, out.throttle, out.brake) if out is not None else (steer, thr, 0.0)
        queue.append(cmd)
        st, r2, l2 = queue.pop(0)
        x0, y0 = s.x, s.y
        veh.step(DT, st, r2, l2)
        _collide(veh, sc.obstacles)
        d = math.hypot(veh.s.x - x0, veh.s.y - y0)
        if veh.s.v < -0.05:
            res.reverse_m += d
        elif not rec.active and veh.s.v > 0.05:
            fwd_since += d
        t += DT
        if res.stuck and not rec.active and fwd_since >= FREE_M:
            res.freed, res.t_free = True, round(t, 1)
            break
    return res


def live_cfg() -> RecoveryConfig:
    from opbridge.profiles import get

    return load_config([ROOT / c for c in get("gta").configs]).recovery


def variant(base: RecoveryConfig, spec: str) -> tuple[str, RecoveryConfig]:
    """"label:key=val,key=val"（值是 TOML）。"""
    label, _, body = spec.partition(":")
    kw = {}
    for part in filter(None, _split(body)):
        k, _, v = part.partition("=")
        val = tomllib.loads(f"v = {v}")["v"]
        cur = getattr(base, k.strip())
        kw[k.strip()] = tuple(tuple(r) if isinstance(r, list) else r for r in val) if isinstance(cur, tuple) else type(cur)(val)
    return label, dataclasses.replace(base, **kw)


def _split(body: str) -> list[str]:
    """用逗號切，但不切方括號裡的逗號。"""
    out, depth, cur = [], 0, ""
    for ch in body:
        depth += ch == "["
        depth -= ch == "]"
        if ch == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    return out + [cur]


def evaluate(cfg: RecoveryConfig, scs: list[Scenario], hint: bool = True) -> dict[str, Result]:
    return {sc.name: run(sc, cfg, hint=hint) for sc in scs}


def summary(results: dict[str, Result], scs: list[Scenario]) -> dict[str, tuple[int, int, float]]:
    """每一類：(卡住的情境數, 脫困數, 平均嘗試次數)。從來沒卡住的情境不算。"""
    fam = {sc.name: sc.family for sc in scs}
    agg: dict[str, list[Result]] = defaultdict(list)
    for name, r in results.items():
        if r.stuck:
            agg[fam[name]].append(r)
            agg["all"].append(r)
    return {f: (len(rs), sum(r.freed for r in rs), sum(r.stuck for r in rs) / len(rs)) for f, rs in agg.items()}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--try", dest="tries", action="append", default=[], metavar="LABEL:key=val,...",
                    help="another RecoveryConfig variant on top of the live settings (values are TOML)")
    ap.add_argument("-v", "--verbose", action="store_true", help="print every scenario")
    a = ap.parse_args(argv)
    base = live_cfg()
    old = dataclasses.replace(base, escalate=((1.0, 1.0, 1.0, 1.0),))
    variants = [("old (same every time)", old, False), ("escalate, blind side", base, False),
                ("current (+ obstacle side)", base, True)] + [(*variant(base, s), True) for s in a.tries]
    scs = scenarios(VehicleParams())
    rows = []
    for label, cfg, hint in variants:
        res = evaluate(cfg, scs, hint)
        rows.append((label, res, summary(res, scs)))
    fams = ["all"] + sorted({sc.family for sc in scs})
    w = max(len(r[0]) for r in rows)
    print(f"{'':{w}}  " + "  ".join(f"{f:>15}" for f in fams))
    for label, _, sm in rows:
        cells = []
        for f in fams:
            n, ok, att = sm.get(f, (0, 0, 0.0))
            cells.append(f"{ok:>3}/{n:<3}{att:4.1f}x" if n else f"{'-':>15}")
        print(f"{label:{w}}  " + "  ".join(f"{c:>15}" for c in cells))
    print("(freed/stuck scenarios, mean recovery attempts)")
    if a.verbose:
        for sc in scs:
            line = "  ".join(f"{'ok ' if r[1][sc.name].freed else ('GU ' if r[1][sc.name].gave_up else '-- ')}"
                             f"{r[1][sc.name].stuck}" for r in rows)
            print(f"  {sc.name:28} {line}")


if __name__ == "__main__":
    main()
