"""系統辨識：量出遊戲車輛的「搖桿 → 曲率」增益表 G(v)、指令死時間與轉向平滑時間常數。

  uv run python tools/sysid.py record --throttle 0.30      # 在空曠處（機場、停車場）自動打方向盤階躍
  uv run python tools/sysid.py record --throttle 0.45      # 換不同油門＝不同車速，多錄幾次
  uv run python tools/sysid.py fit logs/sysid_*.jsonl      # 擬合並寫入 configs/gains.json

record 會：以固定油門加速 → 車速穩定後依序打 ±u 的方向盤階躍（u = 0.05…0.35，每段 2 秒）→ 煞停。
量測來自感知層：車速（openpilot 位姿或光流）、偏航率（同上）。實體手把一動就中止。
建議先跑 tools/latency_test.py，並確認畫面上 v_est 大致合理（不準的話先調 perception.speed_scale）。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

STEPS = (0.05, 0.10, 0.20, 0.35)


def cmd_record(args) -> None:
    import cv2

    from opgta6.app.config import load_config
    from opgta6.app.perception import PerceptionPipeline
    from opgta6.control.mixer import make_pad
    from opgta6.ipc.udp import CommandSender, TelemetryReceiver
    from opgta6.protocol import CMD_AUTOPILOT, Pad
    from opgta6.sources.remoteplay import ShmSource

    cfg = load_config(args.config)
    cfg.perception.detector = False  # 辨識時不需要
    src = ShmSource(cfg.bridge.shm)
    src.start()
    perc = PerceptionPipeline(cfg)
    tx = CommandSender(cfg.bridge.host, cfg.bridge.cmd_port, claim="sysid")
    rx = TelemetryReceiver(cfg.bridge.host, cfg.bridge.telem_port, takeover=True).start()
    out = ROOT / "logs" / time.strftime(f"sysid_%Y%m%d_%H%M%S_t{args.throttle:.2f}.jsonl")
    out.parent.mkdir(exist_ok=True)
    fh = open(out, "w")
    steer = thr = brk = 0.0
    phase = "accel"
    print(f"記錄到 {out}；按 Ctrl-C 中止（會送中立值）")

    # 動作序列：(名稱, 秒數, steer)
    seq: list[tuple[str, float, float]] = []
    for u in STEPS:
        seq += [(f"step+{u}", args.step_s, u), ("hold0", args.gap_s, 0.0), (f"step-{u}", args.step_s, -u), ("hold0", args.gap_s, 0.0)]
    seq_i, seg_t0 = -1, None
    v_hist: list[tuple[float, float]] = []
    t_start = time.monotonic()
    try:
        while True:
            f = src.read(timeout_s=0.1)
            now = time.monotonic()
            telem, _ = rx.latest()
            if telem is not None and telem.override:
                print("偵測到人類操作 → 中止")
                break
            if f is not None:
                plan = perc.process(f)
                v, yaw = plan.v_est, plan.debug.get("yaw_rate")
                fh.write(json.dumps({"t_cap": f.t_capture_ns / 1e9, "t": now, "v": v, "yaw": yaw, "steer": steer,
                                     "thr": thr, "brk": brk, "phase": phase}) + "\n")
                if v is not None:
                    v_hist.append((now, v))
                if args.show:
                    img = perc.draw(f.bgr().copy(), plan)
                    cv2.putText(img, f"{phase} steer={steer:+.2f} v={v if v is None else round(v, 1)} yaw={yaw}",
                                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                    cv2.imshow("sysid", cv2.resize(img, None, fx=0.6, fy=0.6))
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        break
            # 狀態機
            if phase == "accel":
                steer, thr, brk = 0.0, args.throttle, 0.0
                recent = [x for t, x in v_hist if t > now - 2.0]
                stable = len(recent) > 10 and (max(recent) - min(recent)) < 0.4
                if (stable and now - t_start > 4.0) or now - t_start > args.accel_timeout:
                    phase, seq_i, seg_t0 = "steps", 0, now
                    print(f"車速穩定（{np.mean(recent) if recent else float('nan'):.1f} m/s），開始階躍")
            elif phase == "steps":
                name, dur, u = seq[seq_i]
                steer = u
                if now - seg_t0 >= dur:
                    seq_i += 1
                    seg_t0 = now
                    if seq_i >= len(seq):
                        phase = "brake"
                        seg_t0 = now
                    else:
                        print(f"  {seq[seq_i][0]}")
            elif phase == "brake":
                steer, thr, brk = 0.0, 0.0, 0.6
                recent = [x for t, x in v_hist if t > now - 0.5]
                if (recent and max(recent) < 0.6) or now - seg_t0 > 8.0:
                    break
            tx.send(make_pad(steer, thr, brk), CMD_AUTOPILOT)
    except KeyboardInterrupt:
        pass
    finally:
        for _ in range(5):
            tx.send(Pad(), 0)
        fh.close()
        rx.stop()
        src.stop()
    print(f"完成：{out}")


def fit_steps(rows: list[dict], settle_frac: float = 0.6) -> list[dict]:
    """每個階躍段：取後 (1 - settle_frac) 的平均偏航率與車速 → κ、G；並估死時間與時間常數。"""
    segs: list[dict] = []
    cur: list[dict] = []
    for r in rows + [{"steer": None, "phase": "end"}]:
        if cur and (r["steer"] != cur[0]["steer"] or r.get("phase") != cur[0].get("phase")):
            u = cur[0]["steer"]
            if cur[0].get("phase") == "steps" and u not in (None, 0.0) and len(cur) >= 10:
                t0 = cur[0]["t"]
                t = np.array([c["t"] - t0 for c in cur])
                yaw = np.array([np.nan if c["yaw"] is None else c["yaw"] for c in cur], float)
                v = np.array([np.nan if c["v"] is None else c["v"] for c in cur], float)
                tail = t >= t[-1] * settle_frac
                yaw_ss, v_ss = np.nanmedian(yaw[tail]), np.nanmedian(v[tail])
                if np.isfinite(yaw_ss) and np.isfinite(v_ss) and v_ss > 1.0:
                    k = yaw_ss / v_ss
                    seg = {"u": u, "v": float(v_ss), "yaw_ss": float(yaw_ss), "kappa": float(k), "G": float(-k / u)}
                    # 死時間：偏航率首次達穩態 10%；時間常數：10%→63% 的時間
                    frac = yaw / yaw_ss if abs(yaw_ss) > 1e-4 else np.zeros_like(yaw)
                    i10 = np.argmax(frac >= 0.1) if np.any(frac >= 0.1) else None
                    i63 = np.argmax(frac >= 0.63) if np.any(frac >= 0.63) else None
                    if i10 is not None:
                        seg["dead_s"] = float(t[i10])
                    if i10 is not None and i63 is not None and i63 >= i10:
                        seg["tau_s"] = float(t[i63] - t[i10])
                    segs.append(seg)
            cur = []
        cur.append(r)
    return segs


def cmd_fit(args) -> None:
    from opgta6.control.vehicle import GainTable, proxy_gain

    rows: list[dict] = []
    for p in args.files:
        rows += [json.loads(line) for line in open(p) if line.strip()]
    rows.sort(key=lambda r: r["t"])
    segs = fit_steps(rows)
    if not segs:
        print("沒有可用的階躍段（車速或偏航率量測缺失？）")
        return
    print(f"{'u':>6} {'v m/s':>7} {'κ 1/m':>9} {'G':>7} {'proxy':>7} {'dead s':>7} {'tau s':>7}")
    for s in segs:
        print(f"{s['u']:+6.2f} {s['v']:7.2f} {s['kappa']:+9.4f} {s['G']:7.4f} {proxy_gain(s['v']):7.4f} "
              f"{s.get('dead_s', float('nan')):7.2f} {s.get('tau_s', float('nan')):7.2f}")
    # 只用小幅階躍（線性區）估 G(v)：|u| <= 0.2
    lin = [s for s in segs if abs(s["u"]) <= 0.2 and s["G"] > 0]
    bins = np.array([0, 5, 10, 15, 20, 25, 30, 40], float)
    vs, gs = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        g = [s["G"] for s in lin if lo <= s["v"] < hi]
        if g:
            vs.append(float(np.mean([s["v"] for s in lin if lo <= s["v"] < hi])))
            gs.append(float(np.median(g)))
    if len(vs) >= 2:
        table = GainTable(v=vs, g=gs)
    elif len(vs) == 1:
        # 只有一個車速：以代理模型的形狀縮放
        scale = gs[0] / proxy_gain(vs[0])
        base = GainTable()
        table = GainTable(v=base.v, g=[g * scale for g in base.g])
        print(f"只有一個車速點，用代理模型形狀 × {scale:.2f}")
    else:
        print("線性區沒有有效資料")
        return
    out = ROOT / args.out
    dead = [s["dead_s"] for s in segs if "dead_s" in s]
    tau = [s["tau_s"] for s in segs if "tau_s" in s]
    meta = {"segments": len(segs), "dead_s_median": float(np.median(dead)) if dead else None,
            "tau_s_median": float(np.median(tau)) if tau else None, "files": [str(p) for p in args.files]}
    table.save(out, meta)
    print(f"\n已寫入 {out}：v={['%.1f' % x for x in table.v]} G={['%.4f' % x for x in table.g]}")
    if dead:
        print(f"偏航反應死時間中位數 {np.median(dead):.2f} s（含影像延遲；可與 latency_test 對照）")
    if tau:
        print(f"10%→63% 時間中位數 {np.median(tau):.2f} s → 可設 lateral.smooth_s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--config", default=None)
    r.add_argument("--throttle", type=float, default=0.30)
    r.add_argument("--step-s", type=float, default=2.0)
    r.add_argument("--gap-s", type=float, default=1.5)
    r.add_argument("--accel-timeout", type=float, default=12.0)
    r.add_argument("--show", action="store_true")
    f = sub.add_parser("fit")
    f.add_argument("files", nargs="+")
    f.add_argument("--out", default="configs/gains.json")
    args = ap.parse_args()
    {"record": cmd_record, "fit": cmd_fit}[args.cmd](args)


if __name__ == "__main__":
    main()
