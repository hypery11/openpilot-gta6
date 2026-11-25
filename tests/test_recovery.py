"""卡住脫困狀態機：判定、各階段輸出、倒車方向、放棄條件。"""

from opgta6.control.recovery import RecoveryConfig, StuckRecovery
from opgta6.protocol import BTN_R3


def run(rec: StuckRecovery, t0: float, t1: float, dt: float = 0.05, **kw):
    out = []
    t = t0
    while t < t1:
        out.append((t, rec.update(t, **kw)))
        t += dt
    return out


def test_detects_stuck_and_runs_phases_with_r3_and_counter_steer():
    rec = StuckRecovery(RecoveryConfig())
    kw = dict(engaged=True, throttle_cmd=0.4, v_est=0.1, k_target=+0.02)  # 路徑在左
    # 1.5 s 內還不算卡住
    assert all(o is None for _, o in run(rec, 0.0, 1.45, **kw))
    seq = run(rec, 1.5, 7.5, **kw)
    phases = [o.phase if o else "idle" for _, o in seq]
    assert phases[0] == "stop"
    rev = [o for _, o in seq if o and o.phase == "reverse"]
    assert rev and all(o.buttons == BTN_R3 and o.brake > 0 and o.throttle == 0 for o in rev)
    assert all(o.steer > 0 for o in rev)  # 路徑在左 → 倒車往右打（車頭往左轉）
    assert "coast" in phases and "forward" in phases
    fwd = [o for _, o in seq if o and o.phase == "forward"]
    assert all(o.throttle > 0 and o.brake == 0 and o.buttons == 0 for o in fwd)
    assert phases[-1] == "idle" or rec.phase in ("idle", "stop")
    assert rec.count >= 1


def test_moving_or_not_engaged_never_triggers():
    rec = StuckRecovery()
    assert all(o is None for _, o in run(rec, 0, 5, engaged=True, throttle_cmd=0.4, v_est=5.0, k_target=0))
    assert all(o is None for _, o in run(rec, 5, 10, engaged=False, throttle_cmd=0.4, v_est=0.0, k_target=0))
    assert all(o is None for _, o in run(rec, 10, 15, engaged=True, throttle_cmd=0.1, v_est=0.0, k_target=0))


def _reverses(outs):
    """每一次倒車：(開始時間, 方向盤, 倒了多久, 接著往前的方向盤, 往前多久)。"""
    res, prev, cur = [], None, None
    for t, o in outs:
        ph = o.phase if o else "idle"
        if ph == "reverse" and prev != "reverse":
            cur = [t, o.steer, 0.0, 0.0, 0.0]
            res.append(cur)
        if cur is not None and ph == "reverse":
            cur[2] += 0.05
        if cur is not None and ph == "forward":
            cur[3] = o.steer
            cur[4] += 0.05
        prev = ph
    return res


def test_repeated_attempts_escalate_on_the_same_side_then_switch_and_give_up():
    # 同一起卡住（window_s 內）：第二次同一側、打更多、倒更久；第三次換邊打滿；第四次放棄
    cfg = RecoveryConfig(window_s=60.0, reverse_blocked_s=99.0)
    rec = StuckRecovery(cfg)
    kw = dict(engaged=True, throttle_cmd=0.5, v_est=0.0, k_target=0.0005)  # 路徑筆直
    outs = run(rec, 0, 60, **kw)
    r = _reverses(outs)
    assert len(r) >= 3
    (_, s1, d1, f1, fd1), (_, s2, d2, f2, fd2), (_, s3, d3, f3, fd3) = r[:3]
    assert s1 > 0 and f1 < 0  # 第一次：倒車往右打（車頭往左）→ 往前往左繞
    assert s2 > 0 and abs(s2) > abs(s1) and d2 > d1 + 1.0  # 第二次：同一側、更大、更久
    assert abs(f2) > abs(f1) and fd2 > fd1
    assert s3 < 0 and abs(s3) >= 0.9  # 第三次：換另一側、接近打滿
    assert any(o and o.give_up for _, o in outs)


def test_separate_incidents_on_a_straight_path_still_alternate_sides():
    # 兩起卡住相隔超過 window_s：各自是第一次（不加大），筆直時左右交替
    cfg = RecoveryConfig(window_s=10.0, reverse_blocked_s=99.0)
    rec = StuckRecovery(cfg)
    stuck = dict(engaged=True, throttle_cmd=0.5, v_est=0.0, k_target=0.0005)
    a = _reverses(run(rec, 0, 9, **stuck))
    run(rec, 9, 25, engaged=True, throttle_cmd=0.3, v_est=8.0, k_target=0.0)  # 開走了
    b = _reverses(run(rec, 25, 34, **stuck))
    assert a and b
    assert a[0][1] > 0 and b[0][1] < 0
    assert abs(abs(a[0][1]) - abs(b[0][1])) < 1e-9 and abs(a[0][2] - b[0][2]) < 0.11


def test_curved_path_keeps_the_route_side_for_two_attempts():
    cfg = RecoveryConfig(window_s=60.0, reverse_blocked_s=99.0)
    rec = StuckRecovery(cfg)
    r = _reverses(run(rec, 0, 45, engaged=True, throttle_cmd=0.5, v_est=0.0, k_target=-0.02))  # 路徑在右
    assert len(r) >= 3
    assert r[0][1] < 0 and r[1][1] < 0 and r[2][1] > 0


def test_reverse_ends_early_when_blocked_behind():
    cfg = RecoveryConfig(reverse_s=3.0, reverse_blocked_s=1.0)
    rec = StuckRecovery(cfg)
    outs = run(rec, 0, 5.0, engaged=True, throttle_cmd=0.5, v_est=0.0, k_target=0.0)
    n_rev = sum(1 for _, o in outs if o and o.phase == "reverse")
    assert 0 < n_rev * 0.05 < 1.3  # 倒車約 1 s 就因為後面也擋住而結束（不是 3 s）


def test_turnaround_reverses_toward_route_side_without_counting_as_stuck():
    rec = StuckRecovery(RecoveryConfig(reverse_blocked_s=99.0))
    assert rec.trigger_turnaround(0.0, k_target=+0.05)  # 路線在左後方
    outs = run(rec, 0.0, 6.0, engaged=True, throttle_cmd=0.0, v_est=0.5, k_target=0.0)
    rev = [o for _, o in outs if o and o.phase == "reverse"]
    fwd = [o for _, o in outs if o and o.phase == "forward"]
    assert rev and all(o.steer > 0 and o.buttons == BTN_R3 for o in rev)  # 倒車往右打 → 車頭往左轉
    assert fwd and all(o.steer < 0 for o in fwd)  # 往前往左打，繼續轉向路線
    assert rec.turnarounds == 1 and rec.count == 0  # 不算卡住
    assert not rec.trigger_turnaround(0.1, k_target=-0.05) or rec.phase != "idle"


def _run_rear(rec: StuckRecovery, t0: float, t1: float, rear_fn, dt: float = 0.05, **kw):
    """rear_fn(t) → 後方最近障礙物的距離（m，inf = 沒有）；偵測時間 = t（每個 tick 都有新的偵測）。"""
    out = []
    t = t0
    while t < t1:
        out.append((t, rec.update(t, rear=(t, rear_fn(t)), **kw)))
        t += dt
    return out


def test_rear_obstacle_blocks_reversing_until_it_leaves():
    """2026-11-21：掉頭倒車撞到工人 → 倒車前先往後看，後面有人就不倒，等他走開。"""
    rec = StuckRecovery(RecoveryConfig(reverse_blocked_s=99.0))
    assert rec.trigger_turnaround(0.0, k_target=+0.05)
    # 後面 1.5 m 有人，2.5 s 後走開
    outs = _run_rear(rec, 0.0, 6.0, lambda t: 1.5 if t < 2.5 else float("inf"),
                     engaged=True, throttle_cmd=0.0, v_est=0.0, k_target=0.0)
    phases = [(t, o.phase if o else "idle") for t, o in outs]
    first_rev = next(t for t, ph in phases if ph == "reverse")
    assert first_rev >= 2.5  # 人走開之前沒有倒車
    assert any(ph == "rear_wait" for _, ph in phases)
    # 煞停、等待、倒車全程按住 R3（往後看）；停住時不踩 L2（停住踩 L2 = 倒車）
    early = [o for t, o in outs if o and o.phase in ("stop", "rear_wait")]
    assert early and all(o.buttons == BTN_R3 and o.brake == 0.0 and o.throttle == 0.0 for o in early)
    assert rec.rear_aborts == 1


def test_rear_obstacle_that_stays_cancels_the_reverse():
    rec = StuckRecovery(RecoveryConfig(reverse_blocked_s=99.0, rear_wait_s=3.0))
    assert rec.trigger_turnaround(0.0, k_target=-0.05)
    outs = _run_rear(rec, 0.0, 6.0, lambda t: 1.0, engaged=True, throttle_cmd=0.0, v_est=0.0, k_target=0.0)
    assert not any(o and o.phase == "reverse" for _, o in outs)
    assert rec.phase == "idle" and rec.rear_aborts == 1


def test_obstacle_appearing_behind_while_reversing_stops_the_car():
    rec = StuckRecovery(RecoveryConfig(reverse_blocked_s=99.0, reverse_s=3.0))
    assert rec.trigger_turnaround(0.0, k_target=+0.05)
    # 後面一開始是空的，倒車 1 s 後有人走進倒車路徑（2 m）
    outs = _run_rear(rec, 0.0, 6.0, lambda t: float("inf") if t < 1.6 else 2.0,
                     engaged=True, throttle_cmd=0.0, v_est=1.5, k_target=0.0)
    phases = [o.phase if o else "idle" for _, o in outs]
    i_stop = phases.index("rear_stop")
    assert "reverse" in phases[:i_stop] and "reverse" not in phases[i_stop:]
    stop = [o for _, o in outs if o and o.phase == "rear_stop"]
    assert stop and all(o.throttle > 0 and o.brake == 0 for o in stop)  # 倒退中踩 R2 = 煞車
    assert rec.rear_aborts == 1


def test_frames_from_before_the_camera_turned_are_ignored():
    """卡住時前面就是障礙物：按下 R3 之前（鏡頭還朝前）的偵測不能當成後方的。"""
    rec = StuckRecovery(RecoveryConfig(reverse_blocked_s=99.0))
    assert rec.trigger_turnaround(1.0, k_target=+0.05)
    outs = []
    t = 1.0
    while t < 4.0:
        # 偵測結果固定是按 R3 之前（t=0.9）看到的前方 0.5 m 障礙物；之後的畫面才是後方（空的）
        rear = (0.9, 0.5) if t < 1.5 else (t, float("inf"))
        outs.append(rec.update(t, rear=rear, engaged=True, throttle_cmd=0.0, v_est=0.0, k_target=0.0))
        t += 0.05
    assert any(o and o.phase == "reverse" for o in outs)
    assert rec.rear_aborts == 0


def test_rear_view_confirmed_by_the_camera_turn():
    """呼叫端給了「鏡頭確認朝後」的時間（小地圖箭頭轉過 120°）：那之後的偵測就算後方，不必等滿 look_settle_s；
    鏡頭還沒轉過去之前，即使過了煞停時間也不倒車（最多等 rear_obs_wait_s）。"""
    rec = StuckRecovery(RecoveryConfig(reverse_blocked_s=99.0, look_settle_s=5.0, rear_obs_wait_s=0.5))
    assert rec.trigger_turnaround(0.0, k_target=+0.05)
    outs = []
    t = 0.0
    while t < 3.0:
        t_back = 0.8 if t >= 0.8 else None  # 按下 R3 後 0.8 s 鏡頭轉到車後
        outs.append((t, rec.update(t, rear=(t, float("inf"), t_back), engaged=True, throttle_cmd=0.0, v_est=0.0,
                                   k_target=0.0)))
        t += 0.05
    first_rev = next(tt for tt, o in outs if o and o.phase == "reverse")
    assert 0.8 <= first_rev < 1.0, first_rev  # 轉過去之後的第一張偵測就開始倒（不是 look_settle_s 的 5 s）


def test_turnaround_is_a_full_lock_k_turn():
    """主動掉頭（路線在車後）：倒車、往前都打滿（K 字迴轉），往前那段比脫困長；卡住脫困維持原本的方向量。"""
    cfg = RecoveryConfig(reverse_blocked_s=99.0)
    rec = StuckRecovery(cfg)
    assert rec.trigger_turnaround(0.0, k_target=+0.05)
    outs = run(rec, 0.0, 8.0, engaged=True, throttle_cmd=0.0, v_est=1.0, k_target=0.0)
    rev = [o for _, o in outs if o and o.phase == "reverse"]
    fwd = [o for _, o in outs if o and o.phase == "forward"]
    assert rev and all(abs(o.steer) >= 0.9 and o.steer > 0 for o in rev)
    assert fwd and all(o.steer <= -0.9 for o in fwd)
    assert len(fwd) * 0.05 >= cfg.turnaround_forward_s - 0.1
    # 一般卡住脫困：方向量不變
    rec2 = StuckRecovery(RecoveryConfig(reverse_blocked_s=99.0))
    outs2 = run(rec2, 0.0, 8.0, engaged=True, throttle_cmd=0.5, v_est=0.0, k_target=0.02)
    rev2 = [o for _, o in outs2 if o and o.phase == "reverse"]
    assert rev2 and all(abs(o.steer) == RecoveryConfig().reverse_steer for o in rev2)


def test_slow_heavy_start_is_not_stuck_while_the_speed_is_still_rising():
    """重車以小油門起步：1.5 s 只到 0.4 m/s 但一直在加速 → 不是卡住（2026-11-21 第六十六輪：廂型貨車被誤判倒車）。"""
    rec = StuckRecovery()
    t, outs = 0.0, []
    while t < 3.5:
        outs.append(rec.update(t, engaged=True, throttle_cmd=0.26, v_est=min(0.26 * t, 0.9), k_target=0.0))
        t += 0.05
    assert all(o is None for o in outs)


def test_creeping_at_a_constant_low_speed_is_still_stuck():
    """推著障礙物慢慢磨（車速固定 0.3 m/s、沒在加速）→ 1.5 s 照常判定卡住。"""
    rec = StuckRecovery()
    outs = run(rec, 0.0, 2.0, engaged=True, throttle_cmd=0.4, v_est=0.3, k_target=0.0)
    first = next(t for t, o in outs if o is not None)
    assert 1.45 <= first <= 1.6 and outs[-1][1].phase == "stop"


def test_very_slow_acceleration_is_stuck_after_the_cap():
    """一直很慢地加速、4 s 了還沒到 0.6 m/s（爬不上路緣之類）→ 還是判定卡住。"""
    rec = StuckRecovery()
    t, first = 0.0, None
    while t < 5.0 and first is None:
        if rec.update(t, engaged=True, throttle_cmd=0.4, v_est=0.11 * t, k_target=0.0) is not None:
            first = t
        t += 0.05
    assert first is not None and 3.9 <= first <= 4.2


def test_a_backward_flow_blip_at_the_start_does_not_hide_the_acceleration():
    """第六十七輪實測：起步時光流量到 −0.7 m/s 的倒退（|v| 濾波到 0.4），之後才真的往前加速到 0.5 m/s。"""
    rec = StuckRecovery()
    prof = [(10.3, 0.0), (10.6, 0.13), (10.7, 0.3), (10.8, 0.41), (10.9, 0.37), (11.0, 0.2), (11.1, 0.12),
            (11.3, 0.2), (11.4, 0.28), (11.5, 0.43), (11.7, 0.5), (11.85, 0.44), (12.0, 0.4), (12.3, 0.55)]
    t, outs = 10.3, []
    while t < 12.3:
        v = next(vv for tt, vv in reversed(prof) if tt <= t + 1e-9)
        outs.append(rec.update(t, engaged=True, throttle_cmd=0.26, v_est=v, k_target=0.0))
        t += 0.05
    assert all(o is None for o in outs)


def test_coast_releases_r3_then_taps_it_to_bring_the_camera_back():
    """倒車時按住 R3；滑停時先放開、再點一下（GTA 鏡頭停著不會自己從往後看轉回來）。往前推時不按。"""
    rec = StuckRecovery()
    outs = run(rec, 0.0, 9.0, engaged=True, throttle_cmd=0.4, v_est=0.0, k_target=0.02)
    i0 = next(i for i, (_, o) in enumerate(outs) if o is not None and o.phase == "coast")
    coast = []
    for t, o in outs[i0:]:  # 只看第一次脫困的那段滑停
        if o is None or o.phase != "coast":
            break
        coast.append((t, o))
    t_c = coast[0][0]
    pressed = [t - t_c for t, o in coast if o.buttons == BTN_R3]
    assert coast[0][1].buttons == 0  # 先放開
    assert pressed and 0.1 <= pressed[0] <= 0.25 and 0.3 <= pressed[-1] - pressed[0] <= 0.45
    assert coast[-1][1].buttons == 0  # 進往前推之前已經放開


def test_intermittent_pushing_without_moving_is_stuck():
    """openpilot 的計畫每秒在加速／減速之間跳：推 1 s、放 1.5 s、推 1 s…（每次放開都超過 stuck_gap_s）。
    車子一直沒動 → 累計推了 3 s 就判定卡住（第七十二輪：以前要 33 s）。"""
    rec = StuckRecovery()
    t, first = 0.0, None
    while t < 20.0 and first is None:
        push = (t % 2.5) < 1.0
        if rec.update(t, engaged=True, throttle_cmd=0.4 if push else 0.0, v_est=0.0, k_target=0.0) is not None:
            first = t
        t += 0.05
    assert first is not None and 6.0 <= first <= 8.5


def test_intermittent_pushing_that_moves_the_car_is_not_stuck():
    """一推就動（停走停走的車陣）：每次推完車速都超過 0.6 m/s → 累計歸零，不會誤判。"""
    rec = StuckRecovery()
    t = 0.0
    while t < 30.0:
        ph = t % 4.0
        push = ph < 1.2
        v = 0.0 if ph < 0.6 else (1.0 if ph < 3.0 else 0.2)
        assert rec.update(t, engaged=True, throttle_cmd=0.4 if push else 0.0, v_est=v, k_target=0.0) is None
        t += 0.05


def test_obstacle_side_picks_the_first_attempt_on_a_straight_path():
    # 擋住的東西在右邊（side_hint > 0 = 往左繞）：倒車往右打（車頭往左），第二次同一側加大，第三次換邊
    cfg = RecoveryConfig(window_s=60.0, reverse_blocked_s=99.0)
    for hint, first in ((1.0, 1.0), (-1.0, -1.0)):
        rec = StuckRecovery(cfg)
        r = _reverses(run(rec, 0, 45, engaged=True, throttle_cmd=0.5, v_est=0.0, k_target=0.0, side_hint=hint))
        assert len(r) >= 3
        assert r[0][1] * first > 0 and r[1][1] * first > 0 and r[2][1] * first < 0
        assert abs(r[1][1]) > abs(r[0][1])
    # 沒有提示：照舊左右交替的第一側（+1），不受上一個實例影響
    rec = StuckRecovery(cfg)
    r = _reverses(run(rec, 0, 9, engaged=True, throttle_cmd=0.5, v_est=0.0, k_target=0.0, side_hint=None))
    assert r and r[0][1] > 0


def test_obstacle_side_does_not_override_a_curved_route():
    cfg = RecoveryConfig(window_s=60.0, reverse_blocked_s=99.0)
    rec = StuckRecovery(cfg)
    r = _reverses(run(rec, 0, 9, engaged=True, throttle_cmd=0.5, v_est=0.0, k_target=-0.02, side_hint=1.0))
    assert r and r[0][1] < 0  # 路徑在右 → 照路徑那一側，不聽障礙物的提示
