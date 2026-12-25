"""Stuck-recovery state machine: detection, per-stage outputs, reverse direction, give-up conditions."""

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
    kw = dict(engaged=True, throttle_cmd=0.4, v_est=0.1, k_target=+0.02)  # path to the left
    s = RecoveryConfig().stuck_time_s
    assert all(o is None for _, o in run(rec, 0.0, s - 0.05, **kw))  # not stuck yet
    seq = run(rec, s, s + 6.0, **kw)
    phases = [o.phase if o else "idle" for _, o in seq]
    assert phases[0] == "stop"
    rev = [o for _, o in seq if o and o.phase == "reverse"]
    assert rev and all(o.buttons == BTN_R3 and o.brake > 0 and o.throttle == 0 for o in rev)
    assert all(o.steer > 0 for o in rev)  # path to the left -> steer right while reversing (nose turns left)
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
    """Each reverse: (start time, steering, how long it reversed, the following forward steering, how long forward)."""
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
    # same stuck event (within window_s): second try same side, more steering, longer reverse; third switches sides at full lock; fourth gives up
    cfg = RecoveryConfig(window_s=60.0, reverse_blocked_s=99.0)
    rec = StuckRecovery(cfg)
    kw = dict(engaged=True, throttle_cmd=0.5, v_est=0.0, k_target=0.0005)  # straight path
    outs = run(rec, 0, 60, **kw)
    r = _reverses(outs)
    assert len(r) >= 3
    (_, s1, d1, f1, fd1), (_, s2, d2, f2, fd2), (_, s3, d3, f3, fd3) = r[:3]
    assert s1 > 0 and f1 < 0  # first try: steer right while reversing (nose left) -> go around to the left going forward
    assert s2 > 0 and abs(s2) > abs(s1) and d2 > d1 + 1.0  # second try: same side, larger, longer
    assert abs(f2) > abs(f1) and fd2 > fd1
    assert s3 < 0 and abs(s3) >= 0.9  # third try: the other side, near full lock
    assert any(o and o.give_up for _, o in outs)


def test_separate_incidents_on_a_straight_path_still_alternate_sides():
    # two stuck events more than window_s apart: each is a first try (no escalation), alternating sides when straight
    cfg = RecoveryConfig(window_s=10.0, reverse_blocked_s=99.0)
    rec = StuckRecovery(cfg)
    stuck = dict(engaged=True, throttle_cmd=0.5, v_est=0.0, k_target=0.0005)
    a = _reverses(run(rec, 0, 9, **stuck))
    run(rec, 9, 25, engaged=True, throttle_cmd=0.3, v_est=8.0, k_target=0.0)  # drove off
    b = _reverses(run(rec, 25, 34, **stuck))
    assert a and b
    assert a[0][1] > 0 and b[0][1] < 0
    assert abs(abs(a[0][1]) - abs(b[0][1])) < 1e-9 and abs(a[0][2] - b[0][2]) < 0.11


def test_curved_path_keeps_the_route_side_for_two_attempts():
    cfg = RecoveryConfig(window_s=60.0, reverse_blocked_s=99.0)
    rec = StuckRecovery(cfg)
    r = _reverses(run(rec, 0, 45, engaged=True, throttle_cmd=0.5, v_est=0.0, k_target=-0.02))  # path to the right
    assert len(r) >= 3
    assert r[0][1] < 0 and r[1][1] < 0 and r[2][1] > 0


def test_reverse_ends_early_when_blocked_behind():
    cfg = RecoveryConfig(reverse_s=3.0, reverse_blocked_s=1.0)
    rec = StuckRecovery(cfg)
    outs = run(rec, 0, 5.0, engaged=True, throttle_cmd=0.5, v_est=0.0, k_target=0.0)
    n_rev = sum(1 for _, o in outs if o and o.phase == "reverse")
    assert 0 < n_rev * 0.05 < 1.3  # reversing ends after about 1 s because it is blocked behind too (not 3 s)


def test_turnaround_reverses_toward_route_side_without_counting_as_stuck():
    rec = StuckRecovery(RecoveryConfig(reverse_blocked_s=99.0))
    assert rec.trigger_turnaround(0.0, k_target=+0.05)  # route behind on the left
    outs = run(rec, 0.0, 6.0, engaged=True, throttle_cmd=0.0, v_est=0.5, k_target=0.0)
    rev = [o for _, o in outs if o and o.phase == "reverse"]
    fwd = [o for _, o in outs if o and o.phase == "forward"]
    assert rev and all(o.steer > 0 and o.buttons == BTN_R3 for o in rev)  # steer right while reversing -> nose turns left
    assert fwd and all(o.steer < 0 for o in fwd)  # steer left going forward, continuing to turn toward the route
    assert rec.turnarounds == 1 and rec.count == 0  # not counted as stuck
    assert not rec.trigger_turnaround(0.1, k_target=-0.05) or rec.phase != "idle"


def _run_rear(rec: StuckRecovery, t0: float, t1: float, rear_fn, dt: float = 0.05, **kw):
    """rear_fn(t) -> distance to the nearest obstacle behind (m, inf = none); detection time = t (a new detection every tick)."""
    out = []
    t = t0
    while t < t1:
        out.append((t, rec.update(t, rear=(t, rear_fn(t)), **kw)))
        t += dt
    return out


def test_rear_obstacle_blocks_reversing_until_it_leaves():
    """2026-11-21: hit a worker while reversing in a turnaround -> look back before reversing; if someone is behind, don't reverse, wait for them to walk away."""
    rec = StuckRecovery(RecoveryConfig(reverse_blocked_s=99.0))
    assert rec.trigger_turnaround(0.0, k_target=+0.05)
    # a person 1.5 m behind walks away after 2.5 s
    outs = _run_rear(rec, 0.0, 6.0, lambda t: 1.5 if t < 2.5 else float("inf"),
                     engaged=True, throttle_cmd=0.0, v_est=0.0, k_target=0.0)
    phases = [(t, o.phase if o else "idle") for t, o in outs]
    first_rev = next(t for t, ph in phases if ph == "reverse")
    assert first_rev >= 2.5  # no reversing before the person walks away
    assert any(ph == "rear_wait" for _, ph in phases)
    # R3 (look back) held through braking, waiting and reversing; no L2 while stopped (L2 while stopped = reverse)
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
    # clear behind at first; 1 s into reversing a person walks into the reversing path (2 m)
    outs = _run_rear(rec, 0.0, 6.0, lambda t: float("inf") if t < 1.6 else 2.0,
                     engaged=True, throttle_cmd=0.0, v_est=1.5, k_target=0.0)
    phases = [o.phase if o else "idle" for _, o in outs]
    i_stop = phases.index("rear_stop")
    assert "reverse" in phases[:i_stop] and "reverse" not in phases[i_stop:]
    stop = [o for _, o in outs if o and o.phase == "rear_stop"]
    assert stop and all(o.throttle > 0 and o.brake == 0 for o in stop)  # R2 while rolling backward = brake
    assert rec.rear_aborts == 1


def test_frames_from_before_the_camera_turned_are_ignored():
    """The obstacle is right in front when stuck: detections from before R3 is pressed (camera still facing forward) must not count as rear ones."""
    rec = StuckRecovery(RecoveryConfig(reverse_blocked_s=99.0))
    assert rec.trigger_turnaround(1.0, k_target=+0.05)
    outs = []
    t = 1.0
    while t < 4.0:
        # the detection is fixed to the 0.5 m obstacle ahead seen before R3 was pressed (t=0.9); only later frames are the rear view (empty)
        rear = (0.9, 0.5) if t < 1.5 else (t, float("inf"))
        outs.append(rec.update(t, rear=rear, engaged=True, throttle_cmd=0.0, v_est=0.0, k_target=0.0))
        t += 0.05
    assert any(o and o.phase == "reverse" for o in outs)
    assert rec.rear_aborts == 0


def test_rear_view_confirmed_by_the_camera_turn():
    """The caller gives the time the camera was confirmed facing back (minimap arrow turned 120°): detections after that count as rear, no need to wait the full look_settle_s;
    before the camera has turned, it doesn't reverse even after the braking time (waits at most rear_obs_wait_s)."""
    rec = StuckRecovery(RecoveryConfig(reverse_blocked_s=99.0, look_settle_s=5.0, rear_obs_wait_s=0.5))
    assert rec.trigger_turnaround(0.0, k_target=+0.05)
    outs = []
    t = 0.0
    while t < 3.0:
        t_back = 0.8 if t >= 0.8 else None  # camera turns to the rear 0.8 s after R3 is pressed
        outs.append((t, rec.update(t, rear=(t, float("inf"), t_back), engaged=True, throttle_cmd=0.0, v_est=0.0,
                                   k_target=0.0)))
        t += 0.05
    first_rev = next(tt for tt, o in outs if o and o.phase == "reverse")
    assert 0.8 <= first_rev < 1.0, first_rev  # starts reversing on the first detection after the turn (not after look_settle_s's 5 s)


def test_turnaround_is_a_full_lock_k_turn():
    """Deliberate turnaround (route behind the car): full lock both reversing and forward (K-turn), with a longer forward leg than recovery; stuck recovery keeps its original steering amounts."""
    cfg = RecoveryConfig(reverse_blocked_s=99.0)
    rec = StuckRecovery(cfg)
    assert rec.trigger_turnaround(0.0, k_target=+0.05)
    outs = run(rec, 0.0, 8.0, engaged=True, throttle_cmd=0.0, v_est=1.0, k_target=0.0)
    rev = [o for _, o in outs if o and o.phase == "reverse"]
    fwd = [o for _, o in outs if o and o.phase == "forward"]
    assert rev and all(abs(o.steer) >= 0.9 and o.steer > 0 for o in rev)
    assert fwd and all(o.steer <= -0.9 for o in fwd)
    assert len(fwd) * 0.05 >= cfg.turnaround_forward_s - 0.1
    # normal stuck recovery: steering amounts unchanged
    rec2 = StuckRecovery(RecoveryConfig(reverse_blocked_s=99.0))
    outs2 = run(rec2, 0.0, 8.0, engaged=True, throttle_cmd=0.5, v_est=0.0, k_target=0.02)
    rev2 = [o for _, o in outs2 if o and o.phase == "reverse"]
    assert rev2 and all(abs(o.steer) == RecoveryConfig().reverse_steer for o in rev2)


def test_slow_heavy_start_is_not_stuck_while_the_speed_is_still_rising():
    """A heavy vehicle launching with light throttle: only 0.4 m/s after 1.5 s but steadily accelerating -> not stuck (2026-11-21 run 66: a box van was wrongly sent into reverse)."""
    rec = StuckRecovery()
    t, outs = 0.0, []
    while t < 3.5:
        outs.append(rec.update(t, engaged=True, throttle_cmd=0.26, v_est=min(0.26 * t, 0.9), k_target=0.0))
        t += 0.05
    assert all(o is None for o in outs)


def test_creeping_at_a_constant_low_speed_is_still_stuck():
    """Slowly grinding against an obstacle (speed fixed at 0.3 m/s, not accelerating) -> stuck after stuck_time_s as usual."""
    rec, s = StuckRecovery(), RecoveryConfig().stuck_time_s
    outs = run(rec, 0.0, s + 0.5, engaged=True, throttle_cmd=0.4, v_est=0.3, k_target=0.0)
    first = next(t for t, o in outs if o is not None)
    assert s - 0.05 <= first <= s + 0.1 and outs[-1][1].phase == "stop"


def test_very_slow_acceleration_is_stuck_after_the_cap():
    """Accelerating very slowly and still under 0.6 m/s after 4 s (e.g. can't climb a curb) -> still stuck."""
    rec = StuckRecovery()
    t, first = 0.0, None
    while t < 5.0 and first is None:
        if rec.update(t, engaged=True, throttle_cmd=0.4, v_est=0.11 * t, k_target=0.0) is not None:
            first = t
        t += 0.05
    assert first is not None and 3.9 <= first <= 4.2


def test_a_backward_flow_blip_at_the_start_does_not_hide_the_acceleration():
    """Measured in run 67: at launch optical flow read −0.7 m/s of backward motion (|v| filtered to 0.4), and only then did it really accelerate forward to 0.5 m/s."""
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
    """Hold R3 while reversing; while coasting, release it first and then tap it again (GTA's camera won't turn back from looking backward on its own while stopped). Not pressed during the forward push."""
    rec = StuckRecovery()
    outs = run(rec, 0.0, 9.0, engaged=True, throttle_cmd=0.4, v_est=0.0, k_target=0.02)
    i0 = next(i for i, (_, o) in enumerate(outs) if o is not None and o.phase == "coast")
    coast = []
    for t, o in outs[i0:]:  # only the coast stage of the first recovery
        if o is None or o.phase != "coast":
            break
        coast.append((t, o))
    t_c = coast[0][0]
    pressed = [t - t_c for t, o in coast if o.buttons == BTN_R3]
    assert coast[0][1].buttons == 0  # released first
    assert pressed and 0.1 <= pressed[0] <= 0.25 and 0.3 <= pressed[-1] - pressed[0] <= 0.45
    assert coast[-1][1].buttons == 0  # already released before entering the forward push


def test_intermittent_pushing_without_moving_is_stuck():
    """openpilot's plan flips between accelerating and decelerating every second: push 1 s, release 1.5 s, push 1 s… (each release longer than stuck_gap_s).
    The car never moves -> stuck once 3 s of pushing accumulate (run 72: it used to take 33 s)."""
    rec = StuckRecovery()
    t, first = 0.0, None
    while t < 20.0 and first is None:
        push = (t % 2.5) < 1.0
        if rec.update(t, engaged=True, throttle_cmd=0.4 if push else 0.0, v_est=0.0, k_target=0.0) is not None:
            first = t
        t += 0.05
    assert first is not None and 6.0 <= first <= 8.5


def test_intermittent_pushing_that_moves_the_car_is_not_stuck():
    """Moves as soon as it pushes (stop-and-go traffic): speed exceeds 0.6 m/s after each push -> the accumulator resets, no false detection."""
    rec = StuckRecovery()
    t = 0.0
    while t < 30.0:
        ph = t % 4.0
        push = ph < 1.2
        v = 0.0 if ph < 0.6 else (1.0 if ph < 3.0 else 0.2)
        assert rec.update(t, engaged=True, throttle_cmd=0.4 if push else 0.0, v_est=v, k_target=0.0) is None
        t += 0.05


def test_obstacle_side_picks_the_first_attempt_on_a_straight_path():
    # the blocking object is on the right (side_hint > 0 = go around to the left): steer right while reversing (nose left), second try same side larger, third switches sides
    cfg = RecoveryConfig(window_s=60.0, reverse_blocked_s=99.0)
    for hint, first in ((1.0, 1.0), (-1.0, -1.0)):
        rec = StuckRecovery(cfg)
        r = _reverses(run(rec, 0, 45, engaged=True, throttle_cmd=0.5, v_est=0.0, k_target=0.0, side_hint=hint))
        assert len(r) >= 3
        assert r[0][1] * first > 0 and r[1][1] * first > 0 and r[2][1] * first < 0
        assert abs(r[1][1]) > abs(r[0][1])
    # no hint: the usual first side of the alternation (+1), unaffected by the previous instance
    rec = StuckRecovery(cfg)
    r = _reverses(run(rec, 0, 9, engaged=True, throttle_cmd=0.5, v_est=0.0, k_target=0.0, side_hint=None))
    assert r and r[0][1] > 0


def test_obstacle_side_does_not_override_a_curved_route():
    cfg = RecoveryConfig(window_s=60.0, reverse_blocked_s=99.0)
    rec = StuckRecovery(cfg)
    r = _reverses(run(rec, 0, 9, engaged=True, throttle_cmd=0.5, v_est=0.0, k_target=-0.02, side_hint=1.0))
    assert r and r[0][1] < 0  # path to the right -> follow the path's side, ignore the obstacle hint
