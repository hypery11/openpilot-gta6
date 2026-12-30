"""Simulator vehicle model: steady-state curvature vs stick, steering lag, lateral limit, longitudinal (throttle / brake / reverse)."""

import math

import pytest

from opgta6.sim.vehicle import GEAR_DRIVE, GEAR_REVERSE, Vehicle, VehicleParams, VehicleState, speed_reduction, steady_state_curvature

DT = 1.0 / 120.0


def _f_hand(v: float) -> float:
    """Speed falloff from the spec: 1 if v < 3, otherwise min(1, 0.15 + 0.9^(v - 7.2))."""
    return 1.0 if v < 3.0 else min(1.0, 0.15 + 0.9 ** (v - 7.2))


def _hold_speed_curvature(p: VehicleParams, v: float, stick: float, settle_s: float = 4.0, meas_s: float = 1.5) -> float:
    """Fixed speed and fixed stick; measure the steady-state path curvature = heading change / distance travelled (rear axle)."""
    veh = Vehicle(p)
    for _ in range(int(settle_s / DT)):
        veh.s.v = v
        veh.step(DT, stick, 0.0, 0.0)
    psi0, dist, unwrap = veh.s.psi, 0.0, 0.0
    prev = psi0
    for _ in range(int(meas_s / DT)):
        x0, y0 = veh.s.x, veh.s.y
        veh.s.v = v
        veh.step(DT, stick, 0.0, 0.0)
        dist += math.hypot(veh.s.x - x0, veh.s.y - y0)
        d = (veh.s.psi - prev + math.pi) % (2 * math.pi) - math.pi
        unwrap += d
        prev = veh.s.psi
    return unwrap / dist


def test_speed_reduction_formula():
    p = VehicleParams()
    for v in (0.0, 2.9, 3.0, 5.0, 8.0, 8.8, 10.0, 15.0, 20.0, 30.0, 45.0, -5.0):
        assert speed_reduction(v, p) == pytest.approx(_f_hand(v), abs=1e-12), v
    assert speed_reduction(10.0, p) == pytest.approx(0.15 + 0.9**2.8)
    assert speed_reduction(30.0, p) < 0.25


@pytest.mark.parametrize("v", [2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0])
@pytest.mark.parametrize("stick", [-0.6, -0.15, -0.05, 0.03, 0.1, 0.3, 1.0])
def test_steady_state_curvature_matches_model(v, stick):
    # the steady-state lateral model holds at constant speed: turn off longitudinal resistance so the speed is truly constant within each tick
    p = VehicleParams(rolling_decel=0.0, drag_coeff=0.0, engine_brake_decel=0.0, release_brake=0.0, understeer_scrub=0.0)
    k_sim = _hold_speed_curvature(p, v, stick)
    # hand-computed model: δ = -u·f(v)·40° (left positive), κ = tan(δ)/L, lateral limit 8 m/s² (soft saturation above 0.85 × limit)
    delta = -stick * _f_hand(v) * math.radians(40.0)
    k_lin = math.tan(delta) / 2.7
    a_lin = v * v * k_lin
    print(f"v={v:4.1f} u={stick:+.2f}  κ_sim={k_sim:+.5f}  κ_lin={k_lin:+.5f}  a_lat={v * v * k_sim:+.2f}")
    assert k_sim == pytest.approx(steady_state_curvature(stick, v, p), rel=2e-3, abs=1e-6)
    assert math.copysign(1.0, k_sim) == -math.copysign(1.0, stick)  # stick right -> right turn (negative curvature)
    if abs(a_lin) <= 0.85 * 8.0:
        assert k_sim == pytest.approx(k_lin, rel=2e-3)  # linear region: exactly the formula
    else:
        a = abs(v * v * k_sim)
        assert 0.85 * 8.0 - 1e-6 <= a <= 8.0 * (1 + 1e-4)  # understeer: limited to about 8 m/s² (measured on chords, 1e-4 tolerance)
        assert a < abs(a_lin)


def test_gain_table_matches_research_note():
    """Research note: with δmax 38° and L 2.7 m, G(10) ≈ 0.22 and G(30) ≈ 0.06 (1/m per unit stick); here δmax = 40°."""
    p = VehicleParams()
    g10 = abs(steady_state_curvature(0.01, 10.0, p)) / 0.01
    g30 = abs(steady_state_curvature(0.01, 30.0, p)) / 0.01
    assert g10 == pytest.approx(0.895 * math.radians(40) / 2.7, rel=0.01)
    assert g30 == pytest.approx(_f_hand(30.0) * math.radians(40) / 2.7, rel=0.01)


def test_steering_first_order_lag():
    """Stick step -> the smoothed state reaches 63.2% at τ = 0.22 s."""
    p = VehicleParams()
    veh = Vehicle(p)
    t, t63 = 0.0, None
    for _ in range(int(2.0 / DT)):
        veh.s.v = 5.0
        veh.step(DT, 0.5, 0.0, 0.0)
        t += DT
        if t63 is None and veh.s.steer >= 0.5 * (1 - math.exp(-1)):
            t63 = t
    assert t63 == pytest.approx(0.22, abs=DT * 1.5)
    assert veh.s.steer == pytest.approx(0.5, abs=1e-3)


def test_stick_deadzone_rescaled():
    p = VehicleParams(stick_deadzone=0.1)
    assert _hold_speed_curvature(p, 10.0, 0.08) == pytest.approx(0.0, abs=1e-9)
    k = _hold_speed_curvature(p, 10.0, 0.55)
    assert k == pytest.approx(steady_state_curvature(0.5, 10.0, VehicleParams()), rel=2e-3)


def test_lateral_cap_full_lock_at_speed():
    p = VehicleParams()
    veh = Vehicle(p)
    for _ in range(int(3.0 / DT)):
        veh.s.v = 30.0
        veh.step(DT, -1.0, 0.0, 0.0)
    assert 7.5 < veh.s.a_lat <= 8.0 + 1e-6  # left turn (positive), limited
    assert veh.s.understeer > 10.0  # demand far exceeds the limit


def test_full_throttle_top_speed_and_accel():
    p = VehicleParams()
    veh = Vehicle(p)
    a_max = 0.0
    for _ in range(int(150.0 / DT)):
        veh.step(DT, 0.0, 1.0, 0.0)
        a_max = max(a_max, veh.s.a_long)
    assert 3.6 < a_max <= 4.0  # about 4 m/s² (minus rolling resistance)
    assert veh.s.v == pytest.approx(45.0, abs=0.6)  # top speed about 45 m/s
    # power-limited at mid speed, so acceleration falls off
    veh2 = Vehicle(p)
    veh2.s.v, veh2.s.r2 = 30.0, 1.0
    veh2.step(DT, 0.0, 1.0, 0.0)
    assert 0.8 < veh2.s.a_long < 2.5


def test_brake_and_reverse_like_gta():
    p = VehicleParams()
    veh = Vehicle(p)
    veh.s.v = 20.0
    for _ in range(30):
        veh.step(DT, 0.0, 0.0, 1.0)
    # braking about 8 m/s² (plus rolling resistance, aero drag and engine braking)
    assert veh.s.a_long == pytest.approx(-(8.0 + 0.25 + 0.0005 * veh.s.v**2 + 0.3), abs=0.1)
    t = 0.0
    while veh.s.v > 0.0 and t < 10:
        veh.step(DT, 0.0, 0.0, 1.0)
        t += DT
    assert veh.s.v == 0.0 and veh.s.gear == GEAR_DRIVE
    # keep holding L2 after stopping -> reverse (GTA: L2 = brake / reverse)
    for _ in range(int(1.0 / DT)):
        veh.step(DT, 0.0, 0.0, 1.0)
    assert veh.s.gear == GEAR_REVERSE and veh.s.v < -0.5
    a_rev = [veh.s.a_long]
    for _ in range(int(0.5 / DT)):
        veh.step(DT, 0.0, 0.0, 1.0)
        a_rev.append(veh.s.a_long)
    assert -2.0 <= min(a_rev) < -1.0  # about 2 m/s²
    # R2 while reversing = brake; only drives forward after stopping
    for _ in range(int(3.0 / DT)):
        veh.step(DT, 0.0, 1.0, 0.0)
    assert veh.s.gear == GEAR_DRIVE and veh.s.v > 1.0


def test_light_brake_hold_does_not_reverse_while_moving():
    p = VehicleParams()
    veh = Vehicle(p)
    veh.s.v = 10.0
    for _ in range(int(0.5 / DT)):
        veh.step(DT, 0.0, 0.0, 0.3)
    assert veh.s.gear == GEAR_DRIVE and veh.s.v > 0.0


def test_coast_down_has_drag_and_rolling():
    p = VehicleParams(release_brake=0.0)
    for v in (5.0, 20.0, 40.0):
        veh = Vehicle(p)
        veh.s.v = v
        veh.step(DT, 0.0, 0.0, 0.0)
        expect = p.rolling_decel + p.drag_coeff * v * v + (p.engine_brake_decel if v > 1 else 0.0)
        assert -veh.s.a_long == pytest.approx(expect, rel=0.02)


def test_the_game_brakes_by_itself_at_low_speed_without_any_throttle():
    """2026-12-30: 20 km/h to a standstill in 1.5 s with nothing pressed; R2 at 0.03 is enough to roll on"""
    def slow(v, r2, l2=0.0):
        veh = Vehicle(VehicleParams())
        veh.s.v, veh.s.r2, veh.s.l2 = v, r2, l2
        veh.step(DT, 0.0, r2, l2)
        return -veh.s.a_long
    assert slow(4.0, 0.0) == pytest.approx(3.55, abs=0.1)
    assert slow(12.0, 0.0) == pytest.approx(1.2, abs=0.1)
    assert slow(3.0, 0.03) < 0.7
    assert slow(3.0, 0.0, 0.1) == pytest.approx(slow(3.0, 0.0), abs=0.1)  # a light L2 adds nothing


def test_low_speed_pedals_like_the_game():
    """2026-12-30, measured in the game: a trace of throttle rolls down to 9.8 km/h and creeps on; the released throttle or a light brake
    stops the car from there at once"""
    def run(v, r2, l2, seconds):
        car = Vehicle(VehicleParams(), VehicleState(v=v, r2=r2))
        for _ in range(int(seconds / 0.01)):
            car.step(0.01, 0.0, r2, l2)
        return car.s.v
    assert 2.5 < run(6.0, 0.03, 0.0, 15.0) < 2.9
    assert 2.5 < run(6.0, 0.03, 0.02, 15.0) < 2.9
    for r2, l2 in ((0.0, 0.0), (0.03, 0.03), (0.03, 0.05)):
        assert run(2.7, r2, l2, 1.0) == 0.0, (r2, l2)
