from opgta6.app.config import AppConfig, load_config


def test_default_config_loads():
    cfg = load_config()
    assert isinstance(cfg, AppConfig)
    assert cfg.bridge.cmd_port == 47001
    assert cfg.lateral.t_lookahead_s == 0.9
    assert cfg.perception.rate_hz == 20.0
    assert cfg.longitudinal.v_cruise > 10


def test_overrides_and_types(tmp_path):
    p = tmp_path / "local.toml"
    p.write_text('[lateral]\ntheta_loop_s = 0.31\n[longitudinal]\nv_cruise = 20\n[ui]\nweb_port = 0\n')
    cfg = load_config(p, {"source": {"kind": "sim"}, "lateral": {"gains": {"v": [0, 10], "g": [0.2, 0.1]}}})
    assert cfg.lateral.theta_loop_s == 0.31
    assert isinstance(cfg.longitudinal.v_cruise, float) and cfg.longitudinal.v_cruise == 20.0
    assert cfg.ui.web_port == 0
    assert cfg.source.kind == "sim"
    assert abs(cfg.lateral.gains(5) - 0.15) < 1e-9


def test_parse_overrides():
    from opgta6.app.drive import parse_overrides

    ov = parse_overrides(["lateral.t_lookahead_s=1.2", "source.kind=\"camera\"", "ui.window=false", "x.y=raw"])
    assert ov["lateral"]["t_lookahead_s"] == 1.2
    assert ov["source"]["kind"] == "camera"
    assert ov["ui"]["window"] is False
    assert ov["x"]["y"] == "raw"


def test_highway_hold_fallback_goes_straight_then_times_out():
    """Open-road mode sees no lane lines: drive straight (heading 0, speed-limited); past the limit -> perception invalid."""
    import types

    import numpy as np

    from opgta6.app.config import load_config
    from opgta6.app.perception import PerceptionPipeline
    from opgta6.protocol import FMT_NV12
    from opgta6.types import Frame

    cfg = load_config(["configs/local.toml", "configs/gta6_highway.toml"])
    pp = PerceptionPipeline(cfg)
    pp._ctl_status = types.SimpleNamespace(state=types.SimpleNamespace(value="enabled"))
    pp.v_est = 3.0
    op = types.SimpleNamespace(valid=True, lane_line_probs=np.array([0.0, 0.02, 0.03, 0.0]), pose_v=np.array([3.0, 0, 0]),
                               pose_w=np.zeros(3), plan_xy=np.zeros((33, 2)), desired_curvature=-0.08, should_stop=False,
                               lane_lines=np.zeros((4, 33, 2)))
    out = []
    for i in range(0, 140):
        t_ns = int(1e9 + i * 5e7)
        fr = Frame(seq=i, t_capture_ns=t_ns, width=64, height=48, fmt=FMT_NV12, data=np.zeros((72, 64), np.uint8))
        out.append(pp._fuse(fr, None, None, None, None, op))
    assert out[0].debug["lat_source"] == "hold" and out[0].heading_err_rad == 0.0 and out[0].path_xy is None
    assert out[0].target_speed <= cfg.perception.openpilot_hold_speed
    assert out[-1].valid is True  # 7 s × 3 m/s = 21 m < 40 m: still within the straight-driving allowance
    for i in range(140, 400):  # drive another 13 s (60 m total) -> beyond 40 m
        t_ns = int(1e9 + i * 5e7)
        fr = Frame(seq=i, t_capture_ns=t_ns, width=64, height=48, fmt=FMT_NV12, data=np.zeros((72, 64), np.uint8))
        last = pp._fuse(fr, None, None, None, None, op)
    assert last.valid is False


def test_route_beside_or_far_turns_toward_route():
    """Route behind on the left -> turn (to the left, heading error clamped at 75°, speed-limited); route too far from the car -> approach toward the nearest route point."""
    import math
    import types

    import numpy as np

    from opgta6.app.config import load_config
    from opgta6.app.perception import PerceptionPipeline
    from opgta6.protocol import FMT_NV12
    from opgta6.types import Frame

    cfg = load_config("configs/local.toml")
    pp = PerceptionPipeline(cfg)
    fr = Frame(seq=1, t_capture_ns=int(5e9), width=64, height=48, fmt=FMT_NV12, data=np.zeros((72, 64), np.uint8))
    s = np.linspace(0, 30, 16)
    behind_left = np.stack([-0.3 * s, 0.9 * s], 1)  # from the ego car toward the back left
    mm = types.SimpleNamespace(found=True, route_xy=behind_left, heading_err_rad=2.0, confidence=0.8, turn_ahead=0)
    plan = pp._fuse(fr, mm, None, None, None, None)
    assert plan.debug["lat_source"] == "turn" and plan.valid
    assert math.isclose(plan.heading_err_rad, math.radians(cfg.perception.turn_max_heading_deg))
    assert plan.target_speed <= cfg.perception.turn_speed_mps
    far = types.SimpleNamespace(found=False, approach_xy=(10.0, -10.0), confidence=0.0)
    plan = pp._fuse(fr, far, None, None, None, None)
    assert plan.debug["lat_source"] == "approach" and math.isclose(plan.heading_err_rad, math.radians(-45.0))


def test_letterbox_cinematic_detection():
    import numpy as np

    from opgta6.app.perception import PerceptionPipeline
    from opgta6.protocol import FMT_NV12
    from opgta6.types import Frame

    h, w = 120, 160
    y = np.full((h, w), 90, np.uint8)
    y[: int(0.06 * h)] = 16
    y[-int(0.06 * h):] = 16
    nv = np.vstack([y, np.full((h // 2, w), 128, np.uint8)])
    f = Frame(seq=1, t_capture_ns=1, width=w, height=h, fmt=FMT_NV12, data=nv)
    assert PerceptionPipeline._letterbox(f)
    y2 = np.full((h, w), 90, np.uint8)
    nv2 = np.vstack([y2, np.full((h // 2, w), 128, np.uint8)])
    assert not PerceptionPipeline._letterbox(Frame(seq=2, t_capture_ns=2, width=w, height=h, fmt=FMT_NV12, data=nv2))
