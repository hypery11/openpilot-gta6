"""Steering gain remembered between drives (opbridge/steerid.py GainMemory)."""

import json
import math

import pytest

from opbridge.steerid import GainAdapter, GainMemory

SMALL = (0.40, 0.50, 0.585, 0.79)  # width / height 0.64
PICKUP = (0.42, 0.47, 0.58, 0.80)  # 0.48
V = 14.0


def drive(path, box, gain, seconds, key="gta-vcam"):
    """One drive: the car turns `gain` times the request, 0.8 s late. Returns (adapter, memory, [(t, ratio in use)])."""
    ga, mem, out, sent = GainAdapter(), GainMemory(path, key), [], []
    for i in range(int(seconds * 20)):
        t = i * 0.05
        mem.see(t, V, box, ga)
        k = 0.004 * math.sin(2 * math.pi * t / 6.0) + 0.002 * math.sin(2 * math.pi * t / 2.3)
        sent.append(k / ga.scale(V))
        ga.add(t, k, -sent[max(0, i - 16)] * gain * V, V)
        if ga.update(t):
            mem.save(ga)
        out.append((t, ga.scale(V)))
    return ga, mem, out


def test_the_same_car_does_not_start_from_one_again(tmp_path):
    p = tmp_path / "steer_gain.json"
    first = drive(p, SMALL, 1.7, 120)[2]
    assert first[100][1] == 1.0
    saved = json.loads(p.read_text())["gta-vcam"][-1]
    assert saved["scales"][2] == pytest.approx(1.7, abs=0.15) and saved["shape"] == pytest.approx(0.64, abs=0.01)
    ga, mem = GainAdapter(), GainMemory(p, "gta-vcam")
    used = [mem.see(i * 0.5, V, SMALL, ga) for i in range(40)]
    assert used.index(True) == mem.min_n - 1 and used.count(True) == 1  # only after the shape is known, and once
    assert ga.scales[2] == pytest.approx(math.sqrt(saved["scales"][2]))
    assert ga.scales[0] == 1.0  # a speed band that was never learned


def test_another_shape_or_a_standing_car_uses_nothing(tmp_path):
    p = tmp_path / "steer_gain.json"
    drive(p, SMALL, 1.7, 120)
    for box, v in ((PICKUP, V), (SMALL, 0.5), (None, V)):
        ga, mem = GainAdapter(), GainMemory(p, "gta-vcam")
        assert not any(mem.see(i * 0.5, v, box, ga) for i in range(40))
        assert ga.scales == [1.0] * 4


def test_many_short_drives_do_not_wear_the_value_down(tmp_path):
    p = tmp_path / "steer_gain.json"
    drive(p, SMALL, 1.7, 120)
    for _ in range(6):
        drive(p, SMALL, 1.7, 25)
    assert json.loads(p.read_text())["gta-vcam"][-1]["scales"][2] == pytest.approx(1.7, abs=0.15)


def test_a_similar_car_with_another_gain_is_learned_away(tmp_path):
    p = tmp_path / "steer_gain.json"
    drive(p, SMALL, 1.7, 120)
    out = drive(p, SMALL, 1.0, 180)[2]
    assert max(x for _, x in out) < 1.4  # half-way at most
    assert out[-1][1] == pytest.approx(1.0, abs=0.15)


def test_broken_file_and_simulator(tmp_path):
    p = tmp_path / "steer_gain.json"
    for text in ("", "[]", '{"gta-vcam": {"scales": [9, 1, 1, 1], "shape": 0.6}}', '{"gta-vcam": 3}'):
        p.write_text(text)
        assert GainMemory(p, "gta-vcam").known == []
    drive(None, SMALL, 1.7, 60)  # simulator: no file, no error


def _drive(ga, true_gain, v, std, seconds, t0=0.0, seed=1):
    """A car that turns true_gain x (request / ratio in use), 0.8 s late, 20 readings per second."""
    import math

    import numpy as np
    n = int(seconds * 20)
    k = std * math.sqrt(2) * np.sin(np.arange(n) * 2 * math.pi / (20 * 9.0))
    used = []
    for i in range(n):
        used.append(ga.scale(v))
        j = max(0, i - 16)
        t = t0 + i * 0.05
        ga.add(t, float(k[i]), -v * float(k[j]) * true_gain / used[j], v)
        ga.update(t)
    return t0 + seconds


def test_one_clear_estimate_corrects_almost_everything_and_all_speeds():
    from opbridge.steerid import GainAdapter
    ga = GainAdapter()
    _drive(ga, 1.7, 15.0, 0.004, 30)
    assert 1.5 < ga.scale(15.0) < 1.9, ga.scales
    assert ga.needed[0] is None and ga.needed[1] is None  # never driven at these speeds ...
    assert all(1.4 < s < 1.9 for s in ga.scales), ga.scales  # ... but the car is the same one


def test_a_band_keeps_what_it_learned_itself():
    from opbridge.steerid import GainAdapter
    ga = GainAdapter()
    t = _drive(ga, 1.2, 10.0, 0.004, 40)
    own = ga.scales[1]
    _drive(ga, 1.6, 15.0, 0.004, 40, t0=t + 5)
    assert ga.scales[1] == own and 1.45 < ga.scales[2] < 1.75, ga.scales


def test_straight_road_teaches_nothing():
    from opbridge.steerid import GainAdapter
    ga = GainAdapter()
    _drive(ga, 1.7, 15.0, 0.0008, 60)
    assert ga.scales == [1.0] * 4


def test_a_weak_estimate_moves_only_part_of_the_way():
    from opbridge.steerid import GainAdapter
    ga = GainAdapter()
    _drive(ga, 1.7, 15.0, 0.0017, 11)
    assert ga.n_updates == 1 and 1.05 < ga.scales[2] < 1.15, ga.scales


def test_a_car_needing_more_than_two_is_remembered(tmp_path):
    """The limit of the adapter is 2.5: such values must not be thrown away when they are read back."""
    from opbridge.steerid import GainMemory
    p = tmp_path / "steer_gain.json"
    p.write_text('{"x": {"scales": [2.3, 2.4, 2.5, 2.3], "shape": 0.68}}')
    assert GainMemory(p, "x").known


def test_a_ratio_learned_with_another_stick_edge_is_not_used(tmp_path):
    """2026-12-20: the edge went from 0.240 to 0.231; the old ratios (1.4-1.9) would have left bends at 0.86-0.90x."""
    from opbridge.actuators import ActuatorConfig
    from opbridge.steerid import gain_key

    old, new = gain_key("gta-vcam", 0.24, 0.0), gain_key("gta-vcam", 0.24, 0.009)
    assert old != new and new == gain_key("gta-vcam", 0.24, 0.009) == "gta-vcam@0.231"
    assert gain_key("gta-vcam", 0.24, ActuatorConfig().lane_edge_below) == "gta-vcam@0.220"  # edge in use since D59
    assert gain_key("sim-vcam", 0.0, 0.009) == "sim-vcam@0.000"
    p = tmp_path / "steer_gain.json"
    p.write_text('{"gta-vcam": {"scales": [1.4, 1.6, 1.9, 1.0], "shape": 0.64}}')  # file from before the change
    assert GainMemory(p, new).known == []
    drive(p, SMALL, 1.2, 120, key=new)
    assert GainMemory(p, new).known and GainMemory(p, "gta-vcam").known  # the old entry stays


def _saved(p, scales, box):
    w, h = box[2] - box[0], box[3] - box[1]
    p.write_text(json.dumps({"gta-vcam": {"scales": scales, "shape": round(w / h, 3)}}))


def test_a_remembered_vehicle_starts_with_its_ratio_in_all_bands(tmp_path):
    """D378: the pickup's 0.74 was known, but came in after 13 s of driving and only above 43 km/h."""
    p = tmp_path / "g.json"
    _saved(p, [1.0, 1.0, 0.741, 1.0], PICKUP)
    ga, mem = GainAdapter(), GainMemory(p, "gta-vcam")
    assert mem.presume(PICKUP, ga) and ga.scales == pytest.approx([math.sqrt(0.741)] * 4)
    assert not any(mem.see(i * 0.5, V, PICKUP, ga) for i in range(40)) and mem.matched
    assert ga.scales == pytest.approx([math.sqrt(0.741)] * 4)


def test_another_vehicle_gives_the_presumed_ratio_back(tmp_path):
    p = tmp_path / "g.json"
    _saved(p, [1.0, 0.8, 0.741, 1.0], PICKUP)
    ga, mem = GainAdapter(), GainMemory(p, "gta-vcam")
    assert mem.presume(PICKUP, ga)
    ga.needed[2], ga.scales[2] = 1.3, 1.2  # learned in this drive meanwhile: stays
    for i in range(40):
        mem.see(i * 0.5, V, SMALL, ga)
    assert ga.scales == [1.0, 1.0, 1.2, 1.0] and not mem.matched


def test_ratios_of_another_shape_are_not_presumed(tmp_path):
    p = tmp_path / "g.json"
    _saved(p, [1.0, 1.0, 1.36, 1.0], SMALL)
    ga, mem = GainAdapter(), GainMemory(p, "gta-vcam")
    assert not mem.presume(PICKUP, ga) and ga.scales == [1.0] * 4
    assert not GainMemory(None, "x").presume(PICKUP, ga)


def test_two_vehicles_are_both_remembered(tmp_path):
    """2026-12-30 (D415): one vehicle fitted into the file. The small car's drives had overwritten the pickup's 0.7-0.9, and in the first
    bend the pickup turned 0.55-0.9x the request."""
    p = tmp_path / "g.json"
    drive(p, PICKUP, 0.75, 120)
    drive(p, SMALL, 1.6, 120)
    for box, gain in ((PICKUP, 0.75), (SMALL, 1.6)):
        ga, mem = GainAdapter(), GainMemory(p, "gta-vcam")
        assert mem.presume(box, ga) and ga.scales[2] == pytest.approx(math.sqrt(gain), abs=0.07)
    drive(p, PICKUP, 0.75, 60)
    assert len(json.loads(p.read_text())["gta-vcam"]) == 2  # the same vehicle again: its entry is updated, none is added


def test_a_file_from_an_earlier_version_is_kept(tmp_path):
    p = tmp_path / "g.json"
    _saved(p, [1.0, 1.0, 1.36, 1.0], SMALL)
    drive(p, PICKUP, 0.75, 120)
    ga, mem = GainAdapter(), GainMemory(p, "gta-vcam")
    assert mem.presume(SMALL, ga) and ga.scales[2] == pytest.approx(math.sqrt(1.36))


def test_the_other_vehicle_gets_its_own_ratio_when_the_presumed_one_was_wrong(tmp_path):
    p = tmp_path / "g.json"
    drive(p, PICKUP, 0.75, 120)
    drive(p, SMALL, 1.6, 120)
    ga, mem = GainAdapter(), GainMemory(p, "gta-vcam")
    assert mem.presume(PICKUP, ga)
    assert any(mem.see(i * 0.5, V, SMALL, ga) for i in range(40))
    assert ga.scales[2] == pytest.approx(math.sqrt(1.6), abs=0.07) and ga.scales[0] == 1.0


def test_only_the_latest_vehicles_are_kept(tmp_path):
    p = tmp_path / "g.json"
    for i in range(GainMemory.keep + 3):
        w = 0.10 * 1.25**i
        drive(p, (0.5 - w / 2, 0.5, 0.5 + w / 2, 0.8), 1.6, 60)
    shapes = [e["shape"] for e in json.loads(p.read_text())["gta-vcam"]]
    assert len(shapes) == GainMemory.keep and shapes == sorted(shapes) and shapes[-1] == pytest.approx(w / 0.3, abs=0.01)
