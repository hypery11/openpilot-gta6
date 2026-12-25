"""Starting with the game paused on its map (opbridge/mapstart.py): the map is closed only when openpilot has output."""

from opbridge.mapstart import MapStart


def drive(ms, game, s, t0=100.0, model_from=3.0, ready_from=3.0):
    """game: {"map": bool, "closes": presses of circle it takes}. Returns [(t, button)] for every change of the button."""
    out, last, t, held = [], None, 0.0, False
    while t < s and ms.waiting:
        b = ms.update(t0 + t, t >= model_from, t >= ready_from, not game["map"])
        if b == "close" and not held:
            game["closes"] -= 1
        if held and b != "close" and game["closes"] <= 0:
            game["map"] = False
        assert not (b == "handbrake" and game["map"]), "cross on the map sets a destination"
        held = b == "close"
        if b != last:
            out.append((round(t, 2), b))
            last = b
        t += 0.01
    return out, t


def test_waits_for_the_model_then_closes_the_map_once():
    ms = MapStart()
    out, t = drive(ms, {"map": True, "closes": 1}, 30)
    assert [b for _, b in out] == ["", "close", "", "handbrake", ""] and ms.state == "done" and ms.presses == 1
    assert 3.9 < out[1][0] < 4.2, "one second of model output, no more"
    assert t - out[1][0] < 1.5, "the game runs only this long before the drive begins"


def test_presses_again_when_the_map_stays_open_then_gives_up():
    ms = MapStart()
    out, _ = drive(ms, {"map": True, "closes": 2}, 30)
    assert ms.state == "done" and [b for _, b in out].count("close") == 2
    ms = MapStart()
    out, _ = drive(ms, {"map": True, "closes": 99}, 30)
    assert ms.state == "failed" and [b for _, b in out].count("close") == 2


def test_no_output_from_openpilot_leaves_the_game_paused():
    ms = MapStart()
    out, t = drive(ms, {"map": True, "closes": 1}, 200, model_from=1e9)
    assert ms.state == "failed" and [b for _, b in out] == [""] and 89 < t < 91


def test_not_engageable_does_not_wait_for_ever():
    ms = MapStart()
    out, _ = drive(ms, {"map": True, "closes": 1}, 60, ready_from=1e9)
    assert ms.state == "done" and 8.5 < out[1][0] < 9.5


def test_game_not_paused_presses_nothing_but_the_handbrake():
    ms = MapStart()
    out, _ = drive(ms, {"map": False, "closes": 0}, 30)
    assert ms.state == "done" and ms.presses == 0 and "close" not in [b for _, b in out]


def test_no_picture_yet_is_not_the_map():
    ms = MapStart()
    for i in range(2000):
        assert ms.update(100 + i * 0.01, True, True, None) == ""
    assert ms.state == "wait"


def test_off_by_default():
    from opbridge.cli import build_parser

    assert build_parser("").parse_args(["--live"]).start_from_map is False
    ms = MapStart(state="done")
    assert not ms.waiting and ms.update(1.0, True, True, False) == ""
