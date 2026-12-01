"""Game-only compensations must stay out of the simulator.

2026-12-01: the README's simulator test (opbridge/simtest.sh simgta-vcam --e2e 3) left the road at 16 km/h. Two
GTA6 workarounds ran against the simulator: the left-stick deadzone compensation (the simulator's stick has none, so
every small steering command became a large one) and the right-stick nudge for the game's cutscene camera (the
simulator has no GTA HUD, so it fired every 6 s and swung the camera).
"""

from types import SimpleNamespace

from opbridge.cli import GAME_DEADZONE, build_parser, game_deadzone
from opbridge.loop.drive import DriveMixin


def test_deadzone_default_depends_on_the_profile():
    assert game_deadzone(None, sim=False) == GAME_DEADZONE
    assert game_deadzone(None, sim=True) == 0.0


def test_explicit_deadzone_wins_on_any_profile():
    assert game_deadzone(0.1, sim=True) == 0.1
    assert game_deadzone(0.0, sim=False) == 0.0


def test_parser_leaves_the_deadzone_to_the_profile():
    assert build_parser().parse_args(["--live"]).game_deadzone is None


def _loop(sim: bool) -> SimpleNamespace:
    # HUD unseen for 10 s, frames still arriving: the state that triggers the cutscene-camera nudge in the game
    return SimpleNamespace(args=SimpleNamespace(drive=True), profile=SimpleNamespace(sim=sim),
                           hud_seen_t=0.0, motion_wall_t=10.0, idle_wake_t=-100.0)


def test_cutscene_nudge_fires_in_the_game():
    assert DriveMixin._wake_rx(_loop(sim=False), 10.0) != 0


def test_cutscene_nudge_never_fires_in_the_simulator():
    assert DriveMixin._wake_rx(_loop(sim=True), 10.0) == 0
