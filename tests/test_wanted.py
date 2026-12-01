"""Wanted-level detection (tools/wanted.py)."""

import numpy as np


def test_wanted_detector_on_saved_hud_frames():
    """Wanted-level detection (tools/wanted.py): a solid white star, two hollow grey stars (police searching) and hollow stars on a bright sky must all be detected;
    the most star-like non-wanted frame (highest contour score among 1,213 saved frames, 0.41) must not be misdetected."""
    from conftest import game_frame
    from tools.wanted import is_wanted

    for name, want in (("wanted_one_white_star.jpg", True), ("wanted_two_grey_stars.jpg", True),
                       ("wanted_hollow_star_bright_sky.jpg", True), ("not_wanted_hard_negative.jpg", False)):
        assert is_wanted(game_frame(name)) == want, name


def test_drawn_star_template_matches_itself_and_not_a_blank_hud():
    """The star template is drawn in code (no game asset): a frame with that star at the first slot is wanted,
    an empty dark HUD corner is not."""
    import cv2

    from tools.wanted import STAR0, is_wanted, star_template

    frame = np.full((1080, 1920, 3), 30, np.uint8)
    assert not is_wanted(frame)
    t = np.clip(star_template(bg=30, fg=220), 0, 255).astype(np.uint8)
    th, tw = t.shape
    x0, y0 = STAR0[0] - tw // 2, STAR0[1] - th // 2
    frame[y0:y0 + th, x0:x0 + tw] = cv2.cvtColor(t, cv2.COLOR_GRAY2BGR)
    assert is_wanted(frame)
