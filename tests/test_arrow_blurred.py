"""The minimap arrow is almost an equilateral triangle: in blurred or noisy pictures it must not be read 120° wrong
(2026-12-19: -22° was read as +95° while following the route, and every wrong reading pressed R3)."""
import cv2
import numpy as np

from opbridge.navinstr import ARROW_C, ARROW_OUTLINE, arrow_heading


def _frame(deg: float, seed: int, smear_deg: float = 10.0, noise: float = 18.0, soft_px: float = 0.8) -> np.ndarray:
    """Night arrow turned by deg, smeared over smear_deg (video compression while the camera turns), with noise."""
    k = 8
    acc = np.zeros((40 * k, 40 * k), np.float32)
    for d in np.linspace(deg - smear_deg / 2, deg + smear_deg / 2, 5):
        a = np.radians(d)
        p = np.array([(x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)) for x, y in ARROW_OUTLINE])
        im = np.full((40 * k, 40 * k), 70, np.uint8)
        cv2.circle(im, (20 * k, 20 * k), 9 * k, 45, -1)
        cv2.fillPoly(im, [np.round((p + 20.0) * k).astype(np.int32)], 245)
        acc += im / 5.0
    small = cv2.resize(cv2.GaussianBlur(acc, (0, 0), soft_px * k), (40, 40), interpolation=cv2.INTER_AREA)
    small = np.clip(small + np.random.default_rng(seed).normal(0.0, noise, small.shape), 0, 255).astype(np.uint8)
    f = np.full((1080, 1920, 3), 60, np.uint8)
    x, y = int(round(ARROW_C[0])) - 20, int(round(ARROW_C[1])) - 20
    f[y:y + 40, x:x + 40] = small[..., None]
    return f


def _errors(read, **blur) -> tuple[int, int, int]:
    """(readings, more than 40° wrong, unreadable) over all directions."""
    n = bad = none = 0
    for i, deg in enumerate(range(-180, 180, 5)):
        got = read(_frame(deg, i, **blur))
        if got is None:
            none += 1
            continue
        n += 1
        bad += abs((got - deg + 180.0) % 360.0 - 180.0) > 40.0
    return n, bad, none


def test_very_noisy_arrow_is_unreadable_rather_than_120_degrees_wrong():
    n, bad, _ = _errors(arrow_heading)  # the mirror-axis method read 29 of these 72 wrong
    assert bad == 0 and n > 0


def test_slightly_blurred_arrow_is_always_read():
    # as sharp as the real pictures: lead over the next direction about 0.036
    n, bad, none = _errors(arrow_heading, smear_deg=6.0, noise=5.0, soft_px=0.45)
    assert (n, bad, none) == (72, 0, 0)
