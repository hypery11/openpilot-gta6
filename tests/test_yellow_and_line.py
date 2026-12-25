"""Yellow line and GPS line both on our right = wrong side of the road (opbridge/supervisor.py: YellowAndLine)."""
import pytest

from opbridge.supervisor import YellowAndLine
from opbridge.wrongway import WrongWay, YellowLine


def _run(yellow, shift=-2.7, v=0.0, holding=True, n=80, step=0.05):
    """-> seconds until the hand-over; yellow, shift: value or function of the time"""
    rule = YellowAndLine()
    at = lambda x, t: x(t) if callable(x) else x  # noqa: E731
    return next((round(i * step, 2) for i in range(n)
                 if rule.update(100.0 + i * step, at(yellow, i * step), at(shift, i * step), v, holding)), None)


def test_a_second_of_both_signs_is_enough_standing_or_driving():
    assert _run([-2.3]) == pytest.approx(1.05, abs=0.06)
    assert _run([-2.3], v=8.0) == pytest.approx(1.05, abs=0.06)


def test_a_yellow_line_that_comes_and_goes_still_counts():
    """D22, 25-31 s: read for about 1.2 s, gone for 0.3 s, and so on"""
    assert _run(lambda t: [-2.3] if t % 0.6 < 0.4 else []) < 2.0


@pytest.mark.parametrize("kw", [
    dict(yellow=[]),
    dict(yellow=[-2.3], shift=None),
    dict(yellow=[-2.3], shift=-0.8),  # GPS line about where we drive
    dict(yellow=[-2.3], shift=3.0),
    dict(yellow=[-5.0]),  # another road
    dict(yellow=[-2.3, 1.8]),  # turn lane in the middle: yellow on both sides
    dict(yellow=[2.0]),
    dict(yellow=[-2.3], v=14.0),
    dict(yellow=[-2.3], holding=False),
    dict(yellow=lambda t: [-2.3] if t % 1.0 < 0.2 else []),  # now and then
])
def test_no_hand_over(kw):
    assert _run(**kw) is None


def test_confirmed_wrong_side_ends_like_any_other():
    ww = WrongWay()
    ww.update(0.0, [])
    ww.confirm()
    assert ww.update(0.1, []) and ww.update(5.0, [])  # not seen for a while: still crossing
    left = [YellowLine(2.0, 0.0, 300)]
    assert ww.update(6.0, left) and not ww.update(8.1, left)
