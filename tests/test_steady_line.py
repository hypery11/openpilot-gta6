"""One steady lane line lifts the unmarked speed cap (opbridge/supervisor.py: SteadyLine); 2026-12-23, D156."""
from opbridge.supervisor import SteadyLine

DT = 0.05


def _run(probs, seconds=4.0):
    s, out = SteadyLine(), []
    for k in range(int(seconds / DT)):
        left, right = probs(k)
        out.append(s.update(k * DT, left, right))
    return out


def test_double_yellow_and_a_kerb_counts_after_about_a_second():
    """D156's street: left (double yellow) 0.47, right (kerb, no paint) 0.08"""
    out = _run(lambda k: (0.47, 0.08))
    assert not any(out[: int(0.6 / DT)])
    assert all(out[int(1.2 / DT):])


def test_single_frames_on_a_dirt_track_do_not_count():
    """D144's gravel and dirt track: one line >= 0.3 in 0.7 % of the frames, single frames, max 0.43"""
    assert not any(_run(lambda k: (0.43 if k % 40 == 0 else 0.02, 0.01), seconds=20.0))


def test_a_flickering_line_does_not_count():
    assert not any(_run(lambda k: (0.35 if k % 2 else 0.1, 0.05), seconds=10.0))


def test_it_lets_go_when_the_line_is_gone():
    out = _run(lambda k: (0.5, 0.0) if k * DT < 3.0 else (0.05, 0.0), seconds=6.0)
    assert out[int(2.9 / DT)] and not out[-1]
