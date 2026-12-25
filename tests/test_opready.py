"""Waiting for openpilot to finish the previous drive (opbridge/opready.py)."""
from types import SimpleNamespace as NS

from opbridge.opready import busy_with, wait_until_ready


class FakeSM:
    """Plays a timeline: each entry is (from t, started or None = no deviceState, modeld running or None = no managerState)."""

    def __init__(self, timeline):
        self.t, self.timeline = 0.0, timeline
        self.recv_time = {"deviceState": 0.0, "managerState": 0.0}
        self.msg = {"deviceState": NS(started=False), "managerState": NS(processes=[])}

    def update(self, ms):
        self.t += ms / 1000
        _, started, modeld = [x for x in self.timeline if x[0] <= self.t][-1]
        if started is not None:
            self.recv_time["deviceState"], self.msg["deviceState"] = self.t, NS(started=started)
        if modeld is not None:
            self.recv_time["managerState"], self.msg["managerState"] = self.t, NS(processes=[NS(name="modeld", running=modeld)])

    def __getitem__(self, name):
        return self.msg[name]


def _wait(timeline, **kw):
    sm, said = FakeSM(timeline), []
    return wait_until_ready(sm, clock=lambda: sm.t, say=said.append, **kw), sm.t, said


def test_a_quick_restart_waits_for_the_old_model_process():
    # measured 2026-12-19: offroad after 4.8 s, modeld gone after 25.3 s
    ok, t, said = _wait([(0, True, True), (4.8, False, True), (25.3, False, False)])
    assert ok and 25.3 <= t < 25.6 and len(said) == 3


def test_an_idle_openpilot_costs_no_time_and_says_nothing():
    ok, t, said = _wait([(0, False, False)])
    assert ok and t < 0.5 and not said


def test_without_openpilot_the_bridge_goes_on():
    ok, t, said = _wait([(0, None, None)])
    assert ok and 2.0 < t < 2.5 and not said


def test_a_silent_manager_means_still_stopping():
    ok, t, _ = _wait([(0, False, None), (20, False, False)])
    assert ok and 20 <= t < 20.5


def test_gives_up_loudly():
    ok, t, said = _wait([(0, True, True)], limit_s=10)
    assert not ok and t < 10.5 and "WARNING" in said[-1]


def test_other_processes_do_not_matter():
    sm = FakeSM([(0, False, False)])
    sm.update(100)
    sm.msg["managerState"] = NS(processes=[NS(name="deleter", running=True)])
    assert busy_with(sm) == ""
