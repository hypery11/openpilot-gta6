"""At a standstill openpilot's lead is never hidden (2026-12-20, D72): a moped waited 9.6 m ahead at a red light, openpilot
was 0.99 sure, YOLO did not know it in the dark -> hidden as a "virtual-camera seam" -> openpilot drove off into it."""
from opbridge.cli import build_parser
from opbridge.leadveto import LeadVeto


def run(lead, v_ego, s=3.0):
    lv = LeadVeto()
    return max(lv.update(0.1 * i, lead, v_ego, 0.1 * i, None) for i in range(int(s * 10)))


def test_openpilots_leads_are_trusted_by_default():
    """2026-12-20: 10 of 10 leads hidden in the low car while openpilot drove were real obstacles."""
    assert build_parser().parse_args(["--live"]).lead_veto == "off"
    assert build_parser().parse_args(["--live", "--lead-veto", "on"]).lead_veto == "on"


def test_lead_is_kept_while_we_stand():
    assert run((9.6, -0.1, 0.02, 0.99), 0.0) == 0.0
    assert run((9.6, -0.1, 0.3, 0.8), 0.6) == 0.0


def test_seam_that_moves_with_us_is_still_hidden():
    assert run((11.5, 0.4, 5.0, 0.8), 5.0) > 0.0
    assert run((11.5, 0.4, 1.6, 0.8), 1.5) > 0.0


def test_hiding_ends_when_we_stop():
    lv = LeadVeto()
    for i in range(10):
        x = lv.update(0.1 * i, (11.5, 0.0, 2.0, 0.8), 2.0, 0.1 * i, None)
    assert x > 0.0
    assert lv.update(1.1, (11.5, 0.0, 0.2, 0.8), 0.2, 1.1, None) == 0.0
