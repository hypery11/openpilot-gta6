"""tools/share_drive.py：一趟的統計數字、成績卡、貼文、設定檔。"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import share_drive as sd  # noqa: E402


def _run(tmp_path, rows):
    d = tmp_path / "opbridge_20990101_000000"
    d.mkdir()
    (d / "run.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (d / "args.json").write_text(json.dumps({"profile": "gta-vcam"}))
    return d


def test_stats_count_distance_engagement_and_the_longest_stretch(tmp_path):
    rows = []
    t = 0.0
    # 60 s 由 openpilot 開 10 m/s、解除 10 s（自己開 10 m/s）、再 30 s 由 openpilot 開；中間脫困兩次
    for k in range(1000):
        active = k < 600 or k >= 700
        rows.append({"t": t, "v_ego": 10.0, "active": active, "rec_count": 2 if k > 800 else 0})
        t += 0.1
    s = sd.drive_stats(_run(tmp_path, rows))
    assert s.km == pytest.approx(1.0, abs=0.01)
    assert s.engaged_km == pytest.approx(0.9, abs=0.01)
    assert s.engaged_pct == pytest.approx(90.0, abs=1.0)
    assert s.longest_km == pytest.approx(0.6, abs=0.01) and s.longest_min == pytest.approx(1.0, abs=0.02)
    assert s.disengagements == 1 and s.recoveries == 2 and s.top_kph == pytest.approx(36.0)


def test_card_post_and_report_render_without_video(tmp_path):
    d = _run(tmp_path, [{"t": i * 0.1, "v_ego": 8.0, "active": True, "rec_count": 1} for i in range(300)])
    cfg = sd.ShareConfig(watermark="demo · open source", url="github.com/x/demo")
    stats = sd.drive_stats(d)
    im = sd.card(cfg, stats, None)
    assert im.size == sd.CARD
    post = sd.post_text(cfg, stats)
    assert "github.com/x/demo" in post and "#openpilot" in post and "not affiliated" in post
    rep = sd.report_md(d, stats)
    assert "| Distance |" in rep and "gta-vcam" in rep


def test_share_config_rejects_unknown_keys(tmp_path):
    p = tmp_path / "share.toml"
    p.write_text('[share]\nwatermrk = "x"\n')
    with pytest.raises(SystemExit, match="unknown key share.watermrk"):
        sd.load_config(p)
    p.write_text('[share]\nwatermark = "x"\nhashtags = ["a", "b"]\n')
    c = sd.load_config(p)
    assert c.watermark == "x" and c.hashtags == ("a", "b")
