"""模擬器命令列：python -m opgta6.sim 跑完印摘要、Ctrl-C 正常結束、參數檢查、結束後清掉共享記憶體。

使用 shm "opgta6_sim_test" 與埠 47201/47202/47203（不用預設值）。
"""

import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from opgta6.ipc.shm import FrameRingReader
from opgta6.sim.testing import exclusive_resource

ROOT = Path(__file__).resolve().parents[1]
ARGS = ["--shm", "opgta6_sim_test", "--cmd-port", "47201", "--telem-port", "47202", "--gt-port", "47203"]


@pytest.fixture(scope="module", autouse=True)
def _serialize():
    # 同一台機器上可能有別人也在跑整套測試：用檔案鎖排隊（共用 opgta6_sim_test 與 47201–47203）
    with exclusive_resource("opgta6_sim_test"):
        yield


def _run(extra, **kw):
    return subprocess.run([sys.executable, "-m", "opgta6.sim", *ARGS, *extra], capture_output=True, text=True, cwd=ROOT, **kw)


def test_cli_duration_prints_summary_and_cleans_up():
    r = _run(["--duration", "2", "--quiet", "--npc", "2", "--res", "640x360", "--camera", "hood"], timeout=90)
    assert r.returncode == 0, r.stderr
    out = r.stdout
    print(out)
    for key in ("結束摘要", "行駛距離", "平均速度", "橫向誤差", "路外", "渲染"):
        assert key in out
    assert not FrameRingReader("opgta6_sim_test").open()  # 結束時已 unlink


def test_cli_sigint_exits_cleanly():
    p = subprocess.Popen([sys.executable, "-m", "opgta6.sim", *ARGS, "--npc", "0"], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        time.sleep(4.0)
        p.send_signal(signal.SIGINT)
        out, err = p.communicate(timeout=30)
    finally:
        if p.poll() is None:
            p.kill()
    assert p.returncode == 0, err
    assert "opgta6.sim：1280x720 chase" in out and "結束摘要" in out


def test_cli_rejects_bad_args():
    assert _run(["--veh", "no_such_param=1"], timeout=60).returncode == 2
    assert _run(["--res", "641x360"], timeout=60).returncode == 2
    h = _run(["--help"], timeout=60)
    assert h.returncode == 0
    for flag in ("--res", "--camera", "--input-delay-ms", "--pipeline-delay-ms", "--game-fps", "--shm", "--cmd-port",
                 "--telem-port", "--gt-port", "--show", "--seed", "--npc"):
        assert flag in h.stdout
