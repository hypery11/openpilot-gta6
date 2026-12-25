"""Single controller: when a new control program starts, the old one is asked to exit (no more "port held by the old program")."""

import subprocess
import sys
import textwrap
import time

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
PORT = 47977  # test-only port; doesn't touch the real 47001/47002


def _spawn_controller(name: str) -> subprocess.Popen:
    code = textwrap.dedent(f"""
        import sys, time, signal
        sys.path.insert(0, {str(ROOT)!r})
        signal.signal(signal.SIGINT, signal.default_int_handler)  # tests started with "&" from a script inherit "ignore SIGINT"
        from opgta6.ipc.udp import CommandSender, TelemetryReceiver
        tx = CommandSender(port={PORT}, claim={name!r})
        rx = TelemetryReceiver(port={PORT + 1}, takeover=True).start()
        print("ready", flush=True)
        try:
            while True:
                time.sleep(0.05)
        except KeyboardInterrupt:
            print("graceful", flush=True)
    """)
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    for _ in range(5):  # on takeover it first prints "[instance] stopping previous controller …"
        if p.stdout.readline().strip() == "ready":
            return p
    raise AssertionError("controller did not become ready")


def test_new_controller_takes_over_from_old_one():
    old = _spawn_controller("old")
    new = _spawn_controller("new")  # first asks the old one to exit (SIGINT), then binds the same telemetry port
    try:
        old.wait(timeout=10)
        assert old.returncode is not None
        assert "graceful" in old.stdout.read()  # the old one got SIGINT and shut down cleanly, it wasn't killed hard
        assert new.poll() is None
    finally:
        for p in (old, new):
            if p.poll() is None:
                p.kill()


def test_monitor_without_takeover_does_not_kill_controller():
    import pytest

    from opgta6.ipc.udp import TelemetryReceiver

    ctl = _spawn_controller("ctl")
    try:
        with pytest.raises(OSError):
            TelemetryReceiver(port=PORT + 1)  # a monitoring tool (takeover=False) raises if it can't bind
        time.sleep(0.3)
        assert ctl.poll() is None  # the control program is still alive
    finally:
        ctl.kill()


def test_bridge_and_sim_are_never_treated_as_controllers():
    from opgta6.ipc.instance import is_controller_cmdline

    assert not is_controller_cmdline("/Volumes/My Drive/project/bridge/build/rpbridge run --wake --allow-buttons 0x58ff")
    assert not is_controller_cmdline("/opt/homebrew/bin/python3 -m opgta6.sim --port 47001")
    assert not is_controller_cmdline("python -m pytest tests/test_ipc.py")
    assert is_controller_cmdline("/opt/homebrew/.../Python -m opgta6.app.drive --config configs/local.toml")
    assert is_controller_cmdline("/home/x/.venv/bin/python tools/pad.py press r3")
    assert not is_controller_cmdline("/bin/zsh -c something in openpilot-gta6")


def test_claiming_the_command_port_does_not_touch_its_listener():
    """When a control program takes control, it must not shut down the program bound to the command port (the bridge)."""
    import subprocess as sp

    code = (
        "import socket, time\n"
        f"s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.bind(('127.0.0.1', {PORT + 2}))\n"
        "print('ready', flush=True)\n"
        "time.sleep(30)\n"
    )
    listener = sp.Popen([sys.executable, "-c", code], stdout=sp.PIPE, text=True)
    try:
        assert listener.stdout.readline().strip() == "ready"
        from opgta6.ipc.udp import CommandSender

        tx = CommandSender(port=PORT + 2, claim="test-claim")
        time.sleep(0.5)
        assert listener.poll() is None  # the program listening on the command port (the bridge's role) is still alive
        tx.close()
    finally:
        listener.kill()


def test_rpbridge_checkout_path_does_not_block_its_examples():
    """Only the rpbridge binary is exempt, not every program that lives under a folder called rpbridge."""
    from opgta6.ipc.instance import is_controller_cmdline

    assert is_controller_cmdline("/opt/src/rpbridge/.venv/bin/python examples/stick_test.py --seconds 4")
    assert not is_controller_cmdline("/opt/src/rpbridge/build/rpbridge selftest --fps 60")
    assert not is_controller_cmdline("/usr/bin/python3 -m rpbridge_client.shm")


def test_opbridge_is_a_controller():
    from opgta6.ipc.instance import is_controller_cmdline

    assert is_controller_cmdline("/Volumes/opdev/openpilot/.venv/bin/python /x/openpilot-gta6/opbridge/run.py --live --drive")
