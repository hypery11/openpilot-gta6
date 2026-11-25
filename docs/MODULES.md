# Where things live

A map for contributors: for each part of the system, the file to change, the settings section that tunes it
(see [CONFIG.md](CONFIG.md)), the tests that cover it, and how to show that your change helps.

Run `scripts/check.sh` before you push. It lints, runs every test and checks the tree the same way CI does.

## The two packages

| Package | What it is | Runs in |
|---|---|---|
| `opgta6/` | The library: simulator, vision, the rpbridge client, control building blocks, and a small built-in driving stack | this repository's Python (`uv run`) |
| `opbridge/` | Makes the game look like a car to openpilot: camera, speed, safety layers, route following | openpilot's Python (`opbridge/run.sh`) |

rpbridge, the Remote Play client, is its own repository. `scripts/get_rpbridge.sh` fetches and builds the pinned
version; `opgta6/protocol.py` and `opgta6/ipc/` speak its protocol.

## opbridge: the openpilot bridge

`opbridge/run.py` builds `GTA6Bridge` from small parts and runs the 100 Hz main loop. Each part is a mixin in
`opbridge/loop/`; `self` is always the bridge, and all state is created in `GTA6Bridge.__init__`.

| To change... | File | Settings | Tests | Show it works with |
|---|---|---|---|---|
| Command-line flags | `opbridge/cli.py` | `[run]` | `tests/test_settings.py` | `opbridge/run.sh --help` |
| Camera thread: game frame → virtual windshield camera → openpilot | `opbridge/loop/camera.py`, `opbridge/frames.py` | `[autopitch]` | `tests/test_opbridge.py` | `opbridge/simtest.sh` lateral numbers |
| Speed and yaw from the video | `opgta6/vision/flow.py`, `opbridge/state.py` | `[route_calib]` | `tests/test_vision_flow.py` | simtest `vest_ratio`, `vest_err_rms` |
| Vision thread: YOLO, lead confirmation, own-car mask | `opbridge/loop/vision.py`, `opbridge/egocar.py`, `opbridge/leadveto.py` | `[ego_finder]`, `[lead_veto]` | `tests/test_opbridge.py` | replay A/B (`run.py --replay`) |
| Emergency braking, parked-obstacle handoff | `opbridge/aeb.py` | `[aeb]` | `tests/test_opbridge.py` | simtest with NPCs (`--npc 12`) |
| Steering and pedals | `opbridge/actuators.py`, `opbridge/steerid.py` | `[pedals]`, `[speed]`, `[steer_id]`, `[gain_adapt]` | `tests/test_opbridge.py` | simtest `lat_rms`, `spd_err_rms_kph` |
| GPS turns, keeping right, route following | `opbridge/turnassist.py`, `opbridge/loop/nav.py`, `opbridge/navinstr.py` | `[turn]`, `[keep]`, `[follow]` | `tests/test_opbridge.py` | Drive Report with turns |
| Getting unstuck (reverse with R3) | `opgta6/control/recovery.py`, `opbridge/loop/stuck.py` | `[recovery]` | `tests/test_recovery.py`, `tests/test_recovery_sim.py` | `tools/recovery_sim.py`, simtest `--sim-args "--block 80,0"` |
| When to engage, wait, give up, reset the camera | `opbridge/loop/gates.py`, `opbridge/loop/drive.py`, `opbridge/supervisor.py` | `[supervisor]`, `[engage]` | `tests/test_settings.py` | simtest, Drive Report |
| Wrong side of the road | `opbridge/wrongway.py` | `[wrong_way]` | `tests/test_opbridge.py` | replay of a wrong-way recording |
| Recording, `run.jsonl`, HUD | `opbridge/loop/recorder.py`, `opbridge/hud.py` | | `tests/test_make_clip.py` | `tools/make_clip.py`, `tools/share_drive.py` |
| Camera geometry per profile | `opbridge/profiles.py` | (restart openpilot) | `tests/test_opbridge.py` | simtest with each profile |
| Changes inside openpilot | `opbridge/patches/*.patch` | | `tests/test_openpilot_*.py` | `scripts/check_openpilot_patches.py`, `scripts/setup_openpilot.sh` on a fresh checkout |

## opgta6: the library

| Area | Files | Tests |
|---|---|---|
| Simulator (same protocol as the console) | `opgta6/sim/` | `tests/test_sim_*.py` |
| rpbridge protocol and IPC client | `opgta6/protocol.py`, `opgta6/ipc/` | `tests/test_ipc.py`, `tests/test_instance.py` |
| Vision: lanes, minimap, detector, rectification, optical flow | `opgta6/vision/` | `tests/test_vision_*.py`, `tests/test_rectify*.py` |
| Control building blocks and the built-in stack | `opgta6/control/`, `opgta6/app/` | `tests/test_control.py`, `tests/test_controlloop_recovery.py`, `tests/test_app_config.py` |
| openpilot model runner | `opgta6/models/` | `tests/test_openpilot_*.py` |
| Frame sources (Remote Play, camera, video) | `opgta6/sources/` | `tests/test_camera_source.py` |

## Tools

| Tool | Use it to |
|---|---|
| `opbridge/simtest.sh` | Score a change in the closed-loop simulator, before and after (`-- --set section.key=value`) |
| `tools/recovery_sim.py` | Score stuck recovery against poles, walls, parked cars and corners in about a second |
| `tools/recovery_stats.py` | Measure stuck recovery on real recordings |
| `tools/share_drive.py` | Turn a recording into clips, a stats card and a Drive Report |
| `tools/make_clip.py` | Cut a clip with openpilot's overlay from a recording |
| `tools/doctor.py` | Check that every piece is installed |
| `python -m opbridge.settings template` | Print every setting with its default and the reason for it |

## Adding something new

- **A new tunable:** add a field with a comment to the component's `XxxConfig` dataclass. If it is a new component,
  register the dataclass in `opbridge/settings.py` (`SECTIONS`) and build the component with `S["section"]` in
  `GTA6Bridge.__init__`. It then appears in `settings template`, hot reloads, and is saved in every run's
  `config.json`.
- **A new behaviour in the bridge:** put it in the mixin it belongs to, or a new one in `opbridge/loop/`, and keep
  the decision logic in a plain class that can be unit-tested without openpilot (like `StuckRecovery` or `Aeb`).
- **A new simulator scenario:** `opgta6/sim/` (for example `--block` in `opgta6/sim/config.py`), then score it with
  `opbridge/simtest.sh --sim-args "..."`.
