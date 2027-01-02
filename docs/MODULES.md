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
| Camera thread: game frame → virtual windshield camera → openpilot; one picture every 50 ms, the road in it moved to that moment (`EvenClock`, `PictureLead`; `picture.even=false` sends the newest picture as it is); the picture is turned by a share of the minimap arrow angle (`camera_turn` in `opbridge/navinstr.py`) | `opbridge/loop/camera.py`, `opbridge/frames.py` | `[autopitch]`, `[picture]` | `tests/test_opbridge.py`, `tests/test_even_pictures.py` | `opbridge/simtest.sh` lateral numbers |
| Speed and yaw from the video | `opgta6/vision/flow.py`, `opbridge/state.py` | `[route_calib]` | `tests/test_vision_flow.py` | simtest `vest_ratio`, `vest_err_rms` |
| Vision thread: YOLO (yolo26m at 960 px: `opgta6/vision/detector.py`; in a process of its own, `opgta6/vision/coreml_worker.py`, because Core ML's Python call would hold up the control loop), own-car mask (the real top of each car, roof lights included, is measured from what stays still while the road moves: `RoofEdge`; a cab or a tailgate alone is never taken for the whole car: `only_part`) | `opbridge/loop/vision.py`, `opbridge/egocar.py` | `[ego_finder]` | `tests/test_opbridge.py`, `tests/test_roof_edge.py`, `tests/test_own_car_part_box.py`, `tests/test_vision_detector.py`, `tests/test_coreml_worker.py` | replay A/B (`run.py --replay`) |
| How high this vehicle's chase camera is (`CameraHeight`): narrow-looking lanes and another car body in the picture mean another vehicle; the speed scale and the virtual camera then change to it. For the next start the height, the place of the own car in the picture and its steering gain are remembered. `camera_height.enabled=false` leaves it to the GPS distance | `opbridge/camheight.py`, `opbridge/loop/calib.py` | `[camera_height]` | `tests/test_camera_height.py` | simtest with a tall camera (`--sim-args "--camera chase:h=5.1,back=15.8,pitch=6.4,hfov=70,tau=0.1"`) |
| Emergency braking (a car that openpilot follows safely is left to openpilot: `Aeb.room`; the lengths of our own car follow the camera height: `own_car_lengths`; our own car ends at its measured roof: `car_box`; above 29 km/h a full brake needs a second sign, openpilot's lead or a box that grows fast: `Aeb.closing`), parked-obstacle handoff | `opbridge/aeb.py` | `[aeb]` | `tests/test_opbridge.py`, `tests/test_aeb_following.py`, `tests/test_own_car_in_pieces.py` | simtest with NPCs (`--npc 12`) |
| Steering and pedals (slow-downs follow the request: `SpeedTracker`; what the pedals do in the game at low speed is measured in `roll_decel` and `self_stop`: a trace of throttle rolls on and never stops, anything less stops the car hard by itself, so `Brake` makes light braking from short releases; the steering gains of the last six vehicles are remembered between drives: `GainMemory`; the car turns as openpilot asks, whatever pulls at it: `TurnLoop`; where the stick starts to act in lane keeping: `lane_edge_below`) | `opbridge/actuators.py`, `opbridge/steerid.py` | `[pedals]`, `[speed]`, `[steer_id]`, `[gain_adapt]`, `[turn_loop]` | `tests/test_turn_loop.py`, `tests/test_opbridge.py`, `tests/test_slowing_down.py`, `tests/test_gain_memory.py` | simtest `lat_rms`, `spd_err_rms_kph` |
| Speed: the middle one of the optical flow, openpilot's own reading and what the pedals make of the last estimate (`SpeedSources`); the road drawn under our own car has no moving texture, so that openpilot's reading does not depend on our estimate; stop lines stay sharp in it (`VirtualCamera._smooth_fill`, `_paint_across`) | `opbridge/state.py`, `opbridge/frames.py` | — | `tests/test_speed_sources.py` | simtest `vest_ratio`, `vest_err_rms` |
| Speed estimate against the GPS distance (`SpeedScaleCalibrator`, which learns only while the optical flow works and stores a slow average for the next drive) and corrected by it many times a second (`RouteSpeed`: the distance on the minimap counts in whole metres, so it is a better speedometer than the picture; without a destination the picture alone is used) | `opbridge/routeodo.py`, `opbridge/loop/nav.py` | `--speed-calib`, `--route-speed` | `tests/test_opbridge.py`, `tests/test_route_speed.py` | — |
| Stop at the destination (`Arrival`): the set speed comes down with the distance left; about 28 m before the pin the route line on the minimap is used up, from there the bridge brakes to a stop in the lane; a distance that lost its last digits in bright light is refused (`_blank_behind`) | `opbridge/arrival.py`, `opbridge/routeodo.py` | `--stop-at-destination` | `tests/test_arrival.py`, `tests/test_route_label_cut.py` | `dest` in `run.jsonl` of a drive to a pin (the simulator has no destination) |
| GPS turns, route following | `opbridge/turnassist.py`, `opbridge/loop/nav.py`, `opbridge/navinstr.py` | `[turn]`, `[follow]` | `tests/test_opbridge.py` | Drive Report with turns |
| Lane changes for the route: the minimap line lies in the lane the game wants, one lane beside us = change over (`LineLane`, `KeepAssist`; the words "keep left/right" count only while the line cannot be read or when both agree); wait while a vehicle is beside us (`alongside`); none if the roads part before it would be over (`LineLane.lasts`) or right before a junction; openpilot itself makes the lane change | `opbridge/turnassist.py`, `opbridge/crossing.py` | `[keep]` | `tests/test_line_lane.py`, `tests/test_keep_left_yellow.py` | `line_lane` and `keep` in `run.jsonl` (the simulator has no minimap) |
| Getting unstuck (reverse with R3) | `opgta6/control/recovery.py`, `opbridge/loop/stuck.py` | `[recovery]` | `tests/test_recovery.py`, `tests/test_recovery_sim.py` | `tools/recovery_sim.py`, simtest `--sim-args "--block 80,0"` |
| When to engage, wait, give up, reset the camera | `opbridge/loop/gates.py`, `opbridge/loop/drive.py`, `opbridge/supervisor.py` | `[supervisor]`, `[engage]` | `tests/test_settings.py` | simtest, Drive Report |
| Wrong side of the road, from a yellow line on our right (`white_paint` drops white lines that only look yellow in the light); the same line first on our left, then on our right = we drove over it (`CrossedLine`); the way back, which never leads to the left (`recovery_path`); no lane change to the left next to a yellow line (`LeftYellow`) | `opbridge/wrongway.py` | `[wrong_way]` | `tests/test_opbridge.py`, `tests/test_yellow_dim.py`, `tests/test_yellow_paint.py`, `tests/test_wrong_side_line_crossed.py`, `tests/test_keep_left_yellow.py` | replay of a wrong-way recording |
| Yellow lines in poor light (`yellow_lines_dim`) and up to 50 m ahead, beyond a junction (`yellow_lines_far`), only as one of two signs: yellow line and GPS line both on our right (`YellowAndLine`) | `opbridge/wrongway.py`, `opbridge/supervisor.py` | `[wrong_way]` | `tests/test_yellow_dim.py`, `tests/test_yellow_far.py`, `tests/test_yellow_and_line.py` | replay on all recordings, look at every hit |
| Wrong carriageway (oncoming traffic on our right) | `opbridge/oncoming.py` | `[oncoming]` | `tests/test_oncoming.py`, `tests/test_oncoming_same_way.py` | replay of recorded vehicle boxes |
| Wrong carriageway (GPS line far to our right, no yellow line on our left: `RouteSide`) | `opbridge/supervisor.py` | | `tests/test_route_side.py` | replay of `route_side` and `ww` in `run.jsonl` |
| No lane in sight: hand over to the GPS line when it lies beside us (`BlindBesideRoute`) or bends away from openpilot's own plan (`BendAway`; the line is in map metres, the plan in real ones, `opbridge/mapscale.py` converts). An announced turn within 15 m is left to `TurnAssist`; "keep left/right" leaves only lines to that side to this rule (`bend_watch`) | `opbridge/supervisor.py` | | `tests/test_blind_beside_route.py`, `tests/test_bend_away.py` | replay on all recordings, look at every hand-over that changes |
| Cross traffic while the bridge drives a turn | `opbridge/crossing.py` | `[crossing]` | `tests/test_crossing.py` | replay of recorded vehicle boxes |
| Red lights: a traffic light the detector sees with a red lamp in it (`red_signal`); stay stopped, go on green or when other traffic drives on. At a start, red lamps do not count while the minimap shows no side road within 45 m (`SideRoad`; known weakness: near a junction a distant red lamp, a STOP sign or a railway signal can still cause a false stop, at a start for at most 35 s, later 60 s). While the bridge follows the route into a turn, openpilot's wish to stop counts too (`CrawlStop.model_wish`) | `opbridge/redlight.py`, `opbridge/sideroad.py`, `opbridge/supervisor.py` | | `tests/test_red_signal.py`, `tests/test_start_side_road.py`, `tests/test_red_light_stop.py`, `tests/test_red_hold_sum.py`, `tests/test_start_hold_passing.py`, `tests/test_stop_at_lights.py` | replay, look at every hold |
| Too few pictures for openpilot (busy computer) | `opbridge/picrate.py` | | `tests/test_picrate.py` | |
| Low-fuel light, empty tank | `opbridge/fuel.py` | | `tests/test_fuel.py` | |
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
