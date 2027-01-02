# openpilot-gta6 Architecture and Interface Specification

> This document is the contract between modules. Change it here before changing an interface.

## Two variants

| Variant | Video source | Control output |
|---|---|---|
| Remote Play | `rpbridge` decodes the PS5 Remote Play stream → shared memory `/rpb_frames` (NV12) | `rpbridge` → PS5 (Remote Play controller channel) |
| Camera | The MacBook's built-in camera films the TV (AVFoundation) → ArUco rectification to a "screen image" | Same as above (`rpbridge --no-video`) |

No hardware adapters are used.

## Processes

```
rpbridge (C, libchiaki) ── shared memory /rpb_frames (NV12) ──► opgta6.app.drive (Python)
   ▲  UDP 127.0.0.1:47001 commands (rpb_cmd_t)                         │
   └───────────────────────────────────────────────────────────────────┘
   └── UDP 127.0.0.1:47002 telemetry (rpb_telem_t, ~100 Hz) ──► opgta6.app.drive
opgta6.sim: a full drop-in replacement for rpbridge (same shared memory and UDP protocol), for development without a PS5.
```

- `opbridge/run.py` is the other driver on the same shared memory and UDP ports. It runs in openpilot's venv, feeds the frames to a real openpilot (started with `opbridge/launch_op.sh`) and turns openpilot's actuators into controller commands. `opgta6.app.drive` runs its own perception and controllers in one process (the openpilot driving model runs in-process through `opgta6/models/openpilot.py`).
- Protocol definition: rpbridge's `include/rpb_protocol.h` (C; `bridge/include/` in this folder) and `opgta6/protocol.py` (Python). The two must match.
- Shared memory read/write: `opgta6/ipc/shm.py` (`FrameRingReader`, `FrameRingWriter`).
- UDP: `opgta6/ipc/udp.py` (`CommandSender`, `TelemetryReceiver`, `CommandReceiver`, `TelemetrySender`).
- One controller at a time: `CommandSender(claim=NAME)` takes the per-port controller lock and asks the previous controller to exit (`opgta6/ipc/instance.py`). Read-only tools (viewers, `tools/watch.py`) do not claim and do not bind the telemetry port.
- Tools that talk to the bridge take the names and ports as arguments (`--shm NAME --cmd-port N --telem-port N`, or the `[bridge]` section for tools that load `configs/*.toml`), so tests can use non-default values without interfering with each other or with a live bridge. A few operator tools (`tools/pad.py`, `tools/turn_to_route.py`) always use the defaults.

## Common conventions

- Time: `time.monotonic_ns()`; on the C side `clock_gettime_nsec_np(CLOCK_UPTIME_RAW)` (verified to be the same clock).
- Ego coordinates: x forward, y left (meters); angles and curvature are positive for left turns (rad, 1/m).
- Image coordinates: u right, v down (pixels); normalized coordinates 0..1.
- Controller (chiaki/SDL convention): negative `lx` = left, negative `ly` = up; triggers 0..255.
- Inside the control layer: `steer ∈ [-1, 1]` (+1 = stick fully right), `throttle ∈ [0, 1]` (R2), `brake ∈ [0, 1]` (L2).
- Default frame size is 1280×720 (simulator) or 1920×1080 (Remote Play 1080p); modules always set ROIs in normalized coordinates.
- Code comments, documentation and identifiers are in English.

## Types

- `Frame` (`opgta6/types.py`): `seq, t_capture_ns, width, height, fmt (FMT_NV12|FMT_BGR24), data, source`; `bgr()`, `gray()`, `nv12()`.
- `FrameSource` (`opgta6/types.py`): `start()`, `read(timeout_s) -> Frame | None` (a frame newer than the last one), `stop()`, `name`.
- `Plan` (`opgta6/plan.py`): the driving plan after perception fusion (curvature, path, lateral offset, heading error, v_est, lead distance/TTC, emergency braking…).

## Python modules

| Module | Main classes | Responsibility |
|---|---|---|
| `opgta6/sources/remoteplay.py` | `ShmSource` | Reads `/rpb_frames` |
| `opgta6/sources/camera.py` | `CameraSource` | AVFoundation camera capture |
| `opgta6/sources/video.py` | `VideoFileSource` | Recording playback |
| `opgta6/vision/rectify.py` | `ScreenRectifier` | ArUco → homography → screen image; back-projects the overlay |
| `opgta6/vision/minimap.py` | `MinimapRoute` | Minimap GPS route → heading error, upcoming turns |
| `opgta6/vision/detector.py` | `ObjectDetector`, `LeadTracker` | YOLO (Core ML) → lead cars, pedestrians, traffic lights; TTC |
| `opgta6/vision/coreml_worker.py` | `CoreMLWorker` | runs one Core ML model in its own process, so that waiting for it never stops the control loop |
| `opgta6/vision/flow.py` | `FlowSpeedEstimator` | Optical flow → speed and yaw-rate estimates |
| `opgta6/vision/lanes.py` | `LaneDetector` | Classical lane lines → lateral offset, heading, curvature |
| `opgta6/models/openpilot.py` | `OpenpilotDriver` | openpilot driving model → curvature, acceleration, path, lane lines |
| `opgta6/control/*` | `LateralController`, `LongitudinalController`, `Engagement` | Control and state machine |
| `opgta6/app/drive.py` | — | Main loop, UI, recording |
| `opgta6/sim/` | — | Simulator (fake bridge) |
| `opbridge/` | — | Adapter that lets a real openpilot drive (see `opbridge/run.py`) |

Each perception module provides `process(...) -> XxxResult` (a dataclass) and `draw(img_bgr, result)` (debug overlay).

## Simulator HUD and camera defaults

The perception modules' default values must match these.

- Minimap: rounded rectangle at the bottom left of the screen, normalized range x ∈ [0.015, 0.175], y ∈ [0.73, 0.97]; rotates heading-up;
  the player arrow is at (0.5, 0.62) inside the minimap rectangle; the GPS route is pink RGB(255, 64, 200), line width about 1.2% of the screen height;
  1 pixel (on a 1280×720 screen) is about 1.5 meters. The GTA6 minimap settings (tuned with `tools/minimap_tune.py`) are in `configs/minimap_gta6.json`.
- Chase camera: 6.0 m behind the car, 2.2 m above ground, 8° pitch down, 70° horizontal FOV; the ego car is drawn at the bottom center of the screen.
  The measured GTA6 chase-camera geometry (9.6 m behind, 3.1 m above ground, 9.3° pitch) is in `configs/local.toml` and `configs/sim_gta.toml`.
- Hood camera (optional): 1.2 m above ground, at the front of the car, 0° pitch, 60° horizontal FOV.

## Safety rules

- Use only in single-player story mode.
- Button allowlist: rpbridge masks the buttons in autopilot commands with `--allow-buttons` (rpbridge's own default is 0, all blocked).
  `scripts/run_bridge.sh` passes `--allow-buttons 0x48ff` (override with `OPGTA6_ALLOW_BUTTONS`): cross, circle, square, triangle,
  the four d-pad directions, R3 and the touchpad. L1, R1, L3, Create, Options and PS stay blocked.
- What the driving loop sends: left stick X (steering), R2 (throttle), L2 (brake, and reverse when stopped), short right-stick X nudges
  to bring the camera back from the idle cinematic view, and R3. R3 is held for 0.4 s to snap the chase camera back behind the car,
  held while reversing out when stuck so the camera looks back (`[recovery] look_back`), and used to look back for a GPS route that is
  out of view. The other allowed buttons are for manual control from the Mac (`tools/pad.py`: the map, waypoints, getting into a
  car).
- Bridge side: a command older than 100 ms (`--watchdog-ms`) is ignored → the physical controller or neutral takes over; any clear human
  input (sticks, triggers or buttons past the threshold) takes over immediately and holds for 500 ms after the last input. Exception:
  pressing only R2 is merged into the autopilot command (R2 = the larger of the two, L2 released) and does not count as an override
  (`--no-merge-gas` turns this off). The Create button is intercepted by default (`--intercept-buttons 0x2000`): it is not sent to the
  PS5 and does not count as human input, so it can serve as the double-press engage gesture in assist mode. A command with the
  ESTOP flag never reaches the console.
- Keep-awake: when the output has been neutral for 180 s (`--keepalive-s`), rpbridge wiggles the left stick slightly so the PS5 does not
  go to sleep; it presses no buttons, and any real input cancels it.
- Python side (`opgta6.app.drive`, `[safety]` in `configs/default.toml`): perception dropout > 0.25 s releases the throttle,
  > 0.75 s brakes gently to a stop, > 3 s disengages.
