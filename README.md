<p align="center">
  <img src="docs/img/logo.svg" alt="openpilot-gta6 logo" width="96">
</p>

<h1 align="center">openpilot-gta6</h1>

<p align="center">
  <b>openpilot drives a console game, from the video alone.</b><br>
  The open-source driver-assistance software from comma.ai, connected to a PS5 Remote Play stream on an Apple-silicon Mac.<br>
  No mods, no game files, no memory reading: it sees what you see and moves the stick and the triggers.
</p>

<p align="center">
  <a href="https://github.com/hypery11/openpilot-gta6/actions"><img alt="CI" src="https://github.com/hypery11/openpilot-gta6/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="macOS Apple silicon" src="https://img.shields.io/badge/macOS-Apple%20silicon-black">
  <img alt="openpilot" src="https://img.shields.io/badge/openpilot-pinned%20%2B%20patches-34d399">
  <img alt="License" src="https://img.shields.io/badge/license-AGPL--3.0-blue">
  <a href="https://github.com/hypery11/openpilot-gta6/discussions"><img alt="Discussions" src="https://img.shields.io/badge/discussions-join-8b5cf6"></a>
</p>

<!-- Drive videos are GitHub attachments (game footage never goes into git): media/hero/hero_bridge.mp4, hero_sunset.mp4 -->
https://github.com/user-attachments/assets/bf499cb3-7b5d-481d-9fdc-d906c2efdd55

<p align="center">
  <a href="#try-it-without-a-console">Try it without a console</a> · <a href="#quick-start">Quick start</a> ·
  <a href="#how-it-works">How it works</a> · <a href="#share-your-drive">Share your drive</a> ·
  <a href="#status-v011-on-openpilot-10">Status</a> · <a href="CONTRIBUTING.md">Contribute</a> · <a href="README.zh-TW.md">中文</a>
</p>

## What this is

openpilot-gta6 feeds the picture from your own console into openpilot, then turns openpilot's steering and speed commands
back into controller input. Nothing in the game or on the console is modified, patched or read from memory. Touch the
controller and you are driving again at once.

The game's camera follows the car from behind, so the stream is re-projected into a virtual windshield camera before
openpilot sees it. openpilot's planner, controls and safety logic run as they do in a car, apart from a small set of
patches in [`opbridge/patches/`](opbridge/patches).

Tested in Grand Theft Auto VI story mode. Not affiliated with Rockstar Games, Sony or comma.ai.

https://github.com/user-attachments/assets/2b3ac34c-f1d1-4481-9be2-d0e9e2db8aa0

## Try it without a console

The built-in simulator speaks the same protocol as the console bridge, so the whole driving stack, openpilot
included, runs on any Apple-silicon Mac:

```bash
git clone https://github.com/hypery11/openpilot-gta6.git && cd openpilot-gta6
bash scripts/setup_mac.sh                     # Homebrew packages, Python env (uv), rpbridge, models, tests
scripts/setup_openpilot.sh                    # pinned openpilot + our patches, built for Metal
opbridge/simtest.sh simgta-vcam --e2e 3       # openpilot drives the simulator for 120 s and prints a score
```

Without openpilot, the simpler built-in driving stack also drives the simulator:

```bash
uv run python -m opgta6.sim --show               # terminal 1: simulated console and a road with traffic
uv run python -m opgta6.app.drive --source sim   # terminal 2
```

Getting unstuck has its own bench. It needs neither openpilot nor a console: the real recovery logic against a
game-like car model and poles, walls, parked cars and building corners, scored in about a second.

```bash
uv run python tools/recovery_sim.py -v                              # freed / stuck, and attempts, per obstacle type
uv run python tools/recovery_sim.py --try "longer:reverse_s=3.5"    # your own variant against the current one
opbridge/simtest.sh simgta-vcam --e2e 3 --npc 0 --cruise 30 --sim-args "--block 80,0"   # closed loop: a bollard in the lane
```

## Quick start

You need an Apple-silicon Mac, a PS5 with Remote Play enabled on your home network, and your own copy of the game
played offline in story mode.

1. `bash scripts/setup_mac.sh` and `scripts/setup_openpilot.sh --big` (the larger driving model, 766 MB).
   `setup_mac.sh` fetches and builds [rpbridge](https://github.com/hypery11/rpbridge), the Remote Play client, at a pinned version.
2. Pair the Mac with your console once, with the console's own PIN
   (**Settings → System → Remote Play → Link Device**):
   ```bash
   scripts/rpbridge.sh discover
   scripts/rpbridge.sh register --host 192.0.2.10 --psn-account-id 'AbCdEfGhIjk=' --pin 12345678
   ```
   Details and troubleshooting: the [rpbridge README](https://github.com/hypery11/rpbridge#quick-start).
3. Start the pieces, one terminal each:
   ```bash
   scripts/run_bridge.sh                                 # Remote Play: video in, controller out
   OPGTA6_MODEL=big OPGTA6_E2E_LONG=3 opbridge/launch_op.sh    # openpilot
   uv run python tools/rp_view.py                        # live view with openpilot's overlay, http://<mac>:8080
   scripts/assist.sh                                     # standby: double-press Create to engage
   ```
4. Get in a car, set a destination on the map, double-press **Create**. Brake, steer or double-press Create again
   to take over.
   Start on a straight road, in the middle of a lane, with the GPS line on the minimap pointing straight ahead: in a bend,
   on the shoulder or on a lane line openpilot often sees no lane at first.

`uv run python tools/doctor.py` checks every piece and tells you what is missing.

## How it works

<p align="center"><img src="docs/img/architecture.svg" alt="Console picture goes through rpbridge and opbridge into openpilot; steering and speed go back out as stick and trigger input" width="900"></p>

- **[rpbridge](https://github.com/hypery11/rpbridge)**, its own repository: a headless PS5 Remote Play client built on
  [chiaki-ng](https://github.com/chiaki-ng/chiaki-ng). Hardware video decode, frames into shared memory, controller
  commands over UDP. Your physical controller always wins.
- **opbridge** (`opbridge/`): makes the game look like a car to openpilot. Virtual camera with one picture every 50 ms,
  as in a car, its geometry fitted to the vehicle you drive, and the own car masked by its measured outline; speed and yaw from the video, minimap route following,
  vision emergency braking front and rear, stuck recovery (reverse while holding R3 to look back), and handling for
  being on foot or wanted by the police.
- **openpilot**: comma.ai's driving model, planner and controls, running on the Mac with Metal.

Every tunable has a setting, and most of them reload while you drive: [docs/CONFIG.md](docs/CONFIG.md).
Where each feature lives, with its settings, tests and the tool that measures it: [docs/MODULES.md](docs/MODULES.md).
The design and the interfaces between processes: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Share your drive

Every drive you record can become a clip and a stats card in one command, made on your Mac from your own recording:

```bash
opbridge/run.sh --live --drive --record drive      # record while you drive (or use scripts/assist.sh)
uv run python tools/share_drive.py                 # newest recording -> media/share/<run>/
```

You get a 16:9 clip that fits a README or an issue, a 9:16 clip for Shorts, Reels and TikTok with live speed and
distance, a 1200x630 stats card, a ready-to-post text, and a filled-in Drive Report. Clips are silent, so no radio
music gets them claimed. Keep the watermark and the link: that is how other drivers find the project.

Post the Drive Report as an issue (**New issue → Drive report**) with `run.jsonl` attached to put your run on the
board. Telemetry only: footage stays on your own channels.

## Status (v0.11, on openpilot 1.0)

Runs on [openpilot 1.0](https://github.com/commaai/openpilot/releases/tag/v1.0). Follows marked roads and a minimap
route at moderate speed (up to about 60 km/h), keeps its distance from the car
ahead, brakes for obstacles in its path, and backs out when stuck.

- 258 recorded test drives on openpilot 1.0 (23 December 2026 to 3 January 2027): **207 reached the destination (80%)**. Read it with
  care: these are short drives (median about 1 km), mostly on marked highways in one country area, and routes through places
  known to go wrong were avoided. It is not a success rate for the whole map.
- **Outside that area it is much worse: 11 of 20 arrived** (city, suburbs and motorways, most of them with a lifted pickup;
  part of the 258). Three of the eleven arrivals were short drives on one stretch of city motorway, made to try lane changes;
  without them it is 8 of 17. Three times the car got left of the yellow center line, and once it ran into a motorcyclist ahead
  (see v0.11 below). Three more attempts are not counted:
  one was cut short after 20 seconds by an overloaded computer, the next one ended at the start because of that stop, and in the third we had
  parked the car on a lane line in a bend with roadworks: openpilot saw no lane there and the car left the road after 17
  seconds.
- Nearly all of these drives were with one small car. Since v0.4 a tall vehicle is noticed while driving and the camera
  geometry and speed follow; that was first tried live with one lifted pickup (nine drives, one
  of them ended in a collision) and a change back.
- Since v0.5 the steering allows for the game's real delay. The wheels touch a lane line 1.5% of the time (9 motorway
  drives) instead of 6.8% (69 earlier drives on all kinds of roads); on the same two motorway curves 0 to 3% instead of
  14 to 27%.
- Since v0.7 the distance to the destination on the minimap serves as a speedometer. Mean error of the speed 1.3 instead of
  3.3 km/h in the last kilometre, 2.0 km/h farther away (12 recorded drives). Without a destination nothing changes: then
  the speed comes from the picture alone and can be off, for example beside roadworks.
- At night it sometimes slows down on an empty, unlit motorway.
- The large model from before openpilot 1.0 stays the recommended one (`--big`); 1.0's own can be installed with
  `--springbok`. On the same recorded pictures 1.0's wishes to slow down without need less often (7 instead of 13% of the
  time), but it also brakes less for cars ahead. In the simulator at 60 km/h it did not slow down for a tight S-bend and
  left the lane in all three runs; the older one slowed to about 50 km/h and stayed in.
- Needless braking was mostly our own doing: the wrong speed made the car surge and sag, and the driving model carried every
  sag on. Above 40 km/h it now wishes to brake 2% of the time instead of 9% (only about 3 minutes of driving each, on
  different roads).
- Below about 25 km/h a pedal that is held either lets the car roll on or stops it hard. Since v0.7.1 the bridge brakes gently
  there by letting go of the throttle for a tenth of a second at a time.
- It brakes for stop lines but does not stop in front of them. With v0.7.2 at night a lifted pickup stopped twice with its nose
  about 0.5 to 1.5 m past the line, and once it rolled over the line at 3 km/h. openpilot's wish to stop now also counts while
  the bridge follows the drawn route into a turn, where the car used to roll through at 11 km/h.
- Through turns, and after them until openpilot sees a lane, the bridge follows the route drawn on the minimap by itself. The car
  could swing from side to side there, because the start of that line is not readable in every picture. Since v0.8 the readings
  of the last 0.8 seconds are put together. Calmer, not cured: played again over recorded drives, the stick still goes back and
  forth about twice in 10 seconds after a turn (2.3 instead of 2.6 times), and once in the turn itself (1.0 instead of 1.6).
- Since v0.9 it stops at the destination by itself. From 60 km/h it slows down over the last 350 m or so and stops **in its lane**,
  about 10 m before the pin; it does not pull over, so take over there. Tried live twice, both at night: once it stopped gently 8 m
  before the pin; once, in roadworks, the emergency brake stopped the car first, 23 m before the pin, for something it took for a
  truck. Engaging at 60 km/h with only 120 m to go is too late to stop in time. `--stop-at-destination off` switches it off.
- Since v0.9.1 it notices sooner that it is left of the yellow center line, and then steers back to its own side. It follows the
  line from one picture to the next and looks up to 50 m ahead for it instead of 20 m. On 501 recorded drives the first part
  reported 12 crossings, all real; half of them went unnoticed before. It does not keep the car from crossing the line, it
  needs a line it can read, and it has not had to act in a live drive yet.
- Since v0.10 it picks its lane by the route line on the minimap, which lies in the lane the game wants. Before, it only had the
  words "keep left" and "keep right": on 250 recorded drives, 32 of the 42 lane changes made for them began while the line was
  still in the car's own lane, some of them with no lane to move into. It signals, waits while a vehicle is beside it, and
  changes over. Tried live in two drives on a city motorway, with two cars, by day and by night: both changes ended in the
  correct lane. In the second one the car cut across the last 20 m or so of the painted wedge where two lanes merge. The
  game moves the line late, about 60 m before the split in the first drive, so in heavy traffic it can still miss one. openpilot
  changes lanes only above about 35 km/h, so slow junctions in town gain little.
- **v0.10.0 could ask for a lane change too late**, with an island, barrels or a crash cushion already between the two lanes: 5
  of 38 requests when played over the 250 drives. Since v0.10.1 it also checks that the lane is still beside the car 3.5 seconds
  ahead, and asks for nothing within 2.5 seconds of a junction or split. Over the same drives it now asks 30 times; 4 of those 5
  are gone. The fifth, with plastic posts between the lanes, is still there. About 7 of the 30 are needless, because the game
  had only redrawn the line.
- **Since v0.11 a larger detector looks for vehicles and people.** In the drive with the motorcyclist the old one had seen the rider
  in 4 of 42 pictures; the new one sees the rider in 35 of them. Played over that recording, the car now brakes fully about 14 m
  before the rider; live it had only let go of the throttle. Over 63 recorded drives (113 minutes) there were 47 brakes while moving
  instead of 42, and none for the car's own cab instead of 7. Tried live in two short drives; nobody was in the way there, so that
  it stops for a person is shown on recordings only. It was measured on an M4 Pro; on an M1 we do not know how fast it is.
- Since v0.11.1 that detector also decides what a red light is. Before, a small model was asked about an enlarged piece around
  every red spot, and took tower lamps, tail lights and signs for lights. Played over 52 recorded stops with no red light for the
  car, they count as red for 674 seconds instead of 960. Of 94 stops at real lights one gets shorter, and there the old version had
  waited for the wrong lamp. The limit was chosen on these same recordings. Tried live once, at a large light by day: it waited 14
  seconds and left about 1.5 seconds after green.
- Since v0.11.2 the change from openpilot to the GPS line, where no lane is in sight, is decided by openpilot's own planned path. Before,
  it came 16 seconds too late in one drive, which ended in a flower bed. Played over 261 recorded drives, 8 of the old 38 changes
  were not needed and are gone; 8 come earlier (0.4 to 4 seconds), 6 come 0.4 to 0.9 seconds later, and 6 are new. Live there was
  one drive: one of its three changes is new, and it kept the car from rolling on towards an oncoming truck.
- Longest single engagement so far: **10.6 minutes and 7.8 km** (8.5 km drive, 95% of it by openpilot).
- Not reliable yet: intersections (it also runs red lights now and then), narrow city streets, highway forks, U-turns, unlit or unmarked roads at night, police chases, and other
  drivers who decide to pick a fight. Near a junction it can still mistake a distant red lamp, a stop sign or the signals of a
  railway crossing for a red light, and wait for up to 35 seconds before it starts or 60 seconds on the way. Expect interventions.

Every number here comes from an unedited recording of the whole run and its telemetry: speed, steering and pedal
commands, engagement state and every intervention. The overlay is openpilot's own predicted path and lane lines.

## FAQ

**Isn't this the game's own auto drive?**
No. The game's feature follows the game's road network. Here openpilot only gets video frames, the same kind of
input it gets from a windshield camera in a real car, and has to find the road by itself.

**Does it work online?** No, and it never will. See [SCOPE.md](SCOPE.md).

**Can my account or console be suspended?** It is possible. Third-party software may conflict with the platform's
terms, and a console suspension affects every account on that console. Read the terms and decide for yourself.

**Windows or Linux?** Not yet. The simulator and the tests are the first things to port. PC games through window
capture are on the roadmap.

## Contributing

There is work for every setup: simulator scenarios and scoring, the recovery bench, perception on synthetic images,
tooling, ports, docs and translations need no console; live drive reports need one. Issues are labelled
`no-hardware-needed`, `needs-linux` or `needs-ps5-tester`. Start with [CONTRIBUTING.md](CONTRIBUTING.md).

Maintained in spare time by one person (UTC+8). Expect a reply from a person within a week. Small, focused pull
requests and bug reports with logs get fixed fastest.

**Built on:** [openpilot](https://github.com/commaai/openpilot) and [tinygrad](https://github.com/tinygrad/tinygrad)
by comma.ai, [chiaki-ng](https://github.com/chiaki-ng/chiaki-ng), and [rpbridge](https://github.com/hypery11/rpbridge).

## Legal

This is an independent, non-commercial hobby project. It is not affiliated with, endorsed by, or sponsored by
Take-Two Interactive, Rockstar Games, Sony Interactive Entertainment, or comma.ai. Grand Theft Auto and Rockstar Games
are trademarks of Take-Two Interactive Software, Inc. PlayStation, PS5 and PS Remote Play are trademarks of Sony
Interactive Entertainment Inc. openpilot and comma are trademarks of comma.ai, Inc. These names are used only to
describe compatibility.

This repository contains no game code, game files, game assets, or recorded gameplay. It does not modify, patch, or
read the memory of any game or console. It only processes the video your console already shows you and sends
controller input. You need your own console and your own legitimately purchased copy of the game.

Single-player only. This project is intended for offline story mode. Do not use it in any online or multiplayer
mode, to gain an advantage over other players, to earn in-game currency or items, or for any commercial purpose.

Your own risk. Using third-party software with your console or accounts may conflict with the terms of service of
the game publisher or the platform and could lead to action against your account or console. Read those terms
before use. This software is provided "as is", without warranty of any kind.

Never share game files, account credentials, or Remote Play pairing data, and never post logs that contain them.

## License

[AGPL-3.0](LICENSE). Some parts are MIT: the vendored openpilot and tinygrad code, the openpilot patches, and the
protocol and IPC client that talk to rpbridge. [REUSE.toml](REUSE.toml) lists them. Third-party notices:
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
