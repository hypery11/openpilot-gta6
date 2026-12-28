# Settings, overrides and hot reload

Every tunable in the openpilot bridge (`opbridge/`) can be changed without touching code. Most changes also apply
while the car is driving.

## Where settings live

Each component keeps its defaults in code, next to the measurements that chose them. Examples: `AebConfig` in
`opbridge/aeb.py` and `RecoveryConfig` in `opgta6/control/recovery.py`. Files and flags override those defaults in
this order (later wins):

| Layer | What | Committed |
|---|---|---|
| 1 | Built-in defaults (`XxxConfig` dataclasses) | yes |
| 2 | The profile's opgta6 config files (`configs/default.toml` etc.). Only `[recovery]` is shared with opbridge. | yes |
| 3 | `configs/opbridge.toml`: shared overrides that are better for everyone | yes |
| 4 | `configs/opbridge.local.toml`: your own experiments | no |
| 5 | `--settings FILE` (repeatable): one file per A/B variant | your choice |
| 6 | `--set section.key=value` (repeatable) | n/a |
| 7 | Explicit command-line options such as `--throttle-max` or `--speed-gains`; hot reload never changes these | n/a |

The `[run]` section holds defaults for `opbridge/run.py` options, with dashes replaced by underscores
(`cruise_kph = 40`). The command line still overrides it.

## See what you can change

```bash
uv run python -m opbridge.settings template     # every setting, commented out, with its default and notes
uv run python -m opbridge.settings show         # settings that differ from the defaults, and where each came from
uv run python -m opbridge.settings show --all   # every setting
uv run python -m opbridge.settings check        # validate the files without starting anything
```

Sections: `aeb`, `recovery`, `speed`, `pedals`, `follow`, `turn`, `keep`, `lead_veto`, `autopitch`, `camera_height`, `wrong_way`, `oncoming`, `crossing`,
`steer_id`, `gain_adapt`, `turn_bias`, `side_hold`, `engage`, `picture`, `ego_finder`, `route_calib`,
`supervisor` (when to hand over, wait, give up and
reset the camera), plus `[run]`. Which file each section belongs to: [MODULES.md](MODULES.md).

## Mistakes are errors

An unknown section, an unknown key or a value of the wrong type stops the program with a suggestion, for example
``unknown key recovery.revers_s (did you mean 'reverse_s'?)``. A typo never silently falls back to the default.
The opgta6 config files (`configs/*.toml`) follow the same rule.

## Hot reload

`opbridge/run.py` checks both `configs/opbridge*.toml` files once a second. When you save:

- Changed keys are written into the live component settings and apply on the next control cycle. The console and
  the HUD show `old -> new`.
- A key you delete goes back to its default.
- Keys you did not touch keep their current value. That includes values the bridge learned while driving, such as
  `follow.predict_s` from steering identification.
- A file that does not parse, or a bad value, is reported and ignored. The previous values stay in force, so saving
  a half-edited file mid-drive is safe.
- Values pinned by command-line options, `gain_adapt.bands` and anything in `[run]` are reported as needing a
  restart, and are not applied.

## Reproducing a run

Each recording folder (`logs/opbridge_*/`) contains:

- `args.json`: the command line.
- `config.json`: every setting in effect at the start, and its source.
- `config_changes.jsonl`: every hot reload, with its time in the run.

To replay with someone else's settings, pass their `config.json` values as a `--settings` file or as `--set`
options.

## A/B in the simulator

`opbridge/simtest.sh` passes everything after `--` to `run.py`, so a variant is one flag away:

```bash
opbridge/simtest.sh simgta-vcam --e2e 3 --duration 120                                   # baseline
opbridge/simtest.sh simgta-vcam --e2e 3 --duration 120 -- --set speed.kp=0.08            # one change
opbridge/simtest.sh simgta-vcam --e2e 3 --duration 120 -- --settings ab/recovery_v2.toml # a whole variant
```

Each run prints a one-line JSON score: engaged %, lateral error, lane changes, speed error, off-road,
wrong-side and collisions. Compare the two lines. Run each variant more than once, because single runs vary by a
few percent.

## Needs a restart

The camera geometry and the profile need a restart of openpilot as well as `run.py`. That covers
`opbridge/profiles.py`, `[perception]` and `[lateral]` in the opgta6 config files, and `OPGTA6_*` environment
variables. `launch_op.sh` and `run.py` refuse to start when they disagree.
