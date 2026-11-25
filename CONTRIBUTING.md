# Contributing to openpilot-gta6

Thanks for helping! There is work for every setup: much of it needs no console, and if you have one, your
drives are the most valuable thing you can send.

## Find something to do

Every issue carries exactly one "what you need" label:

| Label | You need |
|---|---|
| `no-hardware-needed` | Any computer with Python. Docs, translation, tests on synthetic images, tooling, simulator scenarios. |
| `needs-linux` / `needs-windows` | That OS. Ports of the simulator, the vision code and the tests. |
| `needs-ps5-tester` | A PS5, the game and an Apple-silicon Mac. Live testing and tuning. |

Not sure where something lives? [docs/MODULES.md](docs/MODULES.md) maps every feature to its file, its settings
section, its tests and the tool that shows whether a change helps.

Good places to start: issues labelled `good first issue`, the simulator (`opgta6/sim/`, `opbridge/simtest.sh`), the
stuck-recovery bench (`tools/recovery_sim.py`), and anything in `tests/`.

## Drive and report (PS5 owners)

1. Drive with recording on: `scripts/assist.sh` or `opbridge/run.sh --live --drive --record drive`.
2. `uv run python tools/share_drive.py` makes a clip, a stats card and a filled-in Drive Report in `media/share/`.
3. Open **New issue → Drive report**, paste the report, attach `run.jsonl` and `config.json`. Post the clip on your
   own channel if you like, and link it.

Bad drives are as useful as good ones: say what went wrong and when.

Problems with streaming, pairing or the controller belong in the [rpbridge repository](https://github.com/hypery11/rpbridge).

## Pull requests

Modelled on openpilot's rules:

- **One clear goal per PR.** Under about 500 changed lines. Split refactors from behaviour changes.
- **Show evidence.** Driving changes need a before/after: a simulator score (`opbridge/simtest.sh`, e.g. baseline vs
  `-- --set section.key=value`), test output, or a telemetry plot from a live run. "Feels better" is not evidence.
  For live runs, attach the `config.json` from the run's log folder so others can reproduce it.
  Stuck-recovery changes also need `uv run python tools/recovery_sim.py` before and after.
- **Checks pass:** `scripts/check.sh` (lint, every test, the recovery bench and the tree check; CI runs the same).
  Tests marked `realtime` (frame rates, latency) are skipped on CI runners, which are too slow for them, so run
  `scripts/check.sh` on your Mac. New behaviour comes with a test, and a test that measures time should be marked
  `realtime` or check an order of events rather than a duration.
- **Tunables are settings, not constants.** A number someone might want to change goes into the component's
  settings dataclass with a comment saying why it has that value. It then hot reloads, shows up in
  `python -m opbridge.settings template` and is recorded in every run's `config.json`.
- **New features start as a Discussion**, so we can agree on the approach before you write code.
- Pure style changes are closed. So is anything outside [SCOPE.md](SCOPE.md).

## Development setup

```bash
bash scripts/setup_mac.sh          # Python env (uv), rpbridge (fetched and built), models, tests
scripts/check.sh                   # lint + tests + recovery bench + tree check (what CI runs)
uv run python tools/doctor.py      # environment check
scripts/setup_openpilot.sh         # patched openpilot checkout, for opbridge work
uv run python -m opbridge.settings template   # every tunable with its default and notes
```

Tune without editing code: put overrides in `configs/opbridge.local.toml` (not committed). `opbridge/run.py`
reloads it while driving, and `--set section.key=value` works for one-off runs and simulator A/B. Typos are
errors, not silent defaults. Details: [docs/CONFIG.md](docs/CONFIG.md).

## Test data

Do not add game screenshots, recordings, or templates cut from game frames. Tests use synthetic images (see
`tests/test_wanted.py`) or skip when a private capture is missing (`tests/conftest.py`). If a test truly needs a real
frame, keep the frame on your machine, make the test skip without it, and describe it in the PR.

## Remote Play client

`bridge/` only calls libchiaki's public API. Do not add protocol, crypto or key-handling code of your own; open a
Discussion first if you think something there needs to change.

## Commit messages

Plain, descriptive, in English. No generated-by or co-author trailers for tools.

## Licensing

By contributing you agree that your contribution is licensed under the license of the files you touch (AGPL-3.0 for
most of the repository, MIT for the parts listed in [REUSE.toml](REUSE.toml)).
