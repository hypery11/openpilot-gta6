## What and why

<!-- One clear goal. Link the issue or Discussion. -->

## Where

<!-- Files or modules changed (see docs/MODULES.md), and any settings you added or changed, e.g. [supervisor] parked_wait_s. -->

## Evidence

<!-- Pick what fits your change and paste the numbers before and after:
     - opbridge/simtest.sh simgta-vcam --e2e 3 (baseline) vs the same with -- --set section.key=value
     - uv run python tools/recovery_sim.py (stuck recovery)
     - a Drive Report or tools/recovery_stats.py from a live drive, with config.json attached -->

## Checklist

- [ ] `scripts/check.sh` passes (lint, tests, recovery bench, tree check)
- [ ] New tunables are settings fields with a comment (see "Adding something new" in docs/MODULES.md)
- [ ] Under ~500 changed lines, no unrelated changes
- [ ] No game screenshots, recordings, templates cut from game frames, keys or console addresses
- [ ] Stays within SCOPE.md (single-player only)
