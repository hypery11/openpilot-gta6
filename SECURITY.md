# Security

## Reporting a vulnerability

Please report security problems privately through GitHub's "Report a vulnerability" button on the Security tab of
this repository, not in a public issue. Expect a first reply within about a week.

Relevant areas include the Remote Play client (`bridge/`), anything that handles the console registration data, the
local UDP control port, and the live view web server (`tools/rp_view.py`).

## Never post secrets

The console registration file (`~/.config/<project>/ps5_registration.json` by default) contains keys that let a device
control your console. Never attach it to an issue, and check logs before you post them: they must not contain your
PSN account ID, registration keys, or your console's network address. `uv run python tools/doctor.py` prints a report
that is safe to paste.

## Network exposure

- The control port (UDP) and the live view (HTTP, port 8080) listen on your local network. Do not expose them to the
  internet.
- The Remote Play client only connects to a console on your local network.
