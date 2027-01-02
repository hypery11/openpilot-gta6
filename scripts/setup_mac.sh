#!/usr/bin/env bash
# openpilot-gta6 one-step install (Apple Silicon Mac; works on a 13" MacBook Pro M1 or a Mac mini).
# Safe to re-run. Steps: Homebrew packages → Python environment → build rpbridge → download/export models → run tests.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"

say() { printf '\n\033[1;32m==> %s\033[0m\n' "$*"; }

if ! command -v brew >/dev/null 2>&1; then
  echo "Homebrew not found; install it first: https://brew.sh" >&2
  exit 1
fi
if [[ "$(uname -m)" != "arm64" ]]; then
  echo "This project only supports Apple Silicon (arm64)." >&2
  exit 1
fi

say "Installing uv and basic tools"
brew list uv >/dev/null 2>&1 || brew install uv

say "Creating the Python environment (uv sync)"
uv sync

say "Building rpbridge (libchiaki; about 5–10 minutes the first time)"
if [ -d bridge ]; then
  bash scripts/build_bridge.sh
else
  bash scripts/get_rpbridge.sh        # public release: rpbridge lives in its own repo; download the pinned version and build it
fi

say "Downloading the openpilot driving model"
uv run python tools/fetch_openpilot_model.py || echo "(openpilot model download failed; re-run tools/fetch_openpilot_model.py later)"

if [[ -d models/yolo/yolo26m_544x960.mlpackage && -d models/yolo/yolo26n_384x640.mlpackage ]]; then
  say "YOLO Core ML models already exist, skipping export"
else
  say "Exporting the YOLO Core ML models (downloads PyTorch and ultralytics, about 1 GB; you can also copy models/yolo/ from another Mac)"
  uv run python tools/export_yolo_coreml.py || echo "(YOLO export failed: openpilot will not engage without it, because nothing would brake for obstacles. Run this again later: uv run python tools/export_yolo_coreml.py)"
fi

say "Running unit tests"
uv run pytest -q || echo "(some tests failed; see the output above)"

cat <<EOF

Done. Next steps (see README.md):
  1. Register the PS5: scripts/rpbridge.sh register --host <PS5 IP> --psn-account-id <base64> --pin <8 digits>
  2. Remote Play: scripts/run_bridge.sh
                  uv run python tools/manual_drive.py      # check the control path with the keyboard first
                  uv run python -m opgta6.app.drive
  3. Camera:      scripts/rpbridge.sh run --wake --no-video
                  uv run python -m opgta6.app.drive --source camera
EOF
