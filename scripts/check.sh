#!/usr/bin/env bash
# Everything CI checks, in one command. Run it before you push.
#
#   scripts/check.sh            # lint + all tests + tree check (about a minute, no console, no openpilot)
#   scripts/check.sh --sim      # also a 90 s closed-loop simulator drive with openpilot (needs scripts/setup_openpilot.sh)
#   scripts/check.sh --quick    # lint + tests only
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
SIM=0
QUICK=0
for a in "$@"; do
	case "$a" in
		--sim) SIM=1 ;;
		--quick) QUICK=1 ;;
		*) echo "unknown option $a" >&2; exit 2 ;;
	esac
done
step() { printf '\n\033[1;34m== %s\033[0m\n' "$*"; }

step "lint (ruff: errors only)"
uvx ruff check .

step "tests"
uv run pytest -q

step "stuck-recovery bench"
uv run python tools/recovery_sim.py | tail -4

if [ "$QUICK" = 0 ] && [ -f scripts/check_tree.py ]; then
	step "tree check (no game media, keys or private paths)"
	uv run python scripts/check_tree.py
fi

if [ "$SIM" = 1 ]; then
	step "closed-loop simulator drive (90 s)"
	mkdir -p "$ROOT/.cache/simtest"
	TMPDIR="$ROOT/.cache/simtest" opbridge/simtest.sh simgta-vcam --e2e 3 --duration 90 | tail -1
fi
printf '\n\033[1;32mall checks passed\033[0m\n'
