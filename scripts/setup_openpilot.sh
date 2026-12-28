#!/usr/bin/env bash
# Build the openpilot checkout that opbridge drives, from scratch and reproducibly:
#   1. clone commaai/openpilot at a pinned commit (+ its pinned submodules)
#   2. install openpilot's own dependencies (tools/setup_dependencies.sh: Homebrew packages + uv venv)
#   3. pull the LFS model files
#   4. apply opbridge/patches/*.patch (camera geometry, lead veto, stop latch, macOS msgq poll, ...)
#   5. build with scons (compiles the driving model for Metal on Apple Silicon)
#   6. optional: download one or both of comma's big driving models (MIT, Hugging Face), verify the sha256, compile for Metal
#
# Usage:
#   scripts/setup_openpilot.sh [--dir PATH] [--big] [--springbok] [--jobs N] [--skip-deps] [--skip-build]
#
#   --dir PATH    where to put the checkout (default: $OPENPILOT_DIR, else ~/openpilot). The path must not contain
#                 spaces: openpilot's build scripts do not quote paths. If your disk's name has spaces, see
#                 scripts/opdev_mount.sh (a disk image mounted at /Volumes/opdev).
#   --big         also fetch + compile the big driving model we recommend (766 MB download, ~10 min compile; launch with
#                 OPGTA6_MODEL=big). It is the one before openpilot 1.0's: on a dark motorway it braked hard without a
#                 reason less often in our tests
#   --springbok   also fetch + compile openpilot 1.0's own big model, "Springbok" (same size; OPGTA6_MODEL=springbok)
#   --jobs N      parallel build jobs (default: all cores)
#   --skip-deps   do not run openpilot's dependency installer (already done)
#   --skip-build  stop after patching (useful to inspect the patches)
#
# Safe to re-run: an existing checkout at the pinned commit is reused, patches already applied are skipped.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PATCHES="$ROOT/opbridge/patches"

# ---------------- pinned versions ----------------
OPENPILOT_REPO="https://github.com/commaai/openpilot.git"
OPENPILOT_COMMIT="8773a6b3f7a92479638e2e97829a10d067f61e27"  # v1.0
# Patches applied in order: <repo-relative dir>:<patch file>. 0006 (experimental nav model) is not part of the set: it was made
# for commit 4973478a5 (before 1.0) and does not apply to 1.0.
PATCH_SET=(
  ".:0001-quote-build-paths.patch"
  ".:0002-openpilot-opgta6-env.patch"
  "opendbc_repo:0003-opendbc-opgta6-env.patch"
  "msgq_repo:0004-msgq-macos-poll-1ms.patch"
  ".:0005-openpilot-turn-desire.patch"
  ".:0007-openpilot-lead-veto.patch"
  ".:0008-openpilot-stop-latch.patch"
  ".:0009-openpilot-actuation-limits.patch"
)
MODELS_URL="https://huggingface.co/commaai/openpilot_driving_models/resolve/main"
BIG_URL="$MODELS_URL/f78ed37d-afad-4dbc-8050-40ea885eedde/12864/big_driving_supercombo.onnx"
BIG_SHA256="404a18cfd86d29637d20c697dfde245bb47c666ae016730ab674c65f4d1e1aa4"
SPRINGBOK_URL="$MODELS_URL/96459b27-133d-440c-9c50-3eb0f95bcb58/32768/big_driving_supercombo.onnx"
SPRINGBOK_SHA256="833d8f965c5db6dcfdf4ef6a5ac29e1470283b3e10bb6c0fd9094c3cca5b6432"

DIR="${OPENPILOT_DIR:-$HOME/openpilot}"
BIG=0
SPRINGBOK=0
JOBS="$(sysctl -n hw.ncpu 2>/dev/null || nproc)"
SKIP_DEPS=0
SKIP_BUILD=0
while [ $# -gt 0 ]; do
  case "$1" in
    --dir) DIR="$2"; shift 2 ;;
    --big) BIG=1; shift ;;
    --springbok) SPRINGBOK=1; shift ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --skip-deps) SKIP_DEPS=1; shift ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

say() { printf '\n==> %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

case "$DIR" in *" "*) die "--dir '$DIR' contains a space; openpilot cannot build there (see scripts/opdev_mount.sh)" ;; esac
[ "$(uname -s)" = Darwin ] && [ "$(uname -m)" = arm64 ] || echo "warning: only tested on Apple Silicon macOS" >&2
command -v git >/dev/null || die "git not found"
command -v git-lfs >/dev/null || die "git-lfs not found (brew install git-lfs)"

# ---------------- 1. checkout ----------------
if [ -d "$DIR/.git" ]; then
  say "Using existing checkout $DIR"
  head="$(git -C "$DIR" rev-parse HEAD)"
  [ "$head" = "$OPENPILOT_COMMIT" ] || die "$DIR is at $head, expected $OPENPILOT_COMMIT (use another --dir)"
else
  say "Cloning openpilot @ ${OPENPILOT_COMMIT:0:9} into $DIR"
  mkdir -p "$(dirname "$DIR")"
  git clone --filter=blob:none --no-checkout "$OPENPILOT_REPO" "$DIR"
  git -C "$DIR" checkout -q "$OPENPILOT_COMMIT"
fi
say "Submodules"
git -C "$DIR" submodule update --jobs 4 --init --recursive

# ---------------- 2. dependencies ----------------
if [ "$SKIP_DEPS" = 0 ]; then
  if [ "$(uname -s)" = Darwin ]; then
    # On macOS openpilot's tools/setup_dependencies.sh only installs the Python packages (plus a `uv self update`);
    # do just the package step so nothing outside the checkout changes.
    command -v uv >/dev/null || die "uv not found (brew install uv)"
    say "openpilot Python dependencies (uv sync into $DIR/.venv)"
    (cd "$DIR" && UV_PROJECT_ENVIRONMENT="$DIR/.venv" uv sync --frozen --all-extras)
  else
    say "openpilot dependencies (tools/setup_dependencies.sh)"
    (cd "$DIR" && ./tools/setup_dependencies.sh)
  fi
  # opbridge runs inside openpilot's venv (it needs cereal/msgq) and also imports OpenCV and Core ML, which
  # openpilot's own lock does not include. Same versions as this repository's uv.lock.
  say "opbridge packages in openpilot's venv (OpenCV, Core ML)"
  uv pip install --python "$DIR/.venv/bin/python" "opencv-contrib-python==5.1.0.95" "coremltools==9.0"
fi

# ---------------- 3. LFS ----------------
say "LFS files"
(cd "$DIR" && ./tools/lfs.sh pull)

# ---------------- 4. patches ----------------
STAMP="$DIR/.opgta6_patches"
touch "$STAMP"
for entry in "${PATCH_SET[@]}"; do
  sub="${entry%%:*}"; name="${entry#*:}"; patch="$PATCHES/$name"
  [ -f "$patch" ] || die "missing $patch"
  sum="$(shasum -a 256 "$patch" | cut -d' ' -f1)"
  if grep -q "^$name $sum$" "$STAMP"; then
    echo "  = $name (already applied)"
    continue
  fi
  grep -q "^$name " "$STAMP" && die "$name changed since it was applied; start from a fresh checkout"
  git -C "$DIR/$sub" apply --check "$patch" || die "$name does not apply to $DIR/$sub"
  git -C "$DIR/$sub" apply "$patch"
  echo "$name $sum" >> "$STAMP"
  echo "  + $name"
done

[ "$SKIP_BUILD" = 1 ] && { say "Patched (build skipped)"; exit 0; }

# ---------------- 5. build ----------------
say "Building (scons -j$JOBS); the first build takes a while"
# shellcheck disable=SC1091
(cd "$DIR" && source .venv/bin/activate && scons -u -j"$JOBS")

MD="$DIR/openpilot/selfdrive/modeld/models"
[ -f "$MD/driving_tinygrad.pkl" ] || die "build did not produce $MD/driving_tinygrad.pkl"
[ -f "$MD/driving_tinygrad.small.pkl" ] || cp "$MD/driving_tinygrad.pkl" "$MD/driving_tinygrad.small.pkl"

# ---------------- 6. big models (optional) ----------------
install_model() {  # <name> <url> <sha256>: becomes driving_tinygrad.<name>.pkl, which OPGTA6_MODEL=<name> loads
  local name="$1" url="$2" sha="$3" got
  local onnx="$DIR/.opgta6_${name}_driving_supercombo.onnx"
  [ ! -f "$MD/driving_tinygrad.$name.pkl" ] || { echo "  = driving model '$name' (already compiled)"; return 0; }
  if [ ! -f "$onnx" ] || [ "$(shasum -a 256 "$onnx" | cut -d' ' -f1)" != "$sha" ]; then
    say "Downloading the driving model '$name' (766 MB)"
    curl -fL --retry 3 -o "$onnx.part" "$url"
    got="$(shasum -a 256 "$onnx.part" | cut -d' ' -f1)"
    [ "$got" = "$sha" ] || die "sha256 mismatch for the driving model '$name': $got"
    mv "$onnx.part" "$onnx"
  fi
  say "Compiling '$name' for Metal (same flags as openpilot's SConscript on macOS)"
  # shellcheck disable=SC1091
  (cd "$DIR" && source .venv/bin/activate && \
    DEV=METAL HCQ_RUNTIME_DEV=CPU:CLANG JIT=2 HOME="$HOME" PYTHONPATH="$DIR/tinygrad_repo" \
    python3 tinygrad_repo/examples/openpilot/compile_onnx.py "$onnx" "$MD/driving_tinygrad.$name.pkl" \
      --out-of-band --benchmark-runs 1)
}
if [ "$BIG" = 1 ]; then install_model big "$BIG_URL" "$BIG_SHA256"; fi
if [ "$SPRINGBOK" = 1 ]; then install_model springbok "$SPRINGBOK_URL" "$SPRINGBOK_SHA256"; fi

say "Done: openpilot is ready in $DIR"
echo "    export OPENPILOT_DIR=$DIR   # if it is not ~/openpilot"
echo "    opbridge/launch_op.sh       # OPGTA6_MODEL=big (or springbok) opbridge/launch_op.sh for a big model"
