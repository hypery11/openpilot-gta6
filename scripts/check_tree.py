#!/usr/bin/env python3
"""Checks that the tracked tree stays publishable: no game media, model weights, binaries, big files,
home-directory paths, private network addresses or registration files. Runs in CI.

  uv run python scripts/check_tree.py
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 1_000_000
MEDIA = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".mp4", ".mkv", ".mov", ".npz", ".npy", ".pkl", ".onnx", ".pt",
         ".pth", ".safetensors", ".mlmodel", ".nv12", ".dylib", ".so", ".a", ".o"}
ALLOWED_MEDIA: tuple[str, ...] = ("docs/img/",)  # original diagrams and logos only
RULES = [
    (re.compile(r"/Users/(?!x/|you/|<)[A-Za-z0-9_.-]+/"), "home directory path"),
    (re.compile(r"\b(?:10\.(?!255\.255\.255)\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|"
                r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"), "private network address (use 192.0.2.x)"),
]


def tracked() -> list[Path]:
    try:
        out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
        return [ROOT / p for p in out.decode().split("\0") if p]
    except (OSError, subprocess.CalledProcessError):
        skip = {".git", ".venv", "__pycache__", ".pytest_cache", "build", "third_party", "models", "logs"}
        return [p for p in ROOT.rglob("*") if p.is_file() and not skip & set(p.relative_to(ROOT).parts)]


def main() -> int:
    errors = []
    for p in tracked():
        rel = p.relative_to(ROOT).as_posix()
        if not p.exists():
            continue
        if "ps5_registration" in p.name:
            errors.append(f"{rel}: registration file")
        if p.stat().st_size > MAX_BYTES:
            errors.append(f"{rel}: larger than 1 MB")
        if p.suffix.lower() in MEDIA and not rel.startswith(ALLOWED_MEDIA):
            errors.append(f"{rel}: media, model or binary file")
            continue
        if rel == "LICENSE" or rel.startswith("LICENSES/"):
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for i, line in enumerate(text.splitlines(), 1):
            for rx, what in RULES:
                if rx.search(line):
                    errors.append(f"{rel}:{i}: {what}")
    # Source files hidden by .gitignore (e.g. a folder rule that also hits a package folder: models/ hid opgta6/models/)
    try:
        out = subprocess.run(["git", "ls-files", "--others", "--ignored", "--exclude-standard", "-z"], cwd=ROOT,
                             capture_output=True, check=True).stdout
        for rel in out.decode().split("\0"):
            cache = rel.startswith((".venv/", ".cache/", ".pytest_cache/", ".ruff_cache/", "third_party/")) or "/__pycache__/" in rel
            if rel.endswith((".py", ".sh", ".toml", ".md")) and not cache:
                errors.append(f"{rel}: source file ignored by .gitignore")
    except (OSError, subprocess.CalledProcessError):
        pass
    for e in errors:
        print(e)
    print(f"{len(errors)} problems")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
