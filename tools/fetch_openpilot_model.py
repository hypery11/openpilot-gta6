#!/usr/bin/env python3
"""Download openpilot's current driving model driving_supercombo.onnx, verify its sha256 and save it to models/openpilot/.

The URL scheme is the same as openpilot's lfs.py (Git LFS objects live in a Hugging Face bucket):

    https://huggingface.co/buckets/{BUCKET}/resolve/sha256/{oid}

BUCKET defaults to commaai/openpilot-lfs and can be overridden with the OPENPILOT_LFS_BUCKET environment variable (same as lfs.py).

Usage (from the project root):

    uv run tools/fetch_openpilot_model.py                 # pinned version (master b1a6620 "Cheddar")
    uv run tools/fetch_openpilot_model.py --commit master # read the LFS pointer file on GitHub first to get the latest oid
    uv run tools/fetch_openpilot_model.py --oid <sha256> --size <bytes>

After downloading it writes driving_supercombo.json (oid, size, source commit, URL),
which OpenpilotDriver reads to show the model version.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as _dt
import hashlib
import http.client
import json
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = ROOT / "models" / "openpilot"
MODEL_NAME = "driving_supercombo.onnx"
MODEL_REPO_PATH = "openpilot/selfdrive/modeld/models/driving_supercombo.onnx"

# Pinned: openpilot master b1a6620 (2026-11-17), model "Cheddar Model (#39255)"
PINNED_COMMIT = "b1a662033f5ec5507b61be47322fa30e1504d8d8"
PINNED_OID = "350a47ea36e554fb71634c7361b2c2a2a3da07ecb211a4c6cff3d2c3013d1d82"
PINNED_SIZE = 69671018

BUCKET = os.environ.get("OPENPILOT_LFS_BUCKET", "commaai/openpilot-lfs")
POINTER_VERSION = "https://git-lfs.github.com/spec/v1"
POINTER_RE = re.compile(
    rb"\Aversion " + re.escape(POINTER_VERSION.encode()) + rb"\noid sha256:([0-9a-f]{64})\nsize ([0-9]+)\n\Z"
)
RANGES = 8  # same as lfs.py: up to 8 parallel ranges
RANGE_MIN = 16 << 20  # at least 16 MiB per range
TRUE_VALUES = ("1", "ON", "YES", "TRUE")


def object_url(oid: str, bucket: str = BUCKET) -> str:
    return f"https://huggingface.co/buckets/{bucket}/resolve/sha256/{oid}"


def pointer_url(commit: str) -> str:
    return f"https://raw.githubusercontent.com/commaai/openpilot/{commit}/{MODEL_REPO_PATH}"


def hf_request(url: str) -> urllib.request.Request:
    """Same as lfs.py: send the HF token if there is one (not needed when the bucket is public)."""
    request = urllib.request.Request(url)
    if os.environ.get("HF_HUB_DISABLE_IMPLICIT_TOKEN", "").upper() not in TRUE_VALUES:
        hf_home = Path(
            os.environ.get("HF_HOME", Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")) / "huggingface")
        ).expanduser()
        token_path = Path(os.environ.get("HF_TOKEN_PATH", hf_home / "token")).expanduser()
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if not token and token_path.is_file():
            token = token_path.read_text().strip()
        if token:
            request.add_unredirected_header("Authorization", f"Bearer {token.strip()}")
    return request


def parse_pointer(data: bytes) -> tuple[str, int] | None:
    m = POINTER_RE.match(data)
    return (m[1].decode(), int(m[2])) if m else None


def resolve_commit(ref: str) -> str:
    """Branch name → commit SHA (GitHub API; returns the input string on failure)."""
    if re.fullmatch(r"[0-9a-f]{40}", ref):
        return ref
    req = urllib.request.Request(
        f"https://api.github.com/repos/commaai/openpilot/commits/{ref}",
        headers={"Accept": "application/vnd.github.sha"},
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            sha = resp.read(64).decode().strip()
        return sha if re.fullmatch(r"[0-9a-f]{40}", sha) else ref
    except (urllib.error.URLError, TimeoutError, ConnectionError):
        return ref


def resolve_pointer(commit: str) -> tuple[str, int]:
    """Read the LFS pointer file for a commit from GitHub (raw.githubusercontent returns the pointer itself for LFS files)."""
    with urllib.request.urlopen(pointer_url(commit), timeout=30) as resp:
        data = resp.read(1024)
    parsed = parse_pointer(data)
    if parsed is None:
        raise RuntimeError(f"{pointer_url(commit)} is not a Git LFS pointer file: {data[:120]!r}")
    return parsed


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_span(url: str, size: int, path: Path, span: tuple[int, int] | None, progress) -> None:
    request = hf_request(url)
    if span is not None:
        request.add_header("Range", f"bytes={span[0]}-{span[1]}")
    expected = size if span is None else span[1] - span[0] + 1
    for attempt in range(4):
        written = 0
        try:
            with urllib.request.urlopen(request, timeout=30) as resp, path.open("wb" if span is None else "r+b") as out:
                if span is not None and (
                    resp.status != 206 or resp.headers.get("Content-Range") != f"bytes {span[0]}-{span[1]}/{size}"
                ):
                    raise RuntimeError(f"bad Range response (status={resp.status})")
                out.seek(0 if span is None else span[0])
                while chunk := resp.read(1 << 20):
                    out.write(chunk)
                    written += len(chunk)
                    progress(len(chunk))
            if written != expected:
                raise http.client.HTTPException(f"incomplete download: {written}/{expected} bytes")
            return
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError) as error:
            progress(-written)
            retryable = not isinstance(error, urllib.error.HTTPError) or error.code in (408, 429) or 500 <= error.code < 600
            if not retryable or attempt == 3:
                raise
            time.sleep(2**attempt)


def download(oid: str, size: int, dst: Path, quiet: bool = False) -> None:
    url = object_url(oid)
    dst.parent.mkdir(parents=True, exist_ok=True)
    done = [0]
    t0 = time.monotonic()
    quiet = quiet or not sys.stdout.isatty()  # no progress bar when not on a terminal (logs, CI)

    def progress(n: int) -> None:
        done[0] += n
        if not quiet:
            mb = done[0] / 1e6
            rate = mb / max(time.monotonic() - t0, 1e-6)
            print(f"\r  {mb:7.1f} / {size / 1e6:.1f} MB  {rate:5.1f} MB/s", end="", flush=True)

    with tempfile.TemporaryDirectory(prefix=f".{oid[:12]}-", dir=dst.parent) as tmpdir:
        tmp = Path(tmpdir) / "object"
        ranges = min(RANGES, max(1, (size + RANGE_MIN - 1) // RANGE_MIN))
        if ranges > 1:
            with tmp.open("wb") as f:
                f.truncate(size)
            spans = [(i * size // ranges, (i + 1) * size // ranges - 1) for i in range(ranges)]
            with concurrent.futures.ThreadPoolExecutor(max_workers=ranges) as pool:
                for fut in [pool.submit(_download_span, url, size, tmp, s, progress) for s in spans]:
                    fut.result()
        else:
            _download_span(url, size, tmp, None, progress)
        if not quiet:
            print()
        got_size = tmp.stat().st_size
        got_oid = sha256_file(tmp)
        if got_size != size or got_oid != oid:
            raise RuntimeError(f"sha256/size mismatch: expected {oid} ({size} B), got {got_oid} ({got_size} B)")
        os.replace(tmp, dst)


def describe_onnx(path: Path) -> None:
    """If onnxruntime is available, print the inputs and outputs (reads metadata only, no inference)."""
    try:
        import onnxruntime as ort
    except ImportError:
        return
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    print("  inputs:")
    for i in sess.get_inputs():
        print(f"    {i.name:20s} {i.type:20s} {i.shape}")
    print("  outputs:")
    for o in sess.get_outputs():
        print(f"    {o.name:20s} {o.type:20s} {o.shape}")
    meta = sess.get_modelmeta().custom_metadata_map
    print(f"  metadata keys: {sorted(meta)}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--commit", help="read the LFS pointer from GitHub for this openpilot commit/branch (e.g. master)")
    ap.add_argument("--oid", help="give the sha256 directly (requires --size)")
    ap.add_argument("--size", type=int, help="give the size directly (bytes)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help=f"output directory (default {DEFAULT_OUT_DIR})")
    ap.add_argument("--name", default=MODEL_NAME, help="output file name")
    ap.add_argument("--force", action="store_true", help="download again even if the file exists with a correct hash")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    if args.oid:
        if not re.fullmatch(r"[0-9a-f]{64}", args.oid) or args.size is None:
            ap.error("--oid must be a 64-character lowercase sha256 and needs --size")
        oid, size, commit = args.oid, args.size, args.commit or "?"
    elif args.commit:
        commit = resolve_commit(args.commit)  # pin to a SHA first so the branch cannot move while reading the pointer file
        oid, size = resolve_pointer(commit)
        print(f"{args.commit} ({commit}): oid={oid} size={size}")
    else:
        oid, size, commit = PINNED_OID, PINNED_SIZE, PINNED_COMMIT

    dst = args.out / args.name
    if dst.is_file() and not args.force and dst.stat().st_size == size and sha256_file(dst) == oid:
        print(f"already present with correct sha256: {dst}")
    else:
        print(f"downloading {object_url(oid)}")
        download(oid, size, dst, quiet=args.quiet)
        print(f"saved: {dst}")

    meta = {
        "file": dst.name,
        "sha256": oid,
        "size": size,
        "openpilot_commit": commit,
        "repo_path": MODEL_REPO_PATH,
        "url": object_url(oid),
        "fetched_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
    }
    dst.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"sha256 {oid}  size {size} B ({size / 1e6:.1f} MB)  commit {commit}")
    describe_onnx(dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
