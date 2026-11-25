#!/usr/bin/env python3
"""下載 openpilot 目前的駕駛模型 driving_supercombo.onnx，驗證 sha256 後存到 models/openpilot/。

網址規則與 openpilot 的 lfs.py 相同（Git LFS 物件放在 Hugging Face bucket）：

    https://huggingface.co/buckets/{BUCKET}/resolve/sha256/{oid}

BUCKET 預設 commaai/openpilot-lfs，可用環境變數 OPENPILOT_LFS_BUCKET 覆寫（與 lfs.py 一致）。

用法（在專案根目錄）：

    uv run tools/fetch_openpilot_model.py                 # 釘選版本（master b1a6620「Cheddar」）
    uv run tools/fetch_openpilot_model.py --commit master # 先讀 GitHub 上的 LFS 指標檔，取得最新 oid
    uv run tools/fetch_openpilot_model.py --oid <sha256> --size <bytes>

下載完成會寫一份 driving_supercombo.json（oid、大小、來源 commit、網址），
OpenpilotDriver 會讀它顯示模型版本。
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

# 釘選：openpilot master b1a6620（2026-11-17），模型「Cheddar Model (#39255)」
PINNED_COMMIT = "b1a662033f5ec5507b61be47322fa30e1504d8d8"
PINNED_OID = "350a47ea36e554fb71634c7361b2c2a2a3da07ecb211a4c6cff3d2c3013d1d82"
PINNED_SIZE = 69671018

BUCKET = os.environ.get("OPENPILOT_LFS_BUCKET", "commaai/openpilot-lfs")
POINTER_VERSION = "https://git-lfs.github.com/spec/v1"
POINTER_RE = re.compile(
    rb"\Aversion " + re.escape(POINTER_VERSION.encode()) + rb"\noid sha256:([0-9a-f]{64})\nsize ([0-9]+)\n\Z"
)
RANGES = 8  # 與 lfs.py 相同：最多 8 段平行下載
RANGE_MIN = 16 << 20  # 每段至少 16 MiB
TRUE_VALUES = ("1", "ON", "YES", "TRUE")


def object_url(oid: str, bucket: str = BUCKET) -> str:
    return f"https://huggingface.co/buckets/{bucket}/resolve/sha256/{oid}"


def pointer_url(commit: str) -> str:
    return f"https://raw.githubusercontent.com/commaai/openpilot/{commit}/{MODEL_REPO_PATH}"


def hf_request(url: str) -> urllib.request.Request:
    """與 lfs.py 相同：有 HF token 就帶上（bucket 公開時不需要）。"""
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
    """分支名稱 → commit SHA（GitHub API，失敗就回傳原字串）。"""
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
    """從 GitHub 讀指定 commit 的 LFS 指標檔（raw.githubusercontent 對 LFS 檔回傳指標本身）。"""
    with urllib.request.urlopen(pointer_url(commit), timeout=30) as resp:
        data = resp.read(1024)
    parsed = parse_pointer(data)
    if parsed is None:
        raise RuntimeError(f"{pointer_url(commit)} 不是 Git LFS 指標檔：{data[:120]!r}")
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
                    raise RuntimeError(f"Range 回應不正確（status={resp.status}）")
                out.seek(0 if span is None else span[0])
                while chunk := resp.read(1 << 20):
                    out.write(chunk)
                    written += len(chunk)
                    progress(len(chunk))
            if written != expected:
                raise http.client.HTTPException(f"下載不完整：{written}/{expected} bytes")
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
    quiet = quiet or not sys.stdout.isatty()  # 非終端機（log、CI）不印進度列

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
            raise RuntimeError(f"sha256/大小不符：期望 {oid} ({size} B)，得到 {got_oid} ({got_size} B)")
        os.replace(tmp, dst)


def describe_onnx(path: Path) -> None:
    """有 onnxruntime 的話印出輸入輸出（只讀 metadata，不跑推論）。"""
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
    ap.add_argument("--commit", help="從 GitHub 讀這個 openpilot commit/分支的 LFS 指標（例如 master）")
    ap.add_argument("--oid", help="直接指定 sha256（需搭配 --size）")
    ap.add_argument("--size", type=int, help="直接指定大小（bytes）")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help=f"輸出目錄（預設 {DEFAULT_OUT_DIR}）")
    ap.add_argument("--name", default=MODEL_NAME, help="輸出檔名")
    ap.add_argument("--force", action="store_true", help="已存在且雜湊正確也重新下載")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    if args.oid:
        if not re.fullmatch(r"[0-9a-f]{64}", args.oid) or args.size is None:
            ap.error("--oid 必須是 64 字元小寫 sha256，且要搭配 --size")
        oid, size, commit = args.oid, args.size, args.commit or "?"
    elif args.commit:
        commit = resolve_commit(args.commit)  # 先固定成 SHA，避免讀指標檔時分支剛好前進
        oid, size = resolve_pointer(commit)
        print(f"{args.commit} ({commit}): oid={oid} size={size}")
    else:
        oid, size, commit = PINNED_OID, PINNED_SIZE, PINNED_COMMIT

    dst = args.out / args.name
    if dst.is_file() and not args.force and dst.stat().st_size == size and sha256_file(dst) == oid:
        print(f"已存在且 sha256 正確：{dst}")
    else:
        print(f"下載 {object_url(oid)}")
        download(oid, size, dst, quiet=args.quiet)
        print(f"已存：{dst}")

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
