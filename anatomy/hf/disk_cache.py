from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple


DEFAULT_CACHE_DIR = Path(".anatomy_cache")


def _safe_key(s: str) -> str:
    # stable, filesystem-safe key
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


@dataclass
class CacheRecord:
    etag: Optional[str]
    size: Optional[int]
    bytes_saved: int
    path: Path


def cache_paths(cache_dir: Path, repo_id: str, revision: str, filename: str) -> Tuple[Path, Path]:
    # keep paths short and safe
    base = cache_dir / "headers" / _safe_key(f"{repo_id}@{revision}") / _safe_key(filename)
    blob_path = base.with_suffix(".bin")
    meta_path = base.with_suffix(".json")
    blob_path.parent.mkdir(parents=True, exist_ok=True)
    return blob_path, meta_path


def read_cache(cache_dir: Path, repo_id: str, revision: str, filename: str) -> Tuple[Optional[bytes], Optional[dict], Path, Path]:
    blob_path, meta_path = cache_paths(cache_dir, repo_id, revision, filename)
    if blob_path.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            blob = blob_path.read_bytes()
            return blob, meta, blob_path, meta_path
        except Exception:
            # corrupted cache; ignore
            return None, None, blob_path, meta_path
    return None, None, blob_path, meta_path


def write_cache(cache_dir: Path, repo_id: str, revision: str, filename: str, blob: bytes, meta: dict) -> CacheRecord:
    blob_path, meta_path = cache_paths(cache_dir, repo_id, revision, filename)
    blob_path.write_bytes(blob)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return CacheRecord(
        etag=meta.get("etag"),
        size=meta.get("size"),
        bytes_saved=len(blob),
        path=blob_path,
    )
