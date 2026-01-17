from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

from anatomy.hf.range_fetch import range_get, head_object
from anatomy.hf.disk_cache import DEFAULT_CACHE_DIR, read_cache, write_cache
from anatomy.parse.safetensors_header import parse_safetensors_header, SafetensorsHeader


def fetch_safetensors_header_cached(
    repo_id: str,
    filename: str,
    revision: str = "main",
    cache_dir: Optional[str] = None,
) -> Tuple[SafetensorsHeader, Dict]:
    """
    Returns (header, debug_info) where debug_info includes cache hit/miss and bytes downloaded.
    Caches the full header region: first 8 bytes + JSON header bytes.
    """
    cdir = Path(cache_dir) if cache_dir else DEFAULT_CACHE_DIR

    # HEAD for etag/size (cheap)
    etag, size = head_object(repo_id, filename, revision=revision)

    blob, meta, blob_path, meta_path = read_cache(cdir, repo_id, revision, filename)
    if blob and meta:
        cached_etag = meta.get("etag")
        if etag and cached_etag and etag == cached_etag:
            h = parse_safetensors_header(blob)
            return h, {
                "cache": "hit",
                "etag": etag,
                "size": size,
                "bytes_downloaded": 0,
                "cache_path": str(blob_path),
            }
        # If no etag (some hosts), accept cache as best-effort
        if etag is None and cached_etag is None:
            h = parse_safetensors_header(blob)
            return h, {
                "cache": "hit(best_effort)",
                "etag": None,
                "size": size,
                "bytes_downloaded": 0,
                "cache_path": str(blob_path),
            }

    # MISS: do range reads
    first8 = range_get(repo_id, filename, revision=revision, start=0, end=7)
    header_len = int.from_bytes(first8, byteorder="little", signed=False)
    blob = range_get(repo_id, filename, revision=revision, start=0, end=8 + header_len - 1)

    meta = {
        "repo_id": repo_id,
        "revision": revision,
        "filename": filename,
        "etag": etag,
        "size": size,
        "header_len": header_len,
        "bytes_saved": len(blob),
    }
    write_cache(cdir, repo_id, revision, filename, blob, meta)

    h = parse_safetensors_header(blob)
    return h, {
        "cache": "miss",
        "etag": etag,
        "size": size,
        "bytes_downloaded": len(blob),
        "cache_path": str(blob_path),
    }
