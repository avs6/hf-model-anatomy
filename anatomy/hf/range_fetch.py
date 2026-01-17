from __future__ import annotations

import requests
from typing import Optional, Tuple

from huggingface_hub import hf_hub_url


def head_object(repo_id: str, filename: str, revision: str = "main") -> Tuple[Optional[str], Optional[int]]:
    """
    Returns (etag, size) if available.
    """
    url = hf_hub_url(repo_id=repo_id, filename=filename, revision=revision, repo_type="model")
    r = requests.head(url, timeout=30, allow_redirects=True)
    if r.status_code >= 400:
        return None, None

    etag = r.headers.get("ETag") or r.headers.get("etag")
    if etag:
        etag = etag.strip('"')

    size = r.headers.get("Content-Length") or r.headers.get("content-length")
    try:
        size_i = int(size) if size is not None else None
    except Exception:
        size_i = None

    return etag, size_i


def range_get(repo_id: str, filename: str, revision: str = "main", start: int = 0, end: int = 7) -> bytes:
    """
    Fetch bytes [start, end] inclusive using HTTP Range.
    No auth (MVP): works for public models only.
    """
    url = hf_hub_url(repo_id=repo_id, filename=filename, revision=revision, repo_type="model")
    headers = {"Range": f"bytes={start}-{end}"}
    r = requests.get(url, headers=headers, timeout=30)
    if r.status_code not in (200, 206):
        raise RuntimeError(f"Range GET failed for {filename}: HTTP {r.status_code} {r.text[:200]}")
    return r.content
