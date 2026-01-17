from __future__ import annotations

import requests
from typing import Optional

from huggingface_hub import hf_hub_url
from huggingface_hub.utils import HfHubHTTPError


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
