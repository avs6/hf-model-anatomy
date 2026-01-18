# app/ui/cache_wrappers.py
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import streamlit as st

from anatomy.hf.fetch import fetch_minimal_files
from anatomy.parse.config import load_json
from anatomy.normalize.adapters import normalize_config


@st.cache_data(show_spinner=False, ttl=3600)
def cached_fetch(
    repo_id: str,
    revision: str,
    cache_dir: str | None,
    include_tokenizer_json: bool,
) -> Any:
    """
    Token-safe caching wrapper:
    - IMPORTANT: we do NOT include token in the cache key.
    - Hugging Face hub download already caches on disk; this just avoids rework per rerun.
    - If a repo is gated and token changes access, caller must handle errors & rerun.
    """
    return fetch_minimal_files(
        repo_id=repo_id,
        revision=revision,
        cache_dir=cache_dir,
        include_tokenizer_json=include_tokenizer_json,
        token=None,  # Never cache token in Streamlit cache keys.
    )


@st.cache_data(show_spinner=False, ttl=3600)
def cached_config_and_spec(
    repo_id: str,
    revision: str,
    config_path: str,
    files_present: Dict[str, bool],
) -> Tuple[Dict[str, Any], Any]:
    """
    Deterministic, token-independent cache:
    - config_path is a local file path returned by fetch_minimal_files.
    - files_present affects normalization (some adapters rely on presence of tokenizer.json etc).
    """
    cfg = load_json(Path(config_path))
    spec = normalize_config(repo_id=repo_id, revision=revision, cfg=cfg, files_present=files_present)
    return cfg, spec
