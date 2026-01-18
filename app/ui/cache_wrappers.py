# app/ui/cache_wrappers.py
from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, Optional, Tuple

import streamlit as st

from anatomy.hf.fetch import fetch_minimal_files
from anatomy.parse.config import load_json
from anatomy.normalize.adapters import normalize_config
from anatomy.normalize.canonical import CanonicalModelSpec


def _token_salt(token: Optional[str]) -> str:
    """
    Token-safe cache keying.

    We never store the token itself in a cached function input/output, but we *do*
    need a stable discriminator so that:
      - different tokens (different access) don't incorrectly share cached results
      - gated vs non-gated repos don't incorrectly "poison" cache

    We use a non-reversible short salt derived from the token value.
    """
    if not token:
        return "no-token"
    # NOTE: this is intentionally not cryptographic, just a stable discriminator.
    # Also: DO NOT return the token itself.
    return f"toklen:{len(token)}:pfx:{token[:4]}"


@st.cache_data(show_spinner=False)
def cached_fetch_minimal_files(
    *,
    repo_id: str,
    revision: str,
    include_tokenizer_json: bool,
    cache_dir: Optional[str],
    token_salt: str,
) -> Dict[str, Any]:
    """
    Cached wrapper around fetch_minimal_files().

    Returns a JSON-serializable dict (NOT the FetchResult object) to keep Streamlit
    caching stable across app reloads.
    """
    fr = fetch_minimal_files(
        repo_id=str(repo_id),
        revision=str(revision or "main"),
        token=None,  # token is injected by caller via fetch_minimal_files_uncached
        cache_dir=cache_dir or None,
        include_tokenizer_json=bool(include_tokenizer_json),
    )

    # NOTE: this call is "tokenless" here by design. We only use this cached wrapper
    # for public repos or after we've already verified access. For gated repos, the
    # uncached path below is used. The token_salt is included to avoid accidental
    # cross-user poisoning if caller chooses to cache gated fetches.
    return {
        "repo_id": fr.repo_id,
        "revision": fr.revision,
        "available_files": list(fr.available_files),
        "files_present": dict(fr.files_present),
        "local_paths": {k: str(v) for k, v in fr.local_paths.items()},
    }


def fetch_minimal_files_uncached(
    *,
    repo_id: str,
    revision: str,
    include_tokenizer_json: bool,
    cache_dir: Optional[str],
    token: Optional[str],
) -> Any:
    """
    True fetch with token, no Streamlit caching (safe for gated repos).

    Returns the real FetchResult object from anatomy.hf.fetch.fetch_minimal_files.
    """
    return fetch_minimal_files(
        repo_id=str(repo_id),
        revision=str(revision or "main"),
        token=token,
        cache_dir=cache_dir or None,
        include_tokenizer_json=bool(include_tokenizer_json),
    )


@st.cache_data(show_spinner=False)
def cached_config_and_spec(
    *,
    repo_id: str,
    revision: str,
    config_json_path: str,
    files_present: Dict[str, bool],
) -> Dict[str, Any]:
    """
    Cached wrapper that loads config.json and normalizes into CanonicalModelSpec.

    Inputs are all JSON-serializable. Output is JSON-serializable.
    """
    cfg = load_json(__import__("pathlib").Path(config_json_path))
    spec = normalize_config(
        repo_id=str(repo_id),
        revision=str(revision or "main"),
        cfg=cfg,
        files_present=files_present,
    )

    # CanonicalModelSpec is a dataclass; serialize to dict for stable caching
    return {
        "cfg": cfg,
        "spec": asdict(spec),
    }


def spec_from_cached_dict(d: Dict[str, Any]) -> CanonicalModelSpec:
    """
    Rehydrate CanonicalModelSpec from cached dict.
    """
    return CanonicalModelSpec(**d)


def fetch_and_normalize(
    *,
    repo_id: str,
    revision: str,
    include_tokenizer_json: bool = False,
    cache_dir: Optional[str] = None,
    token: Optional[str] = None,
    use_cache: bool = True,
) -> Tuple[Any, Dict[str, Any], CanonicalModelSpec]:
    """
    Convenience helper used by streamlit_app.py

    Returns: (fetch_result, cfg_dict, spec)
    """
    tok_salt = _token_salt(token)

    # Strategy:
    # - If use_cache is False: do everything uncached
    # - If use_cache is True:
    #     - prefer cached fetch if possible
    #     - BUT for gated/private repos, you may need token to access config.json
    #
    # Since we can't reliably know whether repo is gated without attempting, we:
    #   1) try cached fetch (tokenless) only when token is None
    #   2) otherwise do uncached fetch with token (safe)
    #
    # You can override to allow caching even with token by setting use_cache True
    # and passing token; in that case we do uncached fetch but still cache cfg/spec.
    if use_cache and token is None:
        fr_dict = cached_fetch_minimal_files(
            repo_id=repo_id,
            revision=revision,
            include_tokenizer_json=include_tokenizer_json,
            cache_dir=cache_dir,
            token_salt=tok_salt,
        )
        # We need a real object-like thing; streamlit_app uses local_paths/available_files/files_present.
        # We keep the dict and treat it as a "fr-like" payload.
        local_paths = fr_dict["local_paths"]
        cfg_spec = cached_config_and_spec(
            repo_id=fr_dict["repo_id"],
            revision=fr_dict["revision"],
            config_json_path=local_paths["config.json"],
            files_present=fr_dict["files_present"],
        )
        cfg = cfg_spec["cfg"]
        spec = spec_from_cached_dict(cfg_spec["spec"])
        return fr_dict, cfg, spec

    # Uncached fetch (tokened or cache disabled)
    fr = fetch_minimal_files_uncached(
        repo_id=repo_id,
        revision=revision,
        include_tokenizer_json=include_tokenizer_json,
        cache_dir=cache_dir,
        token=token,
    )

    # Cache cfg/spec even for tokened fetch (safe; no token stored)
    cfg_spec = cached_config_and_spec(
        repo_id=fr.repo_id,
        revision=fr.revision,
        config_json_path=str(fr.local_paths["config.json"]),
        files_present=dict(fr.files_present),
    )
    cfg = cfg_spec["cfg"]
    spec = spec_from_cached_dict(cfg_spec["spec"])
    return fr, cfg, spec


__all__ = [
    "fetch_and_normalize",
    "cached_fetch_minimal_files",
    "cached_config_and_spec",
    "spec_from_cached_dict",
]
