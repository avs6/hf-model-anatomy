from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from huggingface_hub import hf_hub_download, list_repo_files


CONFIG_FILES_PRIORITY = [
    "config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "preprocessor_config.json",
]

INDEX_FILES_PRIORITY = [
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
]


@dataclass
class FetchResult:
    repo_id: str
    revision: str
    files_present: Dict[str, bool]
    local_paths: Dict[str, Path]  # downloaded file -> local path
    available_files: List[str]    # full file list from HF


def list_files(repo_id: str, revision: str = "main", token: Optional[str] = None) -> List[str]:
    return list_repo_files(repo_id=repo_id, revision=revision, repo_type="model", token=token)


# -------------------------------------------------------------------
# 🧪 NEW (additive): Test token access for gated/private models
# -------------------------------------------------------------------
def test_hf_token_access(
    repo_id: str,
    *,
    revision: str = "main",
    token: Optional[str],
) -> None:
    """
    Lightweight token validation helper.

    Purpose:
      - Used by UI "Test token" button
      - Verifies that the token can access repo metadata
      - Does NOT download any files

    Behavior:
      - Returns None on success
      - Raises RuntimeError with a clear message on failure
    """
    if not token:
        raise RuntimeError("No token provided.")

    try:
        # Minimal permission check: list files only
        _ = list_repo_files(
            repo_id=repo_id,
            revision=revision,
            repo_type="model",
            token=token,
        )
    except Exception as e:
        raise RuntimeError(
            f"Token does not have access to '{repo_id}' (rev='{revision}'). "
            f"Details: {e}"
        ) from e


def fetch_minimal_files(
    repo_id: str,
    revision: str = "main",
    cache_dir: Optional[str] = None,
    include_tokenizer_json: bool = False,
    token: Optional[str] = None,
) -> FetchResult:
    """
    Downloads only small JSON configs + index files (no weights).
    By default, skips tokenizer.json unless include_tokenizer_json=True.
    """
    try:
        files = list_files(repo_id, revision, token=token)
    except Exception as e:
        raise RuntimeError(
            f"Could not access repo '{repo_id}' (rev='{revision}'). "
            f"It may be gated/private or the id is wrong. Details: {e}"
        ) from e

    files_set = set(files)
    files_present: Dict[str, bool] = {}
    local_paths: Dict[str, Path] = {}

    # Decide which config files to attempt
    wanted: List[str] = []
    for f in CONFIG_FILES_PRIORITY:
        if f == "tokenizer.json" and not include_tokenizer_json:
            continue
        wanted.append(f)

    # Add index files (we'll only download if they exist)
    wanted.extend(INDEX_FILES_PRIORITY)

    # Mark presence
    for f in wanted:
        files_present[f] = f in files_set

    # Download only what exists
    for f in wanted:
        if f not in files_set:
            continue
        p = hf_hub_download(
            repo_id=repo_id,
            filename=f,
            revision=revision,
            repo_type="model",
            cache_dir=cache_dir,
            token=token,
        )
        local_paths[f] = Path(p)

    return FetchResult(
        repo_id=repo_id,
        revision=revision,
        files_present=files_present,
        local_paths=local_paths,
        available_files=files,
    )
