# app/ui/shards_ui.py
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import streamlit as st

from anatomy.parse.index import load_weight_index
from anatomy.parse.safetensors_header import parse_safetensors_header
from anatomy.analyze.kv_cache import format_bytes


def _as_path(p) -> Path:
    """Accept Path or string and normalize to Path."""
    if isinstance(p, Path):
        return p
    return Path(str(p))


def _read_safetensors_header(path: Path, *, max_header_bytes: int = 8 * 1024 * 1024):
    """
    Read safetensors header without loading weights.
    Header format: [u64 header_len][header_json bytes]
    We read up to max_header_bytes to avoid runaway files.
    """
    with path.open("rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ValueError("Invalid safetensors file (missing header length).")
        header_len = int.from_bytes(prefix, "little", signed=False)
        if header_len <= 0 or header_len > (max_header_bytes - 8):
            raise ValueError(f"Suspicious header_len={header_len} bytes.")
        header_json = f.read(header_len)
        if len(header_json) != header_len:
            raise ValueError("Incomplete safetensors header JSON.")
        blob = prefix + header_json
    return parse_safetensors_header(blob)


def _infer_tensor_to_file_map_from_headers(
    local_paths: Dict[str, Path],
    available_files: List[str],
) -> Tuple[Dict[str, str], Dict[str, int]]:
    """
    Fallback when index.json is not present:
    - open each *.safetensors and read header
    - build tensor_name -> file map
    Also compute per-file tensor byte totals (approx from data_offsets).
    """
    tensor_to_file: Dict[str, str] = {}
    file_bytes: Dict[str, int] = {}

    # Only consider local safetensors we actually downloaded
    safes = []
    for fname in available_files:
        if fname.endswith(".safetensors") and fname in local_paths:
            safes.append(fname)

    for fname in safes:
        p = _as_path(local_paths[fname])
        try:
            hdr = _read_safetensors_header(p)
        except Exception as e:
            st.warning(f"Could not read header for {fname}: {e}")
            continue

        total = 0
        for tname, info in hdr.tensors.items():
            tensor_to_file[tname] = fname
            # data_offsets are byte offsets inside the data section
            a, b = info.data_offsets
            if b > a:
                total += (b - a)
        file_bytes[fname] = total

    return tensor_to_file, file_bytes


def render_shards_panel(
    repo_id: str,
    revision: str,
    local_paths: Dict[str, Path],
    available_files: List[str],
) -> None:
    st.subheader("Shards / Weights layout (no weights download)")

    # Normalize local_paths values to Path
    local_paths_norm: Dict[str, Path] = {k: _as_path(v) for k, v in (local_paths or {}).items()}

    idx_candidates = [
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
    ]
    idx_name = next((n for n in idx_candidates if n in local_paths_norm), None)

    tensor_to_file: Dict[str, str] = {}
    file_bytes: Dict[str, int] = {}
    total_size_bytes = 0

    if idx_name:
        idx_path = local_paths_norm[idx_name]  # ✅ Path now
        idx = load_weight_index(idx_path)      # ✅ load_weight_index(Path) works
        tensor_to_file = dict(idx.weight_map or {})
        total_size_bytes = int((idx.metadata or {}).get("total_size", 0))

        # Compute rough per-file totals from tensor_to_file counts (bytes unknown without headers)
        # We'll fill file_bytes via headers if we have safetensors shards locally.
        if idx_name == "model.safetensors.index.json":
            _, file_bytes = _infer_tensor_to_file_map_from_headers(local_paths_norm, available_files)
    else:
        # No index; try header fallback for safetensors
        tensor_to_file, file_bytes = _infer_tensor_to_file_map_from_headers(local_paths_norm, available_files)

    if not tensor_to_file:
        st.info("No shard index found and no safetensors headers available locally.")
        st.caption("Try Analyze again; or ensure model.safetensors.index.json is fetched for sharded models.")
        return

    # Search/filter
    q = st.text_input("Search tensors", value="", placeholder="e.g., q_proj, k_proj, embed_tokens", key="tensor_search")

    # Rows
    rows = []
    for tname, fname in sorted(tensor_to_file.items()):
        if q and q.lower() not in tname.lower():
            continue
        rows.append({"tensor": tname, "file": fname})

    st.caption(f"Tensors mapped: {len(tensor_to_file):,}")
    st.dataframe(rows, width="stretch", hide_index=True)

    # Summary by file
    st.markdown("##### Shard summary")
    by_file: Dict[str, int] = {}
    for _, fname in tensor_to_file.items():
        by_file[fname] = by_file.get(fname, 0) + 1

    summ = []
    for fname, n_tensors in sorted(by_file.items(), key=lambda x: (-x[1], x[0])):
        b = file_bytes.get(fname, 0)
        summ.append(
            {
                "file": fname,
                "tensors": n_tensors,
                "bytes_from_header": format_bytes(b) if b else "—",
            }
        )

    if total_size_bytes:
        st.caption(f"Index total_size: {format_bytes(total_size_bytes)}")

    st.dataframe(summ, width="stretch", hide_index=True)
