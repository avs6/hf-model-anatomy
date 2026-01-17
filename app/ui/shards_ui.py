from __future__ import annotations

import streamlit as st

from app.ui.tables import show_table
from anatomy.parse.index import load_weight_index
from anatomy.analyze.shards import shard_summaries, tensor_search, layer_distribution_rows

from anatomy.hf.safetensors_remote import fetch_safetensors_header_cached
from anatomy.analyze.merged_inventory import (
    summarize_file,
    merged_weight_map,
    layer_distribution_rows_from_map,
)


@st.cache_data(show_spinner=False)
def _cached_fetch_header(repo_id: str, revision: str, filename: str, cache_dir: str | None):
    # Streamlit memoization + disk cache (etag-aware)
    header, dbg = fetch_safetensors_header_cached(repo_id, filename, revision=revision, cache_dir=cache_dir)
    return header, dbg


def render_shards_panel(repo_id: str, revision: str, local_paths: dict, available_files: list[str]):
    st.subheader("Shards & Tensor Map (no weights)")

    # 1) Prefer index files if present
    idx_path = None
    idx_name = None
    for candidate in ["model.safetensors.index.json", "pytorch_model.bin.index.json"]:
        if candidate in local_paths:
            idx_path = local_paths[candidate]
            idx_name = candidate
            break

    if idx_path:
        idx = load_weight_index(idx_path)
        meta = idx.metadata or {}

        c1, c2, c3 = st.columns(3)
        c1.metric("Index file", idx_name)
        c2.metric("Tensors in weight_map", str(len(idx.weight_map)))
        c3.metric("Total size (metadata)", str(meta.get("total_size")) if meta.get("total_size") is not None else "—")

        st.markdown("### Shard summary")
        sums = shard_summaries(idx)
        show_table([{"shard": s.shard_file, "tensor_count": s.tensor_count} for s in sums])

        st.markdown("### Tensor search")
        q = st.text_input("Search tensor names", placeholder="e.g., q_proj, k_proj, layers.0, embed_tokens", key="idx_tensor_search")
        if q.strip():
            hits = tensor_search(idx, q.strip(), limit=200)
            show_table([{"tensor": t, "shard": s} for t, s in hits] or [{"tensor": "—", "shard": "—"}])

        st.markdown("### Layer → shard distribution (best-effort)")
        rows = layer_distribution_rows(idx)
        show_table(rows if rows else [{"layer": "—", "tensors_total": "—", "shards": "—"}])
        return

    # 2) No index: safetensors header modes
    safetensors_files = [f for f in available_files if f.endswith(".safetensors")]
    if not safetensors_files:
        st.info("No index file and no .safetensors found. If this repo is .bin-only, header inspection isn’t possible without downloading.")
        return

    st.warning("No weight index file found. Using safetensors header inspection (Range GET, no payload bytes).")

    mode = st.radio(
        "Mode",
        ["Inspect one file", "Scan all safetensors headers (recommended)"],
        horizontal=True,
    )

    if mode == "Inspect one file":
        choice = st.selectbox("Choose a safetensors file (header only)", safetensors_files, index=0)
        if st.button("Inspect header", type="primary"):
            with st.spinner("Fetching header (minimal bytes)…"):
                h, dbg = _cached_fetch_header(repo_id, revision, choice, st.session_state.get('cache_dir') or None)

            inv = summarize_file(choice, h)
            c1, c2 = st.columns(2)
            c1.metric("Tensors", str(inv.tensor_count))
            c2.metric("Payload bytes (offset-sum)", str(inv.payload_bytes_from_offsets))

            st.caption("This is computed from tensor offsets in the header (still no tensor payload downloaded).")

            # Show top tensors (approx by offsets sum would require sorting; keep simple here)
            rows = [{"tensor": name, "dtype": t.dtype, "shape": str(t.shape)} for name, t in list(h.tensors.items())[:200]]
            show_table(rows)

        return

    # Scan all headers
    st.markdown("### Scan all safetensors headers")
    st.caption("This will Range-read each file header and merge into a pseudo-index: tensor → file.")
    if st.button("Scan all headers", type="primary"):
        headers = {}
        dbg_rows = []
        with st.spinner(f"Fetching {len(safetensors_files)} headers (minimal bytes)…"):
            for f in safetensors_files:
                h, dbg = _cached_fetch_header(repo_id, revision, f, st.session_state.get('cache_dir') or None)
                headers[f] = h
                dbg_rows.append({"file": f, "cache": dbg.get("cache"), "bytes_downloaded": dbg.get("bytes_downloaded"), "etag": dbg.get("etag")})

        # Per-file summary
        inv_rows = []
        for f, h in headers.items():
            inv = summarize_file(f, h)
            inv_rows.append({
                "file": inv.filename,
                "tensor_count": inv.tensor_count,
                "payload_bytes_from_offsets": inv.payload_bytes_from_offsets,
            })
        inv_rows.sort(key=lambda r: (-int(r["tensor_count"]), r["file"]))
        st.markdown("#### Cache/debug (header fetch)")
        show_table(dbg_rows)

        st.markdown("#### Per-file summary")
        show_table(inv_rows)

        # Merged pseudo-index
        wmap = merged_weight_map(headers)
        st.success(f"Merged tensor map built: {len(wmap)} tensors across {len(headers)} files")

        st.markdown("#### Merged tensor search")
        q = st.text_input("Search tensors across ALL files", placeholder="e.g., q_proj, layers.0, embed_tokens", key="merged_tensor_search")
        if q.strip():
            ql = q.lower()
            hits = []
            for tname, fname in wmap.items():
                if ql in tname.lower():
                    hits.append({"tensor": tname, "file": fname})
                    if len(hits) >= 300:
                        break
            show_table(hits if hits else [{"tensor": "—", "file": "—"}])

        st.markdown("#### Layer → file distribution (best-effort)")
        rows = layer_distribution_rows_from_map(wmap)
        show_table(rows if rows else [{"layer": "—", "tensors_total": "—", "files": "—"}])
        st.caption("Layer extraction uses common naming patterns; we’ll expand patterns as we encounter new families.")
