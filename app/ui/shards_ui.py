from __future__ import annotations

import streamlit as st

from anatomy.parse.index import load_weight_index
from anatomy.analyze.shards import shard_summaries, tensor_search, layer_distribution_rows
from app.ui.tables import show_table

from anatomy.hf.fetch import list_files
from anatomy.hf.range_fetch import range_get
from anatomy.parse.safetensors_header import parse_safetensors_header
from anatomy.analyze.safetensors_inventory import header_to_rows, summarize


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
        total_size = meta.get("total_size")
        c3.metric("Total size (metadata)", str(total_size) if total_size is not None else "—")

        st.markdown("### Shard summary")
        sums = shard_summaries(idx)
        show_table([{"shard": s.shard_file, "tensor_count": s.tensor_count} for s in sums])

        st.markdown("### Tensor search")
        q = st.text_input("Search tensor names", placeholder="e.g., q_proj, k_proj, layers.0, embed_tokens")
        if q.strip():
            hits = tensor_search(idx, q.strip(), limit=200)
            show_table([{"tensor": t, "shard": s} for t, s in hits] or [{"tensor": "—", "shard": "—"}])

        st.markdown("### Layer → shard distribution (best-effort)")
        rows = layer_distribution_rows(idx)
        if rows:
            show_table(rows)
            st.caption("Format: shard(tensor_count_in_that_layer). Layer extraction uses common naming patterns.")
        else:
            st.info("Could not infer layer ids from tensor names for this model.")
        return

    # 2) Fallback: safetensors header range-read
    st.warning("No weight index file found. Falling back to safetensors header range-read (still no full weights).")

    safetensors_files = [f for f in available_files if f.endswith(".safetensors")]
    if not safetensors_files:
        st.info("No .safetensors files found either. If this repo is .bin-only, header inspection isn’t possible without downloading.")
        return

    st.markdown("### Safetensors files detected")
    choice = st.selectbox("Choose a safetensors file to inspect (header only)", safetensors_files, index=0)

    if st.button("Inspect safetensors header (minimal bytes)", type="primary"):
        # Read first 8 bytes to get header length
        first8 = range_get(repo_id, choice, revision=revision, start=0, end=7)
        header_len = int.from_bytes(first8, byteorder="little", signed=False)
        # Now read exactly header region
        blob = range_get(repo_id, choice, revision=revision, start=0, end=8 + header_len - 1)

        h = parse_safetensors_header(blob)
        s = summarize(h)

        c1, c2, c3 = st.columns(3)
        c1.metric("Tensors", str(s["tensor_count"]))
        c2.metric("Payload bytes (offset-sum)", str(s["payload_bytes_from_offsets"]))
        c3.metric("Metadata keys", str(len(s["metadata_keys"])))

        st.caption("This reads only the safetensors header via HTTP Range (no tensor payload bytes).")

        st.markdown("### Largest tensors (approx)")
        rows = header_to_rows(h, limit=300)
        show_table(rows[:50])

        st.markdown("### Tensor search (within this file)")
        q = st.text_input("Search tensors (safetensors header)", placeholder="e.g., q_proj, embed, layers.0")
        if q.strip():
            hits = [r for r in rows if q.lower() in r["tensor"].lower()]
            show_table(hits[:200] if hits else [{"tensor": "—", "dtype": "—", "shape": "—", "n_elems": "—", "approx_bytes": "—"}])
