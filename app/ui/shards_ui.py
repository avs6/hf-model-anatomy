from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from anatomy.parse.index import load_weight_index
from anatomy.parse.safetensors_header import parse_safetensors_header
from anatomy.analyze.kv_cache import format_bytes


def _as_path(p) -> Path:
    if isinstance(p, Path):
        return p
    return Path(str(p))


def _read_safetensors_header(path: Path, *, max_header_bytes: int = 8 * 1024 * 1024):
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
    tensor_to_file: Dict[str, str] = {}
    file_bytes: Dict[str, int] = {}
    safes = [f for f in available_files if f.endswith(".safetensors") and f in local_paths]

    for fname in safes:
        p = _as_path(local_paths[fname])
        try:
            hdr = _read_safetensors_header(p)
            total = 0
            for tname, info in hdr.tensors.items():
                tensor_to_file[tname] = fname
                a, b = info.data_offsets
                if b > a: total += (b - a)
            file_bytes[fname] = total
        except Exception as e:
            st.warning(f"Could not read header for {fname}: {e}")
    return tensor_to_file, file_bytes


def render_shards_panel(
    repo_id: str,
    revision: str,
    local_paths: Dict[str, Path],
    available_files: List[str],
) -> None:
    st.subheader("Shards / Weights layout")

    local_paths_norm: Dict[str, Path] = {k: _as_path(v) for k, v in (local_paths or {}).items()}
    idx_candidates = ["model.safetensors.index.json", "pytorch_model.bin.index.json"]
    idx_name = next((n for n in idx_candidates if n in local_paths_norm), None)

    tensor_to_file: Dict[str, str] = {}
    file_bytes: Dict[str, int] = {}
    total_size_bytes = 0

    if idx_name:
        idx_path = local_paths_norm[idx_name]
        idx = load_weight_index(idx_path)
        tensor_to_file = dict(idx.weight_map or {})
        total_size_bytes = int((idx.metadata or {}).get("total_size", 0))
        if idx_name == "model.safetensors.index.json":
            _, file_bytes = _infer_tensor_to_file_map_from_headers(local_paths_norm, available_files)
    else:
        tensor_to_file, file_bytes = _infer_tensor_to_file_map_from_headers(local_paths_norm, available_files)

    if not tensor_to_file:
        st.info("No shard index found and no safetensors headers available locally.")
        return

    # --- 1. Shard Distribution Visualization ---
    st.markdown("##### Shard Distribution Treemap")
    viz_data = [{"File": f, "Tensor": t, "Size": 1} for t, f in tensor_to_file.items()]
    fig_tree = px.treemap(viz_data, path=['File', 'Tensor'], values='Size', 
                          color_discrete_sequence=px.colors.qualitative.Pastel)
    fig_tree.update_layout(margin=dict(t=30, l=10, r=10, b=10), height=450)
    st.plotly_chart(fig_tree, use_container_width=True)

    # --- 2. Topology & GPU Configuration ---
    st.divider()
    col_t1, col_t2 = st.columns([2, 1])
    
    with col_t2:
        st.markdown("##### Cluster Config")
        num_gpus = st.select_slider(
            "Number of GPUs",
            options=[1, 2, 4, 8, 16],
            value=8,
            key="shard_gpu_selector"
        )
        st.caption(f"Visualizing shard distribution across {num_gpus} logical units.")

    with col_t1:
        st.markdown("##### Topology Mapping (Files → Pipeline Stages)")
        st.markdown("Note: Model Weights are Read Online or from Cache Only")
        unique_files = sorted(list(set(tensor_to_file.values())))
        
        # Enhanced Schematic with larger markers and spacing
        fig_topo = go.Figure()
        
        # Determine grid size based on GPU count or shard count
        cols = 4 if num_gpus >= 4 else num_gpus
        
        for i, fname in enumerate(unique_files):
            # Calculate coordinates for a larger, clearer grid
            x_pos = i % cols
            y_pos = -(i // cols)
            
            fig_topo.add_trace(go.Scatter(
                x=[x_pos], y=[y_pos],
                mode='markers+text',
                marker=dict(
                    size=100, # Significantly larger
                    symbol='square', 
                    color='#636EFA', 
                    line=dict(width=3, color='white')
                ),
                text=[f"<b>Shard {i}</b><br>{fname[:12]}..."],
                textposition="middle center",
                textfont=dict(color='white', size=11, family="monospace"),
                hoverinfo='text',
                hovertext=(
                    f"File: {fname}<br>"
                    f"Tensors: {list(tensor_to_file.values()).count(fname)}<br>"
                    f"Est. Size: {format_bytes(file_bytes.get(fname, 0)) if file_bytes.get(fname) else 'Unknown'}"
                )
            ))

        fig_topo.update_layout(
            height=600, # Larger height
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-0.5, cols - 0.5]),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-(len(unique_files)//cols) - 0.5, 0.5]),
            margin=dict(l=20, r=20, t=20, b=20),
            plot_bgcolor='rgba(0,0,0,0)',
            showlegend=False
        )
        
        st.plotly_chart(fig_topo, use_container_width=True)
        
    

    # --- 3. Tables and Search ---
    st.divider()
    q = st.text_input("Search tensors", value="", placeholder="e.g., q_proj, layer.0", key="tensor_search")
    
    col_table, col_summ = st.columns([2, 1])
    with col_table:
        rows = [{"tensor": t, "file": f} for t, f in sorted(tensor_to_file.items()) if not q or q.lower() in t.lower()]
        st.dataframe(rows, width="stretch", hide_index=True)
    
    with col_summ:
        st.markdown("##### Shard Summary")
        by_file = {}
        for f in tensor_to_file.values(): by_file[f] = by_file.get(f, 0) + 1
        summ = [{"file": f, "tensors": n, "size": format_bytes(file_bytes.get(f, 0)) if file_bytes.get(f) else "—"} 
                for f, n in sorted(by_file.items(), key=lambda x: (-x[1], x[0]))]
        st.dataframe(summ, use_container_width=True, hide_index=True)

    if total_size_bytes:
        st.caption(f"Index total_size: {format_bytes(total_size_bytes)}")

__all__ = ["render_shards_panel"]