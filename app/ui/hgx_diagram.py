from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import streamlit as st
import plotly.graph_objects as go

@dataclass(frozen=True)
class GpuBox:
    idx: int
    stage: Optional[int]
    reserve: str
    weights: str
    kv: str
    total: str
    headroom: str
    active: bool
    total_bytes: int

def _bytes_to_human_gib(b: int) -> str:
    gib = b / (1024**3)
    return f"{gib:.2f} GiB"

def _get_nvlink_pairs(g: int) -> List[tuple[int, int]]:
    pairs: List[tuple[int, int]] = []
    if g == 8:
        row0, row1 = [0, 1, 2, 3], [4, 5, 6, 7]
        for r in (row0, row1):
            pairs += [(r[i], r[i + 1]) for i in range(len(r) - 1)]
        pairs += [(0, 4), (1, 5), (2, 6), (3, 7), (1, 4), (2, 7)]
    else:
        for i in range(g):
            if (i + 1) % 4 != 0 and (i + 1) < g: pairs.append((i, i + 1))
            if (i + 4) < g: pairs.append((i, i + 4))
    return pairs

def render_physical_layout(
    *,
    title: str,
    gpu_profile_name: str,
    gpus: int,
    vram_bytes: int,
    stage_of_gpu: List[Optional[int]],
    reserve_bytes: int,
    weights_per_gpu: List[int],
    kv_per_gpu: List[int],
) -> None:
    g = int(max(1, gpus))
    vram_gib_per_gpu = float(vram_bytes) / (1024**3)
    
    # ---- 1. Data Aggregation & Cluster Summary ----
    boxes: List[GpuBox] = []
    agg_used_bytes = 0
    for i in range(g):
        stage = stage_of_gpu[i] if i < len(stage_of_gpu) else None
        w = int(weights_per_gpu[i]) if i < len(weights_per_gpu) else 0
        k = int(kv_per_gpu[i]) if i < len(kv_per_gpu) else 0
        total = int(reserve_bytes) + w + k
        agg_used_bytes += total
        
        boxes.append(GpuBox(
            idx=i, stage=stage,
            reserve=_bytes_to_human_gib(int(reserve_bytes)),
            weights=_bytes_to_human_gib(w),
            kv=_bytes_to_human_gib(k),
            total=_bytes_to_human_gib(total),
            headroom=_bytes_to_human_gib(int(vram_bytes) - total) if stage is not None else "—",
            active=stage is not None,
            total_bytes=total
        ))

    total_cap_gib = (vram_bytes * g) / (1024**3)
    used_gib = agg_used_bytes / (1024**3)
    util_pct = (used_gib / total_cap_gib * 100) if total_cap_gib > 0 else 0

    st.markdown(f"### {title}")
    m1, m2, m3 = st.columns(3)
    m1.metric("Cluster VRAM Used", f"{used_gib:.1f} / {total_cap_gib:.1f} GiB")
    m2.metric("Aggregate Util", f"{util_pct:.1f}%")
    m3.metric("Deployment", f"{g}x {gpu_profile_name}")

    c1, c2, c3 = st.columns(3)
    with c1: show_nvlink = st.checkbox("Show Fabric", value=True)
    with c2: use_heatmap = st.checkbox("Heatmap Mode", value=True)
    with c3: highlight_stages = st.toggle("Sync Pipeline Stages", value=True, help="Hovering over a GPU highlights all GPUs in that Stage")

    # ---- 2. Dynamic Grid Logic ----
    num_cols = 4
    num_rows = (g + num_cols - 1) // num_cols
    coords = {i: (i % num_cols, -(i // num_cols)) for i in range(g)}

    fig = go.Figure()

    # NVLink Lines
    if show_nvlink:
        ex, ey = [], []
        for a, b in _get_nvlink_pairs(g):
            ex.extend([coords[a][0], coords[b][0], None])
            ey.extend([coords[a][1], coords[b][1], None])
        fig.add_trace(go.Scatter(x=ex, y=ey, line=dict(width=1, color='rgba(148,163,184,0.2)'), mode='lines', hoverinfo='none'))

    # ---- 3. Render GPU Nodes with Stage Highlighting ----
    for i, box in enumerate(boxes):
        x, y = coords[i]
        u = (box.total_bytes / vram_bytes) * 100 if vram_bytes > 0 else 0
        stage_label = f"S{box.stage}" if box.active else "IDLE"
        
        # Color based on Heatmap or Activity
        if use_heatmap:
            color = "#22c55e" if u < 60 else ("#eab308" if u < 85 else "#ef4444")
        else:
            color = "#3b82f6" if box.active else "#475569"

        card_text = f"<b>GPU{box.idx} | {stage_label}</b><br>Tot: {box.total}"

        fig.add_trace(go.Scatter(
            x=[x], y=[y],
            mode='markers+text',
            name=f"Stage {stage_label}",
            # This group ID causes all traces in the group to react together
            legendgroup=stage_label if highlight_stages else None,
            marker=dict(size=115, color=color, symbol='square', line=dict(width=2, color='white')),
            text=[card_text],
            textposition="middle center",
            textfont=dict(color='white', size=9, family="monospace"),
            hoverinfo='text',
            hovertext=(
                f"<b>GPU {box.idx} - {stage_label}</b><br>"
                f"────────────────<br>"
                f"Reserve: {box.reserve}<br>"
                f"Weights: {box.weights}<br>"
                f"KV Cache: {box.kv}<br>"
                f"Headroom: {box.headroom}"
            ),
            showlegend=False
        ))

    fig.update_layout(
        margin=dict(l=10, r=10, t=10, b=10),
        height=280 * num_rows,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-0.6, 3.6]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-num_rows + 0.4, 0.6]),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        hoverlabel=dict(bgcolor="#1e293b", font_size=12, font_family="monospace")
    )

    st.plotly_chart(fig, use_container_width=True)