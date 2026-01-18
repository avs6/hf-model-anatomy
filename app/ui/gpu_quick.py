# app/ui/gpu_quick.py
from __future__ import annotations

import math
from typing import List, Tuple

import streamlit as st

try:
    import plotly.graph_objects as go
except Exception:  # pragma: no cover
    go = None  # Plotly optional; fall back to table-only/no-diagram.

from anatomy.analyze.gpu_budget import compute_single_gpu_estimate, bytes_to_gib
from anatomy.analyze.kv_cache import format_bytes
from anatomy.hardware.gpus import GPU_PROFILES
from anatomy.normalize.canonical import CanonicalModelSpec


def _draw_single_gpu_breakdown_plotly(
    *,
    vram_gib: float,
    reserve_gib: float,
    overhead_gib: float,
    weights_gib: float,
    kv_gib: float,
) -> None:
    """
    Single GPU breakdown (Reserve/Overhead/Weights/KV/Free) using Plotly.
    """
    used = float(reserve_gib) + float(overhead_gib) + float(weights_gib) + float(kv_gib)
    free = max(0.0, float(vram_gib) - used)

    labels = ["Reserve", "Overhead", "Weights", "KV", "Free"]
    values = [float(reserve_gib), float(overhead_gib), float(weights_gib), float(kv_gib), float(free)]

    if go is None:
        st.info("Plotly not available; skipping chart.")
        st.write(dict(zip(labels, values)))
        return

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=labels,
            y=values,
            hovertemplate="%{x}: %{y:.3f} GiB<extra></extra>",
            name="",
        )
    )
    fig.update_layout(
        height=320,
        margin=dict(l=10, r=10, t=10, b=10),
        yaxis_title="GiB",
        title=dict(text="Single-GPU VRAM breakdown", x=0.0),
        showlegend=False,
    )
    fig.update_xaxes(tickangle=15)

    # Unique key avoids Streamlit DuplicateElementId
    st.plotly_chart(fig, use_container_width=True, key="sg_vram_breakdown_plotly")


def _gpu_circle_positions(n: int, radius: float = 1.0) -> List[Tuple[float, float]]:
    # Arrange GPUs on a circle for a clean topology drawing.
    if n <= 0:
        return []
    if n == 1:
        return [(0.0, 0.0)]
    pts: List[Tuple[float, float]] = []
    for i in range(n):
        theta = 2.0 * math.pi * (i / n)
        pts.append((radius * math.cos(theta), radius * math.sin(theta)))
    return pts


def _logical_fabric_edges(n: int, mode: str) -> List[Tuple[int, int]]:
    """
    "Nice" logical interconnect. This is NOT a true HGX topology;
    it is an illustrative graph so users can reason about connectivity.

    mode:
      - "Ring": i -> i+1 (and last to first)
      - "Full mesh": all pairs
      - "Star (GPU0 hub)": connect all to 0
    """
    n = int(n)
    if n <= 1:
        return []
    edges: List[Tuple[int, int]] = []

    if mode == "Full mesh":
        for i in range(n):
            for j in range(i + 1, n):
                edges.append((i, j))
        return edges

    if mode == "Star (GPU0 hub)":
        for i in range(1, n):
            edges.append((0, i))
        return edges

    # Ring (default)
    for i in range(n):
        edges.append((i, (i + 1) % n))
    return edges


def _render_gpu_fabric_diagram_plotly(*, n_gpus: int, mode: str) -> None:
    """
    Replaces any prior mermaid "NVLink fabric" diagram with a Plotly diagram that
    updates dynamically with GPU count.
    """
    if go is None:
        st.info("Plotly not available; skipping GPU fabric diagram.")
        return

    n = int(n_gpus)
    if n <= 0:
        return

    pts = _gpu_circle_positions(n, radius=1.0)
    edges = _logical_fabric_edges(n, mode=mode)

    # Build line segments for edges (None breaks between segments)
    ex: List[float] = []
    ey: List[float] = []
    for a, b in edges:
        x1, y1 = pts[a]
        x2, y2 = pts[b]
        ex += [x1, x2, None]
        ey += [y1, y2, None]

    fig = go.Figure()

    # Edges
    if edges:
        fig.add_trace(
            go.Scatter(
                x=ex,
                y=ey,
                mode="lines",
                line=dict(width=2),
                hoverinfo="skip",
                name="Links",
            )
        )

    # Nodes
    nx = [p[0] for p in pts]
    ny = [p[1] for p in pts]
    labels = [f"GPU{i}" for i in range(n)]
    fig.add_trace(
        go.Scatter(
            x=nx,
            y=ny,
            mode="markers+text",
            text=labels,
            textposition="bottom center",
            marker=dict(size=16),
            hovertemplate="%{text}<extra></extra>",
            name="GPUs",
        )
    )

    fig.update_layout(
        height=300,
        margin=dict(l=10, r=10, t=10, b=10),
        showlegend=False,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False, scaleanchor="x", scaleratio=1),
        title=dict(text="GPU interconnect (logical / illustrative)", x=0.0),
    )

    # Unique key avoids DuplicateElementId if this panel is rendered multiple times
    st.plotly_chart(fig, use_container_width=True, key="sg_gpu_fabric_plotly")


def single_gpu_quick_panel(
    spec: CanonicalModelSpec,
    *,
    weights_bytes_total: int,
    batch_size: int,
    seq_len: int,
    kv_dtype: str,
) -> dict:
    """
    A clean, self-contained “quick estimator” for single-GPU fit checks.
    Does NOT interfere with the multi-GPU placement panel.

    Returns a JSON-serializable dict for export.
    """
    st.subheader("Single-GPU quick estimator")

    st.caption(
        "Fast sanity-check for **one GPU**. Includes reserve + optional overhead. "
        "You can optionally model TP/PP effects to approximate engine sharding."
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        gpu_name = st.selectbox(
            "GPU profile",
            list(GPU_PROFILES.keys()),
            index=0,
            key="sg_gpu_profile",
        )
    with c2:
        reserve_pct = (
            st.slider(
                "VRAM reserve %",
                min_value=0,
                max_value=50,
                value=15,
                step=5,
                key="sg_reserve_pct",
            )
            / 100.0
        )
    with c3:
        overhead_gib = st.number_input(
            "Overhead (GiB)",
            min_value=0.0,
            value=0.0,
            step=0.5,
            key="sg_overhead_gib",
            help="Optional per-GPU overhead: allocator, CUDA workspaces, activations, fragmentation.",
        )
    with c4:
        st.write("")  # spacer

    m1, m2 = st.columns(2)
    with m1:
        weights_mode_label = st.selectbox(
            "Weights placement",
            ["replicated (single GPU)", "tp_sharded (approx)"],
            index=0,
            key="sg_weights_mode_label",
        )
        weights_mode = "replicated" if weights_mode_label.startswith("replicated") else "tp_sharded"
    with m2:
        kv_mode_label = st.selectbox(
            "KV cache placement",
            ["replicated (worst-case)", "tp_sharded (best-case)"],
            index=0,
            key="sg_kv_mode_label",
        )
        kv_mode = "replicated" if kv_mode_label.startswith("replicated") else "tp_sharded"

    st.markdown("##### Optional: approximate TP/PP sharding effect")
    s1, s2, s3 = st.columns(3)
    with s1:
        tp = st.number_input("TP (for estimate)", min_value=1, value=1, step=1, key="sg_tp")
    with s2:
        pp = st.number_input("PP (for estimate)", min_value=1, value=1, step=1, key="sg_pp")
    with s3:
        st.write("")

    prof = GPU_PROFILES[gpu_name]
    est = compute_single_gpu_estimate(
        spec=spec,
        vram_gib=float(prof.vram_gib),
        reserve_pct=float(reserve_pct),
        overhead_gib=float(overhead_gib),
        weights_bytes_total=int(weights_bytes_total),
        batch_size=int(batch_size),
        seq_len=int(seq_len),
        kv_dtype=str(kv_dtype),
        weights_mode=weights_mode,  # type: ignore
        kv_mode=kv_mode,  # type: ignore
        tp=int(tp),
        pp=int(pp),
    )

    vram_gib = bytes_to_gib(est.vram_bytes)
    reserve_gib = bytes_to_gib(est.reserve_bytes)
    overhead_gib_v = bytes_to_gib(est.overhead_bytes)
    weights_gib = bytes_to_gib(est.weights_bytes)
    kv_gib = bytes_to_gib(est.kv_bytes)

    a, b, c, d, e = st.columns(5)
    a.metric("VRAM", f"{vram_gib:.0f} GiB")
    b.metric("Usable", f"{bytes_to_gib(est.usable_bytes):.2f} GiB")
    c.metric("Fits?", "YES" if est.fits else "NO")
    d.metric("Weights", format_bytes(est.weights_bytes))
    e.metric("KV", format_bytes(est.kv_bytes))

    st.write(
        f"**Total used:** {format_bytes(est.total_bytes)}  •  "
        f"**Headroom:** {format_bytes(est.headroom_bytes)}"
    )

    if est.max_seq_under_budget is not None:
        st.info(f"Max context under this budget (approx): **{est.max_seq_under_budget:,} tokens**")

    if est.notes:
        st.caption(est.notes)

    _draw_single_gpu_breakdown_plotly(
        vram_gib=vram_gib,
        reserve_gib=reserve_gib,
        overhead_gib=overhead_gib_v,
        weights_gib=weights_gib,
        kv_gib=kv_gib,
    )

    # -----------------------------
    # Dynamic GPU fabric diagram (Plotly)
    # Replaces the old mermaid NVLink snippet (if you had one).
    # -----------------------------
    st.divider()
    st.markdown("##### GPU fabric (logical diagram)")

    ctop1, ctop2 = st.columns([1, 2])
    with ctop1:
        topo_gpus = st.selectbox(
            "GPU count (diagram)",
            options=[1, 2, 4, 8, 16],
            index=2,  # 4
            key="sg_topo_gpu_count",
            help="This is an illustrative diagram (not guaranteed to match exact HGX wiring).",
        )
    with ctop2:
        topo_mode = st.selectbox(
            "Link pattern",
            ["Ring", "Star (GPU0 hub)", "Full mesh"],
            index=0,
            key="sg_topo_mode",
        )

    st.caption(
        "This is a **logical** connectivity view for intuition. "
        "Real HGX/NVSwitch/NVLink topologies vary by platform."
    )
    _render_gpu_fabric_diagram_plotly(n_gpus=int(topo_gpus), mode=str(topo_mode))

    # JSON-serializable payload
    return {
        "gpu_profile": prof.name,
        "vram_gib": float(prof.vram_gib),
        "reserve_pct": float(reserve_pct),
        "overhead_gib": float(overhead_gib),
        "weights_mode": weights_mode,
        "kv_mode": kv_mode,
        "tp_estimate": int(tp),
        "pp_estimate": int(pp),
        "weights_bytes_total": int(weights_bytes_total),
        "batch_size": int(batch_size),
        "seq_len": int(seq_len),
        "kv_dtype": str(kv_dtype),
        "result": {
            "usable_bytes": int(est.usable_bytes),
            "weights_bytes": int(est.weights_bytes),
            "kv_bytes": int(est.kv_bytes),
            "total_bytes": int(est.total_bytes),
            "headroom_bytes": int(est.headroom_bytes),
            "fits": bool(est.fits),
            "max_seq_under_budget": int(est.max_seq_under_budget) if est.max_seq_under_budget is not None else None,
        },
        "topology_demo": {
            "gpu_count": int(topo_gpus),
            "mode": str(topo_mode),
        },
    }
