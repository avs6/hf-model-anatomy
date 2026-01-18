# app/ui/attention_studio.py
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal, Tuple

import streamlit as st

from anatomy.analyze.kv_cache import estimate_kv_cache, format_bytes
from anatomy.normalize.canonical import CanonicalModelSpec


VizMode = Literal["Auto (from model)", "MHA", "GQA", "MQA"]


@dataclass(frozen=True)
class HeadsInfo:
    heads_q: int
    heads_kv_model: int
    head_dim: int
    layers: int
    inferred: str


def _infer_attention_type(heads_q: int, heads_kv: int) -> str:
    if heads_q <= 0:
        return "unknown"
    if heads_kv <= 0 or heads_kv == heads_q:
        return "MHA"
    if heads_kv == 1:
        return "MQA"
    if 1 < heads_kv < heads_q:
        return "GQA"
    return "unknown"


def _safe_int(x) -> int:
    try:
        return int(x or 0)
    except Exception:
        return 0


def _get_heads_info(spec: CanonicalModelSpec) -> HeadsInfo:
    hq = _safe_int(getattr(spec, "heads_q", 0))
    hkv = _safe_int(getattr(spec, "heads_kv", 0))
    hd = _safe_int(getattr(spec, "head_dim", 0))
    layers = _safe_int(getattr(spec, "n_layers", 0))
    inferred = _infer_attention_type(hq, hkv)
    return HeadsInfo(
        heads_q=hq,
        heads_kv_model=hkv,
        head_dim=hd,
        layers=layers,
        inferred=inferred,
    )


def _effective_kv_heads_for_mode(*, heads_q: int, heads_kv_model: int, mode: str, override: int | None) -> Tuple[str, int]:
    """
    Returns (mode_to_draw, heads_kv_for_viz)

    Important: This is what fixes "graph doesn't change when switching MHA/GQA/MQA".
    We must drive the chart from the selected mode, not only from spec inference.
    """
    mode = (mode or "Auto (from model)").strip()

    if mode.startswith("Auto"):
        mode_to_draw = _infer_attention_type(heads_q, heads_kv_model)
        if mode_to_draw == "unknown":
            mode_to_draw = "GQA"
    else:
        mode_to_draw = mode

    if mode_to_draw == "MHA":
        return mode_to_draw, max(1, heads_q)
    if mode_to_draw == "MQA":
        return mode_to_draw, 1
    # GQA:
    if override is not None and int(override) > 0:
        return mode_to_draw, int(override)
    return mode_to_draw, max(1, heads_kv_model)


def _build_mapping_lines(*, heads_q: int, heads_kv: int) -> List[Tuple[int, int]]:
    """
    Returns list of (q_idx, kv_idx).
    GQA mapping is uniform groups: Q heads partitioned across KV heads.
    """
    lines: List[Tuple[int, int]] = []
    if heads_q <= 0 or heads_kv <= 0:
        return lines

    # Many Q -> few KV (or 1:1)
    for q in range(heads_q):
        kv = int((q * heads_kv) // heads_q)  # stable bucket mapping
        if kv >= heads_kv:
            kv = heads_kv - 1
        lines.append((q, kv))
    return lines


def _render_head_fanout_plotly(*, heads_q: int, heads_kv: int, title: str) -> None:
    """
    Plotly-only (no matplotlib). Uses Streamlit's built-in plotly support.
    """
    try:
        import plotly.graph_objects as go
    except Exception:
        st.error("Plotly is not available. Install with: uv pip install plotly")
        return

    if heads_q <= 0 or heads_kv <= 0:
        st.info("Not enough info to visualize (need heads_q and heads_kv).")
        return

    # Keep it readable for huge head counts
    # (We still compute mapping, but we cap displayed nodes/labels.)
    max_display_q = 64
    max_display_kv = 32

    q_display = min(heads_q, max_display_q)
    kv_display = min(heads_kv, max_display_kv)

    # Node positions
    # left: Q heads, right: KV heads
    q_y = list(reversed([i for i in range(q_display)]))
    kv_y = list(reversed([i for i in range(kv_display)]))

    x_q = 0.05
    x_kv = 0.95

    # Build mapping lines (full), then filter to displayed subset
    mapping = _build_mapping_lines(heads_q=heads_q, heads_kv=heads_kv)

    xs = []
    ys = []
    for q, kv in mapping:
        if q >= q_display or kv >= kv_display:
            continue
        # line segment from Q to KV
        xs += [x_q, x_kv, None]
        ys += [q_y[q], kv_y[kv], None]

    fig = go.Figure()

    # Lines
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="lines",
            line=dict(width=1),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    # Q nodes
    fig.add_trace(
        go.Scatter(
            x=[x_q] * q_display,
            y=q_y,
            mode="markers+text",
            text=[f"Q{i}" for i in range(q_display)],
            textposition="middle left",
            marker=dict(size=10),
            name="Q heads",
            hovertemplate="Query head: %{text}<extra></extra>",
            showlegend=False,
        )
    )

    # KV nodes
    fig.add_trace(
        go.Scatter(
            x=[x_kv] * kv_display,
            y=kv_y,
            mode="markers+text",
            text=[f"KV{i}" for i in range(kv_display)],
            textposition="middle right",
            marker=dict(size=10),
            name="KV heads",
            hovertemplate="KV head: %{text}<extra></extra>",
            showlegend=False,
        )
    )

    # Title + layout
    subtitle = ""
    if heads_q > q_display or heads_kv > kv_display:
        subtitle = f" (showing Q≤{q_display}, KV≤{kv_display})"

    fig.update_layout(
        title=f"{title}{subtitle}",
        margin=dict(l=20, r=20, t=60, b=20),
        height=520,
        xaxis=dict(visible=False, range=[0, 1]),
        yaxis=dict(visible=False),
    )

    st.plotly_chart(fig, use_container_width=True)


def render_attention_studio(
    spec: CanonicalModelSpec,
    *,
    batch_size: int,
    seq_len: int,
    dtype: str,
) -> None:
    """
    Option A (Phase 2.3.1): interactive head fan-out chart (Plotly),
    driven by a visualization mode + optional KV-head override.
    """
    info = _get_heads_info(spec)

    if info.heads_q <= 0:
        st.info("This model config does not expose heads_q; cannot render head fan-out.")
        return

    # Controls
    c1, c2, c3 = st.columns([2, 2, 2])
    with c1:
        mode = st.selectbox(
            "Visualize as",
            ["Auto (from model)", "MHA", "GQA", "MQA"],
            index=0,
            key="attn_studio_mode",
        )
    with c2:
        allow_override = st.checkbox(
            "Override KV heads (what-if)",
            value=False,
            key="attn_studio_override_on",
            help="Lets you see how KV memory + mapping changes if you change KV head count.",
        )
    with c3:
        # placeholder column for balance; keeps layout stable
        st.write("")

    override_val: int | None = None
    if allow_override:
        # Ensure max >= min (avoid Streamlit slider error for heads_q==1)
        max_kv = max(1, info.heads_q)
        override_val = st.slider(
            "KV heads override",
            min_value=1,
            max_value=max_kv,
            value=min(max(1, info.heads_kv_model or 1), max_kv),
            step=1,
            key="attn_studio_heads_kv_override",
        )

    mode_to_draw, heads_kv_for_viz = _effective_kv_heads_for_mode(
        heads_q=int(info.heads_q),
        heads_kv_model=int(info.heads_kv_model),
        mode=str(mode),
        override=override_val,
    )

    inferred = info.inferred
    st.caption(
        f"Detected from config: **{inferred}**  ·  Using for visualization: **{mode_to_draw}**  "
        f"(heads_q={info.heads_q}, heads_kv={heads_kv_for_viz})"
    )

    # KV estimate comparison (actual vs what-if)
    # We compute *what-if* using heads_kv_override passed into estimate_kv_cache
    est_actual = estimate_kv_cache(
        spec=spec,
        batch_size=int(batch_size),
        seq_len=int(seq_len),
        dtype=str(dtype),
        heads_kv_override=None,
    )

    est_whatif = estimate_kv_cache(
        spec=spec,
        batch_size=int(batch_size),
        seq_len=int(seq_len),
        dtype=str(dtype),
        heads_kv_override=int(heads_kv_for_viz) if heads_kv_for_viz > 0 else None,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Mode", mode_to_draw)
    m2.metric("Q heads", int(info.heads_q))
    m3.metric("KV heads", int(heads_kv_for_viz))
    m4.metric("Head dim", int(info.head_dim) if info.head_dim else 0)

    k1, k2, k3 = st.columns(3)
    k1.metric("KV total (actual)", format_bytes(int(est_actual.bytes_total)))
    k2.metric("KV total (what-if)", format_bytes(int(est_whatif.bytes_total)))
    delta = int(est_whatif.bytes_total) - int(est_actual.bytes_total)
    sign = "+" if delta >= 0 else ""
    k3.metric("Δ (what-if - actual)", f"{sign}{format_bytes(abs(delta))}" if delta else "0 B")

    # Plotly fan-out
    st.markdown("##### Head fan-out mapping")
    if mode_to_draw == "MHA":
        title = "MHA: each Q head has its own KV head (1:1)"
    elif mode_to_draw == "MQA":
        title = "MQA: all Q heads share a single KV head (many:1)"
    else:
        title = "GQA: Q heads share a smaller set of KV heads (grouped)"

    _render_head_fanout_plotly(
        heads_q=int(info.heads_q),
        heads_kv=int(heads_kv_for_viz),
        title=title,
    )

    st.markdown(
        """
**What you're seeing**
- **MHA**: Q0→KV0, Q1→KV1, ... (no sharing)
- **GQA**: multiple Q heads map into fewer KV heads (group sharing)
- **MQA**: all Q heads map into KV0 (max sharing)

This is a **shape-level visualization**. It does not require runtime hooks and is safe for static config analysis.
"""
    )
