# app/ui/attention_intuition.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import streamlit as st

try:
    import plotly.graph_objects as go
except Exception:  # pragma: no cover
    go = None  # plotly optional

from anatomy.normalize.canonical import CanonicalModelSpec


@dataclass(frozen=True)
class AttentionTypeInfo:
    kind: str  # "MHA" | "GQA" | "MQA" | "unknown"
    heads_q: int
    heads_kv: int
    note: str


def infer_attention_type(spec: CanonicalModelSpec) -> AttentionTypeInfo:
    """
    Best-effort inference using normalized CanonicalModelSpec fields.
    - MHA: heads_kv == heads_q (or heads_kv missing)
    - MQA: heads_kv == 1
    - GQA: 1 < heads_kv < heads_q
    """
    hq = int(getattr(spec, "heads_q", None) or 0)
    hkv = int(getattr(spec, "heads_kv", None) or 0)

    if hq <= 0:
        return AttentionTypeInfo("unknown", hq, hkv, "Missing heads_q in normalized spec.")

    if hkv <= 0:
        return AttentionTypeInfo("MHA", hq, hkv, "heads_kv missing → assuming classic MHA.")

    if hkv == hq:
        return AttentionTypeInfo("MHA", hq, hkv, "heads_kv == heads_q")
    if hkv == 1:
        return AttentionTypeInfo("MQA", hq, hkv, "heads_kv == 1")
    if 1 < hkv < hq:
        return AttentionTypeInfo("GQA", hq, hkv, "1 < heads_kv < heads_q")
    return AttentionTypeInfo("unknown", hq, hkv, "Unusual head configuration.")


def _render_head_sharing_plotly(
    *,
    heads_q: int,
    heads_kv: int,
    title: str = "Head sharing (Q heads → KV heads)",
) -> None:
    """
    Plotly visualization: Q heads on left, KV heads on right,
    with edges showing which Q head maps to which KV head.

    Mapping rule:
      kv_idx = floor(q_idx * heads_kv / heads_q)
    """
    if go is None:
        st.info("Plotly not installed. Install with: `uv pip install plotly`")
        return

    if heads_q <= 0:
        st.warning("heads_q is missing; cannot render head-sharing diagram.")
        return

    if heads_kv <= 0:
        heads_kv = heads_q  # treat as MHA for visualization

    # Limit to avoid insane render for huge head counts
    max_heads = 64
    clipped = False
    hq = int(heads_q)
    hkv = int(heads_kv)
    if hq > max_heads:
        hq = max_heads
        clipped = True
    if hkv > max_heads:
        hkv = max_heads
        clipped = True

    # Node positions
    x_q = 0.05
    x_kv = 0.95

    # Spread nodes vertically
    def _ys(n: int) -> list[float]:
        if n == 1:
            return [0.5]
        step = 1.0 / (n - 1)
        return [i * step for i in range(n)]

    y_q = _ys(hq)
    y_kv = _ys(hkv)

    # Map Q -> KV
    def map_q_to_kv(q_idx: int) -> int:
        # stable mapping even with clipping
        return int((q_idx * hkv) // hq)

    # Build line segments
    xs = []
    ys = []
    for qi in range(hq):
        kvi = map_q_to_kv(qi)
        kvi = min(max(kvi, 0), hkv - 1)
        xs += [x_q, x_kv, None]
        ys += [y_q[qi], y_kv[kvi], None]

    fig = go.Figure()

    # edges
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="lines",
            hoverinfo="skip",
            line=dict(width=1),
            name="Q→KV",
        )
    )

    # Q nodes
    fig.add_trace(
        go.Scatter(
            x=[x_q] * hq,
            y=y_q,
            mode="markers+text",
            text=[f"Q{idx}" for idx in range(hq)],
            textposition="middle left",
            marker=dict(size=10),
            name="Q heads",
        )
    )

    # KV nodes
    fig.add_trace(
        go.Scatter(
            x=[x_kv] * hkv,
            y=y_kv,
            mode="markers+text",
            text=[f"KV{idx}" for idx in range(hkv)],
            textposition="middle right",
            marker=dict(size=12),
            name="KV heads",
        )
    )

    fig.update_layout(
        title=title,
        showlegend=False,
        height=520,
        margin=dict(l=30, r=30, t=60, b=30),
        xaxis=dict(visible=False, range=[0, 1]),
        yaxis=dict(visible=False, range=[-0.05, 1.05]),
    )

    st.plotly_chart(fig, use_container_width=True)

    if clipped:
        st.caption("Note: diagram clipped to 64 heads for readability.")


def attention_intuition_panel(
    spec: CanonicalModelSpec,
    *,
    expanded: bool = True,
) -> None:
    """
    Option A panel: clear, labeled attention type + plotly head sharing diagram.
    Now includes a "Visualize as" override so the diagram can switch between MHA/GQA/MQA.
    """
    st.markdown("---")
    st.subheader("Attention Intuition (Option A)")

    info = infer_attention_type(spec)

    # ---- Override control (this is what will change the plot) ----
    viz_default = info.kind if info.kind in ("MHA", "GQA", "MQA") else "GQA"
    viz_mode = st.selectbox(
        "Visualize as",
        ["GQA", "MHA", "MQA"],
        index=["GQA", "MHA", "MQA"].index(viz_default),
        key="attn_viz_mode_option_a",
        help="This only changes the visualization mapping (not the model).",
    )

    # ---- Determine heads to render based on override ----
    heads_q = int(info.heads_q or 0)
    if heads_q <= 0:
        st.warning("Missing heads_q; cannot render.")
        return

    # inferred kv heads (fallback to heads_q if missing)
    inferred_kv = int(info.heads_kv or heads_q)

    if viz_mode == "MHA":
        render_kv = heads_q
        render_note = "Visualizing as **MHA** (KV heads = Q heads)."
    elif viz_mode == "MQA":
        render_kv = 1
        render_note = "Visualizing as **MQA** (single KV head shared)."
    else:
        render_kv = inferred_kv
        render_note = f"Visualizing as **GQA** (KV heads = {render_kv})."

    c1, c2, c3 = st.columns(3)
    c1.metric("Attention type (inferred)", info.kind)
    c2.metric("Q heads", heads_q)
    c3.metric("KV heads (viz)", render_kv)

    st.caption(render_note)
    if info.note:
        st.caption(info.note)

    if expanded:
        hd = getattr(spec, "head_dim", None)
        layers = getattr(spec, "n_layers", None)
        c4, c5 = st.columns(2)
        c4.metric("Head dim", int(hd) if hd else "—")
        c5.metric("Layers", int(layers) if layers else "—")

    _render_head_sharing_plotly(
        heads_q=heads_q,
        heads_kv=render_kv,
        title=f"{viz_mode}: Q heads → KV heads mapping",
    )



__all__ = ["attention_intuition_panel", "infer_attention_type"]
