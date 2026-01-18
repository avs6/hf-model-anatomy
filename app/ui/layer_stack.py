# app/ui/layer_stack.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import streamlit as st

from anatomy.analyze.kv_cache import estimate_kv_cache, format_bytes
from anatomy.normalize.canonical import CanonicalModelSpec


@dataclass(frozen=True)
class LayerShapes:
    hidden_size: Optional[int]
    heads_q: Optional[int]
    heads_kv: Optional[int]
    head_dim: Optional[int]


def _safe_int(x) -> Optional[int]:
    try:
        v = int(x)
        return v if v > 0 else None
    except Exception:
        return None


def _get_shapes(spec: CanonicalModelSpec) -> LayerShapes:
    # These may or may not exist depending on your CanonicalModelSpec
    hidden = _safe_int(getattr(spec, "hidden_size", None))
    hq = _safe_int(getattr(spec, "heads_q", None))
    hkv = _safe_int(getattr(spec, "heads_kv", None))
    hd = _safe_int(getattr(spec, "head_dim", None))
    return LayerShapes(hidden_size=hidden, heads_q=hq, heads_kv=hkv, head_dim=hd)


def _infer_attention_type(hq: int | None, hkv: int | None) -> str:
    if not hq:
        return "unknown"
    if not hkv or hkv == hq:
        return "MHA"
    if hkv == 1:
        return "MQA"
    if 1 < hkv < hq:
        return "GQA"
    return "unknown"


def _render_layer_stack_plotly(*, n_layers: int, selected: int) -> None:
    try:
        import plotly.graph_objects as go
    except Exception:
        st.error("Plotly not available. Install with: uv pip install plotly")
        return

    # simple stacked rectangles with a highlight
    x0, x1 = 0.15, 0.85
    y0 = 0
    shapes = []
    annotations = []

    for i in range(n_layers):
        y1 = y0 + 1
        is_sel = (i == selected)
        shapes.append(
            dict(
                type="rect",
                xref="paper",
                yref="y",
                x0=x0,
                x1=x1,
                y0=y0,
                y1=y1,
                line=dict(width=2 if is_sel else 1),
                fillcolor="rgba(59,130,246,0.35)" if is_sel else "rgba(148,163,184,0.18)",
            )
        )
        if n_layers <= 48:  # avoid clutter
            annotations.append(
                dict(
                    x=0.02,
                    y=(y0 + y1) / 2,
                    xref="paper",
                    yref="y",
                    text=f"L{i}",
                    showarrow=False,
                    font=dict(size=10),
                )
            )
        y0 = y1

    fig = go.Figure()
    fig.update_layout(
        height=min(900, max(320, 18 * n_layers)),
        margin=dict(l=10, r=10, t=20, b=10),
        xaxis=dict(visible=False, range=[0, 1]),
        yaxis=dict(visible=False, range=[0, n_layers]),
        shapes=shapes,
        annotations=annotations,
        title="Transformer layer stack (select a layer)",
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_shapes_card(*, shapes: LayerShapes, batch_size: int, seq_len: int, dtype: str, bytes_per_layer: int) -> None:
    hq = shapes.heads_q
    hkv = shapes.heads_kv or hq
    hd = shapes.head_dim
    attn_type = _infer_attention_type(hq, hkv)

    st.markdown("###### Selected layer details")

    c1, c2, c3 = st.columns(3)
    c1.metric("Attention type", attn_type)
    c2.metric("KV / layer", format_bytes(int(bytes_per_layer)))
    c3.metric("dtype", str(dtype))

    st.markdown("**Approx tensor shapes (toy / best-effort)**")
    # Only show if we have enough fields
    if hq and hkv and hd:
        st.code(
            "\n".join(
                [
                    f"Q: [batch={batch_size}, heads_q={hq}, T={seq_len}, head_dim={hd}]",
                    f"K: [batch={batch_size}, heads_kv={hkv}, T={seq_len}, head_dim={hd}]",
                    f"V: [batch={batch_size}, heads_kv={hkv}, T={seq_len}, head_dim={hd}]",
                ]
            ),
            language="text",
        )
    else:
        st.caption("Missing heads/head_dim in normalized spec; cannot print Q/K/V shapes.")

    if shapes.hidden_size and hq and hd:
        st.markdown("**Projection dims (toy)**")
        st.code(
            "\n".join(
                [
                    f"hidden_size = {shapes.hidden_size}",
                    f"heads_q × head_dim = {hq} × {hd} = {hq * hd}",
                    "Commonly: hidden_size ≈ heads_q × head_dim",
                ]
            ),
            language="text",
        )


def render_layer_stack_panel(
    spec: CanonicalModelSpec,
    *,
    batch_size: int,
    seq_len: int,
    dtype: str,
) -> None:
    layers = _safe_int(getattr(spec, "n_layers", 0)) or 0
    if layers <= 0:
        st.info("No layer count available (spec.n_layers missing).")
        return

    shapes = _get_shapes(spec)

    left, right = st.columns([1.2, 1.0])

    with left:
        selected = st.slider(
            "Select layer",
            min_value=0,
            max_value=max(0, layers - 1),
            value=0,
            step=1,
            key="layer_stack_selected",
        )
        _render_layer_stack_plotly(n_layers=int(layers), selected=int(selected))

    with right:
        # KV bytes per layer is constant across layers in this simplified estimator
        est = estimate_kv_cache(
            spec=spec,
            batch_size=int(batch_size),
            seq_len=int(seq_len),
            dtype=str(dtype),
        )
        _render_shapes_card(
            shapes=shapes,
            batch_size=int(batch_size),
            seq_len=int(seq_len),
            dtype=str(dtype),
            bytes_per_layer=int(est.bytes_per_layer),
        )
