from __future__ import annotations

from typing import List, Optional

import streamlit as st
import plotly.graph_objects as go 

from anatomy.analyze.kv_cache import estimate_kv_cache, format_bytes
from anatomy.normalize.canonical import CanonicalModelSpec


def _bytes_to_gib(b: int) -> float:
    return float(b) / (1024**3)


def _gib_to_bytes(gib: float) -> int:
    return int(float(gib) * (1024**3))


def _safe_int(x: object, default: int = 0) -> int:
    try:
        return int(x)  # type: ignore[arg-type]
    except Exception:
        return default


def _attention_type(heads_q: int, heads_kv: int) -> str:
    if heads_q <= 0 or heads_kv <= 0:
        return "unknown"
    if heads_kv == heads_q:
        return "MHA"
    if heads_kv == 1:
        return "MQA"
    if 1 < heads_kv < heads_q:
        return "GQA"
    return "unknown"


def kv_cache_compact_panel(spec: CanonicalModelSpec) -> None:
    st.subheader("KV Cache (compact)")

    c1, c2, c3 = st.columns(3)
    with c1:
        batch = st.number_input("Batch", 1, 64, 1, step=1, key="kv_b_compact")
    with c2:
        seq = st.number_input("Seq", 128, 262144, 2048, step=128, key="kv_s_compact")
    with c3:
        dtype = st.selectbox("Dtype", ["bf16", "fp16", "fp32", "int8"], index=0, key="kv_d_compact")

    est = estimate_kv_cache(
        spec=spec,
        batch_size=int(batch),
        seq_len=int(seq),
        dtype=str(dtype),
        heads_kv_override=None,
    )

    heads_q = _safe_int(getattr(spec, "heads_q", None), 0)
    attn = _attention_type(heads_q, _safe_int(est.heads_kv, 0))

    g1, g2, g3, g4 = st.columns(4)
    g1.metric("Attention", attn)
    g2.metric("Total KV", format_bytes(est.bytes_total))
    g3.metric("Per-layer", format_bytes(est.bytes_per_layer))
    g4.metric("Δ / token", format_bytes(est.bytes_per_token))

    if est.notes:
        st.caption(est.notes)


def _plot_total_vs_per_layer(est) -> None:
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=["Total", "Per-layer"],
        y=[_bytes_to_gib(int(est.bytes_total)), _bytes_to_gib(int(est.bytes_per_layer))],
        marker_color=['#3b82f6', '#94a3b8']
    ))
    fig.update_layout(
        title=dict(text="KV memory breakdown", x=0, y=0.95, yanchor="top"),
        yaxis_title="GiB",
        margin=dict(l=10, r=10, t=80, b=10),
        height=360
    )
    st.plotly_chart(fig, use_container_width=True)


def _plot_kv_sweep(
    spec: CanonicalModelSpec,
    *,
    batch_size: int,
    dtype: str,
    seqs: List[int],
    title: str,
    budget_bytes: Optional[int] = None,
    heads_kv_override: Optional[int] = None,
) -> List[int]:
    totals_bytes: List[int] = []
    totals_gib: List[float] = []

    for s in seqs:
        e = estimate_kv_cache(
            spec=spec,
            batch_size=int(batch_size),
            seq_len=int(s),
            dtype=str(dtype),
            heads_kv_override=heads_kv_override,
        )
        totals_bytes.append(int(e.bytes_total))
        totals_gib.append(_bytes_to_gib(int(e.bytes_total)))

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=seqs, y=totals_gib, mode="lines+markers", name="KV Total"))

    if budget_bytes is not None and int(budget_bytes) > 0:
        fig.add_hline(
            y=_bytes_to_gib(int(budget_bytes)), 
            line_dash="dash", 
            line_color="red",
            annotation_text=f"Budget ({_bytes_to_gib(int(budget_bytes)):.2f} GiB)"
        )

    fig.update_layout(
        title=dict(text=title, x=0, y=0.95, yanchor="top"),
        xaxis_title="Sequence length (tokens)",
        yaxis_title="KV cache (GiB)",
        margin=dict(l=10, r=10, t=80, b=10),
        height=400,
        hovermode="x unified"
    )
    st.plotly_chart(fig, use_container_width=True)
    return totals_bytes


def _plot_per_layer_sweep(
    spec: CanonicalModelSpec,
    *,
    batch_size: int,
    dtype: str,
    seqs: List[int],
    title: str,
    heads_kv_override: Optional[int] = None,
) -> None:
    per_layer_gib: List[float] = []
    for s in seqs:
        e = estimate_kv_cache(
            spec=spec,
            batch_size=int(batch_size),
            seq_len=int(s),
            dtype=str(dtype),
            heads_kv_override=heads_kv_override,
        )
        per_layer_gib.append(_bytes_to_gib(int(e.bytes_per_layer)))

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=seqs, y=per_layer_gib, mode="lines+markers", name="Per-layer KV"))
    fig.update_layout(
        title=dict(text=title, x=0, y=0.95, yanchor="top"),
        xaxis_title="Sequence length (tokens)",
        yaxis_title="Per-layer KV (GiB)",
        margin=dict(l=10, r=10, t=80, b=10),
        height=400,
        hovermode="x unified"
    )
    st.plotly_chart(fig, use_container_width=True)


def _plot_compare_pure_baseline(
    spec: CanonicalModelSpec,
    *,
    batch_size: int,
    dtype: str,
    seqs: List[int],
    heads_kv_override: Optional[int] = None,
) -> None:
    actual: List[float] = []
    for s in seqs:
        e = estimate_kv_cache(
            spec=spec,
            batch_size=int(batch_size),
            seq_len=int(s),
            dtype=str(dtype),
            heads_kv_override=heads_kv_override,
        )
        actual.append(_bytes_to_gib(int(e.bytes_total)))

    heads_q = _safe_int(getattr(spec, "heads_q", None), 0)
    baseline: List[float] = []
    for s in seqs:
        e = estimate_kv_cache(
            spec=spec,
            batch_size=int(batch_size),
            seq_len=int(s),
            dtype=str(dtype),
            heads_kv_override=(heads_q if heads_q > 0 else None),
        )
        baseline.append(_bytes_to_gib(int(e.bytes_total)))

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=seqs, y=actual, mode="lines+markers", name="As configured"))
    fig.add_trace(go.Scatter(x=seqs, y=baseline, mode="lines+markers", name="Baseline (MHA)"))

    fig.update_layout(
        title=dict(text="KV vs context (compare baseline)", x=0, y=0.95, yanchor="top"),
        xaxis_title="Sequence length (tokens)",
        yaxis_title="KV cache (GiB)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=10, r=10, t=100, b=10),
        height=400,
        hovermode="x unified"
    )
    st.plotly_chart(fig, use_container_width=True)


def kv_cache_plots_panel(
    spec: CanonicalModelSpec,
    *,
    batch_size: int,
    seq_len: int,
    dtype: str,
    compare_pure_transformer: bool = False,
) -> None:
    # -----------------------------
    # KV heads override slider
    # -----------------------------
    heads_q = _safe_int(getattr(spec, "heads_q", None), 0)
    configured_heads_kv = _safe_int(getattr(spec, "heads_kv", None), 0) or (heads_q if heads_q else 0)

    st.markdown("##### Attention what-if (KV heads)")

    w1, w2, w3 = st.columns([2, 1, 1])
    with w1:
        apply_override = st.checkbox(
            "Apply KV heads override (what-if)",
            value=False,
            key="kv_apply_heads_override",
        )
    with w2:
        override_heads_kv = st.slider(
            "KV heads (override)",
            min_value=1,
            max_value=max(1, heads_q) if heads_q > 0 else max(1, configured_heads_kv),
            value=max(1, min(configured_heads_kv, heads_q)) if heads_q > 0 else max(1, configured_heads_kv),
            step=1,
            key="kv_heads_override_value",
            disabled=not apply_override,
        )
    with w3:
        st.caption("")

    effective_override: Optional[int] = int(override_heads_kv) if apply_override else None

    # Estimates
    est_eff = estimate_kv_cache(
        spec=spec,
        batch_size=int(batch_size),
        seq_len=int(seq_len),
        dtype=str(dtype),
        heads_kv_override=effective_override,
    )

    attn_eff = _attention_type(heads_q, _safe_int(est_eff.heads_kv, 0))

    # Metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Effective Attention", attn_eff)
    m2.metric("Total KV", format_bytes(int(est_eff.bytes_total)))
    m3.metric("Per-layer", format_bytes(int(est_eff.bytes_per_layer)))
    m4.metric("Head dim", _safe_int(est_eff.head_dim, 0))

    st.markdown("##### Plots")
    _plot_total_vs_per_layer(est_eff)

    base = max(128, int(seq_len))
    seqs = sorted({128, 256, 512, 1024, 2048, 4096, 8192, base, base * 2})
    seqs = [s for s in seqs if 128 <= s <= 131072]

    _plot_kv_sweep(
        spec,
        batch_size=int(batch_size),
        dtype=str(dtype),
        seqs=seqs,
        title="KV cache vs context (sweep)",
        heads_kv_override=effective_override,
    )

    if compare_pure_transformer:
        _plot_compare_pure_baseline(
            spec,
            batch_size=int(batch_size),
            dtype=str(dtype),
            seqs=seqs,
            heads_kv_override=effective_override,
        )

__all__ = ["kv_cache_compact_panel", "kv_cache_plots_panel"]