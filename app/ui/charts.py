# app/ui/charts.py
from __future__ import annotations

import streamlit as st

from anatomy.analyze.kv_cache import estimate_kv_cache, format_bytes
from anatomy.normalize.canonical import CanonicalModelSpec


def _safe_int(x, default: int = 0) -> int:
    try:
        return int(x) if x is not None else default
    except Exception:
        return default


def _attention_type(*, heads_q: int, heads_kv: int) -> str:
    """
    Classify attention style by q-heads vs kv-heads:
      - MHA: heads_kv == heads_q
      - MQA: heads_kv == 1
      - GQA: 1 < heads_kv < heads_q
    """
    if heads_q <= 0 or heads_kv <= 0:
        return "unknown"
    if heads_kv == heads_q:
        return "MHA"
    if heads_kv == 1:
        return "MQA"
    if 1 < heads_kv < heads_q:
        return "GQA"
    return "unknown"


def kv_cache_panel(
    spec: CanonicalModelSpec,
    *,
    batch_size: int,
    seq_len: int,
    dtype: str,
):
    st.subheader("KV Cache")

    est = estimate_kv_cache(
        spec=spec,
        batch_size=int(batch_size),
        seq_len=int(seq_len),
        dtype=str(dtype),
        heads_kv_override=None,  # baseline view in the summary panel
    )

    heads_q = _safe_int(getattr(spec, "heads_q", None), 0)
    heads_kv = _safe_int(getattr(est, "heads_kv", None), 0)
    attn = _attention_type(heads_q=heads_q, heads_kv=heads_kv)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Layers", est.layers)
    c2.metric("Attention", attn)
    c3.metric("KV heads", est.heads_kv)
    c4.metric("Head dim", est.head_dim)
    c5.metric("Dtype", est.dtype)

    st.markdown(
        f"""
**Total KV:** {format_bytes(est.bytes_total)}  
**Per layer:** {format_bytes(est.bytes_per_layer)}  
**Per token:** {format_bytes(est.bytes_per_token)}
"""
    )

    if est.notes:
        st.caption(est.notes)

    return est
