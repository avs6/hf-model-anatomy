from __future__ import annotations

import streamlit as st

from anatomy.analyze.kv_cache import estimate_kv_cache, format_bytes
from anatomy.normalize.canonical import CanonicalModelSpec


def _attention_type(spec: CanonicalModelSpec) -> str:
    """
    Derive attention type from CanonicalModelSpec:
      - MHA: heads_kv == heads_q
      - MQA: heads_kv == 1
      - GQA: 1 < heads_kv < heads_q
    """
    hq = getattr(spec, "heads_q", None)
    hkv = getattr(spec, "heads_kv", None)

    if hq is None or hkv is None:
        return "Unknown"
    try:
        hq_i = int(hq)
        hkv_i = int(hkv)
    except Exception:
        return "Unknown"

    if hkv_i == hq_i:
        return "MHA"
    if hkv_i == 1:
        return "MQA"
    if 1 < hkv_i < hq_i:
        return "GQA"
    return "Unknown"


def kv_cache_panel(
    spec: CanonicalModelSpec,
    *,
    batch_size: int,
    seq_len: int,
    dtype: str,
):
    st.subheader("KV Cache")

    # ✅ Added: attention type line (no behavior change)
    attn = _attention_type(spec)
    st.caption(f"Attention type: **{attn}** (heads_q={getattr(spec, 'heads_q', None)}, heads_kv={getattr(spec, 'heads_kv', None)})")

    est = estimate_kv_cache(
        spec=spec,
        batch_size=int(batch_size),
        seq_len=int(seq_len),
        dtype=str(dtype),
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Layers", est.layers)
    c2.metric("KV heads", est.heads_kv)
    c3.metric("Head dim", est.head_dim)
    c4.metric("Dtype", est.dtype)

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
