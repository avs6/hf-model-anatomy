from __future__ import annotations

import streamlit as st

from anatomy.analyze.kv_cache import estimate_kv_cache, format_bytes
from anatomy.normalize.canonical import CanonicalModelSpec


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
