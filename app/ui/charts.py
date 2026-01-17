from __future__ import annotations

import pandas as pd
import streamlit as st

from anatomy.analyze.kv_cache import estimate_kv_cache, format_bytes
from anatomy.normalize.canonical import CanonicalModelSpec


def kv_cache_panel(spec: CanonicalModelSpec):
    st.subheader("KV Cache Analyzer (static estimate, no weights)")

    if spec.n_layers is None or spec.hidden_size is None or spec.heads_q is None:
        st.warning("Not enough information in config to estimate KV cache (need layers/hidden_size/heads).")
        return

    col1, col2, col3 = st.columns(3)

    with col1:
        batch = st.number_input("Batch size", min_value=1, max_value=4096, value=1, step=1)
    with col2:
        max_seq_default = int(spec.max_context or 4096)
        seq = st.number_input("Sequence length", min_value=1, max_value=max(2, max_seq_default), value=min(2048, max_seq_default), step=1)
    with col3:
        dtype = st.selectbox("KV dtype", ["bf16", "fp16", "fp32", "int8"], index=0)

    est = estimate_kv_cache(spec, batch_size=int(batch), seq_len=int(seq), dtype=str(dtype))

    st.markdown("### Results")
    r1, r2, r3 = st.columns(3)
    r1.metric("Total KV cache", format_bytes(est.bytes_total))
    r2.metric("Per-layer KV cache", format_bytes(est.bytes_per_layer))
    r3.metric("Delta per new token (all layers)", format_bytes(est.bytes_per_token))

    st.caption(est.notes)

    st.markdown("### Shape assumptions (conceptual)")
    st.code(
        f"""Per layer:
  K: [batch={est.batch_size}, heads_kv={est.heads_kv}, seq={est.seq_len}, head_dim={est.head_dim}]
  V: [batch={est.batch_size}, heads_kv={est.heads_kv}, seq={est.seq_len}, head_dim={est.head_dim}]
Total bytes:
  2 * batch * layers * heads_kv * seq * head_dim * dtype_bytes
"""
    )

    st.markdown("### Quick sweep (KV size vs sequence length)")
    sweep = []
    for s in [128, 256, 512, 1024, 2048, 4096, 8192, 16384]:
        if spec.max_context and s > int(spec.max_context):
            continue
        e = estimate_kv_cache(spec, batch_size=int(batch), seq_len=s, dtype=str(dtype))
        sweep.append({"seq_len": s, "total_bytes": e.bytes_total, "total": format_bytes(e.bytes_total)})

    if sweep:
        df = pd.DataFrame(sweep)
        st.dataframe(df[["seq_len", "total"]], width="stretch", hide_index=True)
