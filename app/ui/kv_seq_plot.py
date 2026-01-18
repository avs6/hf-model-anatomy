from __future__ import annotations
import matplotlib.pyplot as plt
import streamlit as st

from anatomy.analyze.kv_cache import estimate_kv_cache
from anatomy.normalize.canonical import CanonicalModelSpec


def kv_size_vs_seq_plot(spec: CanonicalModelSpec, batch_size: int, dtype: str, max_seq: int = 32768):
    st.subheader("KV Cache vs Context Length")

    c1, c2 = st.columns(2)
    with c1:
        max_seq = st.number_input("Max seq for plot", min_value=512, value=int(max_seq), step=512, key="kv_plot_max_seq")
    with c2:
        step = st.number_input("Step", min_value=128, value=512, step=128, key="kv_plot_step")

    xs = list(range(step, int(max_seq) + 1, int(step)))
    ys_gib = []
    for s in xs:
        est = estimate_kv_cache(spec, batch_size=batch_size, seq_len=s, dtype=dtype)
        ys_gib.append(est.bytes_total / (1024**3))

    fig = plt.figure()
    ax = plt.gca()
    ax.plot(xs, ys_gib)
    ax.set_xlabel("Sequence length (tokens)")
    ax.set_ylabel("KV cache (GiB)")
    ax.set_title("KV cache growth (static estimate)")
    st.pyplot(fig, clear_figure=True)
