# app/ui/kv_plots.py
from __future__ import annotations

import matplotlib.pyplot as plt
import streamlit as st

from anatomy.analyze.kv_cache import estimate_kv_cache, format_bytes
from anatomy.normalize.canonical import CanonicalModelSpec


def kv_cache_compact_panel(spec: CanonicalModelSpec) -> None:
    """
    A small, self-contained KV visualizer that is safe to render anywhere.
    Uses its own widget keys to avoid collisions with the main KV panel.
    """
    st.subheader("KV Cache (compact)")

    c1, c2, c3 = st.columns(3)
    with c1:
        batch = st.number_input("Batch", 1, 64, 1, step=1, key="kv_compact_b")
    with c2:
        seq = st.number_input("Seq", 128, 262144, 2048, step=128, key="kv_compact_s")
    with c3:
        dtype = st.selectbox(
            "Dtype",
            ["bf16", "fp16", "fp32", "int8"],
            index=0,
            key="kv_compact_d",
        )

    est = estimate_kv_cache(
        spec=spec,
        batch_size=int(batch),
        seq_len=int(seq),
        dtype=str(dtype),
    )

    g1, g2 = st.columns(2)

    # ---- Bar: total vs per-layer ----
    with g1:
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.bar(
            ["Total", "Per-layer"],
            [est.bytes_total / 1024**3, est.bytes_per_layer / 1024**3],
        )
        ax.set_ylabel("GiB")
        ax.set_title("KV Memory")
        st.pyplot(fig, clear_figure=True)

    # ---- Line: sweep ----
    with g2:
        base = int(seq)
        seqs = sorted(set([256, 512, 1024, 2048, 4096, 8192, base, base * 2, max(256, base // 2)]))
        seqs = [s for s in seqs if 128 <= s <= 262144]

        totals = []
        for s in seqs:
            e = estimate_kv_cache(spec=spec, batch_size=int(batch), seq_len=int(s), dtype=str(dtype))
            totals.append(e.bytes_total / 1024**3)

        fig, ax = plt.subplots(figsize=(4, 3))
        ax.plot(seqs, totals, marker="o")
        ax.set_xlabel("Sequence length")
        ax.set_ylabel("GiB")
        ax.set_title("KV vs Context")
        st.pyplot(fig, clear_figure=True)

    st.caption(
        f"Total: {format_bytes(est.bytes_total)} • "
        f"Per-layer: {format_bytes(est.bytes_per_layer)} • "
        f"Δ/token: {format_bytes(est.bytes_per_token)}"
    )


def kv_size_vs_seq_plot(
    spec: CanonicalModelSpec,
    *,
    batch_size: int,
    dtype: str,
    max_seq: int = 32768,
) -> None:
    """
    Standalone plot helper (kept for backward compatibility).
    Uses dedicated widget keys to avoid collisions.
    """
    st.subheader("KV Cache vs Context Length")

    c1, c2 = st.columns(2)
    with c1:
        max_seq = st.number_input(
            "Max seq for plot",
            min_value=512,
            value=int(max_seq),
            step=512,
            key="kv_plot_max_seq",
        )
    with c2:
        step = st.number_input("Step", min_value=128, value=512, step=128, key="kv_plot_step")

    xs = list(range(int(step), int(max_seq) + 1, int(step)))
    ys_gib = []
    for s in xs:
        est = estimate_kv_cache(spec=spec, batch_size=int(batch_size), seq_len=int(s), dtype=str(dtype))
        ys_gib.append(est.bytes_total / (1024**3))

    fig = plt.figure()
    ax = plt.gca()
    ax.plot(xs, ys_gib)
    ax.set_xlabel("Sequence length (tokens)")
    ax.set_ylabel("KV cache (GiB)")
    ax.set_title("KV cache growth (static estimate)")
    st.pyplot(fig, clear_figure=True)


__all__ = ["kv_cache_compact_panel", "kv_size_vs_seq_plot"]
