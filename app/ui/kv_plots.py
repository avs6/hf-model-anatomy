# app/ui/kv_plots.py
from __future__ import annotations

from typing import List

import matplotlib.pyplot as plt
import streamlit as st

from anatomy.analyze.kv_cache import estimate_kv_cache, format_bytes
from anatomy.normalize.canonical import CanonicalModelSpec


def _bytes_to_gib(b: int) -> float:
    return float(b) / (1024**3)


def _gib_to_bytes(gib: float) -> int:
    return int(float(gib) * (1024**3))


def kv_cache_compact_panel(spec: CanonicalModelSpec) -> None:
    """
    Small self-contained panel (its own widgets).
    Keep this for quick exploration / embedding in other pages.
    """
    st.subheader("KV Cache (compact)")

    c1, c2, c3 = st.columns(3)
    with c1:
        batch = st.number_input("Batch", 1, 64, 1, step=1, key="kv_b_compact")
    with c2:
        seq = st.number_input("Seq", 128, 262144, 2048, step=128, key="kv_s_compact")
    with c3:
        dtype = st.selectbox("Dtype", ["bf16", "fp16", "fp32", "int8"], index=0, key="kv_d_compact")

    est = estimate_kv_cache(spec=spec, batch_size=int(batch), seq_len=int(seq), dtype=str(dtype))

    g1, g2, g3 = st.columns(3)
    g1.metric("Total KV", format_bytes(est.bytes_total))
    g2.metric("Per-layer", format_bytes(est.bytes_per_layer))
    g3.metric("Δ / token", format_bytes(est.bytes_per_token))

    if est.notes:
        st.caption(est.notes)


def _plot_total_vs_per_layer(est) -> None:
    fig = plt.figure()
    plt.bar(
        ["Total", "Per-layer"],
        [_bytes_to_gib(est.bytes_total), _bytes_to_gib(est.bytes_per_layer)],
    )
    plt.ylabel("GiB")
    plt.title("KV memory breakdown")
    st.pyplot(fig, clear_figure=True)


def _plot_kv_sweep(
    spec: CanonicalModelSpec,
    *,
    batch_size: int,
    dtype: str,
    seqs: List[int],
    title: str,
    budget_bytes: int | None = None,
) -> List[int]:
    """
    Returns totals_bytes aligned with seqs.
    """
    totals_bytes: List[int] = []
    totals_gib: List[float] = []

    for s in seqs:
        e = estimate_kv_cache(spec=spec, batch_size=int(batch_size), seq_len=int(s), dtype=str(dtype))
        totals_bytes.append(int(e.bytes_total))
        totals_gib.append(_bytes_to_gib(int(e.bytes_total)))

    fig = plt.figure()
    plt.plot(seqs, totals_gib, marker="o")
    if budget_bytes is not None and budget_bytes > 0:
        plt.axhline(_bytes_to_gib(int(budget_bytes)))
    plt.xlabel("Sequence length (tokens)")
    plt.ylabel("KV cache (GiB)")
    plt.title(title)
    st.pyplot(fig, clear_figure=True)

    return totals_bytes


def _plot_per_layer_sweep(
    spec: CanonicalModelSpec,
    *,
    batch_size: int,
    dtype: str,
    seqs: List[int],
    title: str,
) -> None:
    per_layer_gib: List[float] = []
    for s in seqs:
        e = estimate_kv_cache(spec=spec, batch_size=int(batch_size), seq_len=int(s), dtype=str(dtype))
        per_layer_gib.append(_bytes_to_gib(int(e.bytes_per_layer)))

    fig = plt.figure()
    plt.plot(seqs, per_layer_gib, marker="o")
    plt.xlabel("Sequence length (tokens)")
    plt.ylabel("Per-layer KV (GiB)")
    plt.title(title)
    st.pyplot(fig, clear_figure=True)


def _plot_compare_pure_baseline(
    spec: CanonicalModelSpec,
    *,
    batch_size: int,
    dtype: str,
    seqs: List[int],
) -> None:
    """
    Optional comparison: "pure transformer baseline" heuristic.
    Approximates by using heads_q as heads_kv (MHA vs MQA/GQA),
    because the dominant KV difference is kv_heads.
    """
    actual: List[float] = []
    for s in seqs:
        e = estimate_kv_cache(spec=spec, batch_size=int(batch_size), seq_len=int(s), dtype=str(dtype))
        actual.append(_bytes_to_gib(int(e.bytes_total)))

    class _SpecView:
        def __init__(self, base: CanonicalModelSpec):
            self.__dict__.update(base.__dict__)

    baseline_spec = _SpecView(spec)
    if getattr(spec, "heads_q", None) is not None:
        baseline_spec.heads_kv = spec.heads_q  # pretend MHA

    baseline: List[float] = []
    for s in seqs:
        e = estimate_kv_cache(spec=baseline_spec, batch_size=int(batch_size), seq_len=int(s), dtype=str(dtype))
        baseline.append(_bytes_to_gib(int(e.bytes_total)))

    fig = plt.figure()
    plt.plot(seqs, actual, marker="o", label="As configured (kv_heads)")
    plt.plot(seqs, baseline, marker="o", label="Baseline (kv_heads=heads_q)")
    plt.xlabel("Sequence length (tokens)")
    plt.ylabel("KV cache (GiB)")
    plt.title("KV vs context (compare baseline)")
    plt.legend()
    st.pyplot(fig, clear_figure=True)


def _max_seq_under_budget_bytes(
    *,
    bytes_per_token: int,
    budget_bytes: int,
) -> int:
    """
    bytes_total scales ~ linearly with seq for KV.
    If bytes_per_token is delta across all layers for +1 token,
    then max_seq ≈ budget / bytes_per_token.
    """
    if budget_bytes <= 0 or bytes_per_token <= 0:
        return 0
    return max(0, int(budget_bytes // bytes_per_token))


def kv_cache_plots_panel(
    spec: CanonicalModelSpec,
    *,
    batch_size: int,
    seq_len: int,
    dtype: str,
    compare_pure_transformer: bool = False,
) -> None:
    """
    Full KV cache plots panel driven by external/shared widgets (batch/seq/dtype),
    matching the API expected by app/streamlit_app.py.

    Adds (restores) a KV budget chart + sweep table under an expander
    without changing the public API.
    """
    est = estimate_kv_cache(spec=spec, batch_size=int(batch_size), seq_len=int(seq_len), dtype=str(dtype))

    m1, m2, m3 = st.columns(3)
    m1.metric("Total KV", format_bytes(est.bytes_total))
    m2.metric("Per-layer", format_bytes(est.bytes_per_layer))
    m3.metric("Δ / token", format_bytes(est.bytes_per_token))

    if est.notes:
        st.caption(est.notes)

    st.markdown("##### Plots")

    # 1) Total vs per-layer bar
    _plot_total_vs_per_layer(est)

    # 2) Sweep around current seq (kept lightweight)
    base = max(128, int(seq_len))
    seqs = sorted({128, 256, 512, 1024, 2048, 4096, 8192, base, base * 2, max(128, base // 2)})
    seqs = [s for s in seqs if 128 <= s <= 131072]

    _plot_kv_sweep(
        spec,
        batch_size=int(batch_size),
        dtype=str(dtype),
        seqs=seqs,
        title="KV cache vs context (sweep)",
        budget_bytes=None,
    )

    # 3) Optional baseline comparison
    if compare_pure_transformer:
        _plot_compare_pure_baseline(
            spec,
            batch_size=int(batch_size),
            dtype=str(dtype),
            seqs=seqs,
        )

    # -----------------------------
    # Restored: Budget + Sweep Table
    # -----------------------------
    with st.expander("Budget & sweep (advanced)", expanded=False):
        b1, b2, b3 = st.columns(3)
        with b1:
            kv_budget_gib = st.number_input(
                "KV budget (GiB)",
                min_value=0.0,
                value=8.0,
                step=0.5,
                key="kv_budget_gib_adv",
            )
        with b2:
            use_pct = st.number_input(
                "Use % of budget",
                min_value=1,
                max_value=100,
                value=100,
                step=5,
                key="kv_budget_use_pct_adv",
            )
        with b3:
            max_seq_limit = st.selectbox(
                "Max seq to plot",
                [4096, 8192, 16384, 32768, 65536, 131072],
                index=2,
                key="kv_budget_max_seq_adv",
            )

        budget_bytes = 0
        if kv_budget_gib > 0:
            budget_bytes = int(_gib_to_bytes(float(kv_budget_gib)) * (float(use_pct) / 100.0))

        # Current fits + max seq
        fits = "—"
        if budget_bytes > 0:
            fits = "YES" if int(est.bytes_total) <= budget_bytes else "NO"

        cA, cB, cC = st.columns(3)
        cA.metric("KV total @ current", format_bytes(int(est.bytes_total)))
        cB.metric("Budget (effective)", format_bytes(int(budget_bytes)) if budget_bytes > 0 else "—")
        cC.metric("Fits?", fits)

        if budget_bytes > 0 and int(est.bytes_per_token) > 0:
            max_seq = _max_seq_under_budget_bytes(
                bytes_per_token=int(est.bytes_per_token),
                budget_bytes=int(budget_bytes),
            )
            st.info(f"Max context under budget (approx): **{max_seq:,} tokens**")

        # Sweep: pow2-ish up to max_seq_limit (restored)
        seq_lens = [128, 256, 512, 1024, 2048, 4096, 8192, 16384]
        if max_seq_limit >= 32768:
            seq_lens.append(32768)
        if max_seq_limit >= 65536:
            seq_lens.append(65536)
        if max_seq_limit >= 131072:
            seq_lens.append(131072)
        seq_lens = [s for s in seq_lens if s <= int(max_seq_limit)]

        st.caption("KV storage scales ~linearly with context length (tokens).")

        totals_bytes = _plot_kv_sweep(
            spec,
            batch_size=int(batch_size),
            dtype=str(dtype),
            seqs=seq_lens,
            title="KV cache vs context (budget overlay)",
            budget_bytes=int(budget_bytes) if budget_bytes > 0 else None,
        )

        _plot_per_layer_sweep(
            spec,
            batch_size=int(batch_size),
            dtype=str(dtype),
            seqs=seq_lens,
            title="Per-layer KV vs context (sweep)",
        )

        with st.expander("Sweep table", expanded=True):
            rows = []
            for s, tb in zip(seq_lens, totals_bytes):
                e = estimate_kv_cache(spec=spec, batch_size=int(batch_size), seq_len=int(s), dtype=str(dtype))
                rows.append(
                    {
                        "seq_len": int(s),
                        "total_kv": format_bytes(int(tb)),
                        "total_kv_gib": round(_bytes_to_gib(int(tb)), 4),
                        "per_layer_kv": format_bytes(int(e.bytes_per_layer)),
                        "per_layer_kv_gib": round(_bytes_to_gib(int(e.bytes_per_layer)), 6),
                    }
                )
            st.dataframe(rows, width="stretch", hide_index=True)


__all__ = ["kv_cache_compact_panel", "kv_cache_plots_panel"]
