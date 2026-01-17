from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Tuple

import matplotlib.pyplot as plt
import streamlit as st

from anatomy.analyze.kv_cache import estimate_kv_cache, format_bytes
from anatomy.normalize.canonical import CanonicalModelSpec


def _gib_to_bytes(gib: float) -> int:
    return int(gib * 1024**3)


def _bytes_to_gib(n: int) -> float:
    return float(n) / (1024**3)


def sweep_kv(
    spec: CanonicalModelSpec,
    batch_size: int,
    dtype: str,
    seq_lens: List[int],
):
    totals = []
    per_layer = []
    for s in seq_lens:
        est = estimate_kv_cache(spec, batch_size=batch_size, seq_len=s, dtype=dtype)
        totals.append(est.bytes_total)
        per_layer.append(est.bytes_per_layer)
    return totals, per_layer


def max_seq_under_budget_bytes(
    spec: CanonicalModelSpec,
    batch_size: int,
    dtype: str,
    budget_bytes: int,
) -> int:
    """
    Solve for max seq_len such that:
      bytes_total = 2 * batch * layers * heads_kv * seq * head_dim * dtype_bytes <= budget
    """
    est0 = estimate_kv_cache(spec, batch_size=batch_size, seq_len=1, dtype=dtype)
    layers = est0.layers
    heads_kv = est0.heads_kv
    head_dim = est0.head_dim

    # dtype_bytes from delta-per-token-per-layer:
    # bytes_per_token_per_layer = 2 * batch * heads_kv * head_dim * dtype_bytes
    if est0.bytes_per_token_per_layer <= 0:
        return 0

    # bytes_total per token (delta) across all layers:
    bytes_per_token = est0.bytes_per_token
    if bytes_per_token <= 0:
        return 0

    # total bytes = seq_len * bytes_per_token  (since seq_len scales linearly)
    # (because bytes_per_token is delta for +1 token)
    max_seq = int(budget_bytes // bytes_per_token)
    return max(0, max_seq)


def plot_context_vs_memory(
    seq_lens: List[int],
    totals_bytes: List[int],
    per_layer_bytes: List[int],
    budget_bytes: int | None,
):
    # Plot 1: total KV
    fig1 = plt.figure()
    plt.plot(seq_lens, [_bytes_to_gib(x) for x in totals_bytes])
    plt.xlabel("Sequence length (tokens)")
    plt.ylabel("Total KV cache (GiB)")
    if budget_bytes is not None and budget_bytes > 0:
        plt.axhline(_bytes_to_gib(budget_bytes))
    st.pyplot(fig1, clear_figure=True)

    # Plot 2: per-layer KV
    fig2 = plt.figure()
    plt.plot(seq_lens, [_bytes_to_gib(x) for x in per_layer_bytes])
    plt.xlabel("Sequence length (tokens)")
    plt.ylabel("Per-layer KV cache (GiB)")
    if budget_bytes is not None and budget_bytes > 0:
        # budget per layer is not strictly meaningful, but useful as reference:
        plt.axhline(_bytes_to_gib(budget_bytes))
    st.pyplot(fig2, clear_figure=True)


def kv_budget_panel(
    spec: CanonicalModelSpec,
    batch_size: int,
    seq_len: int,
    dtype: str,
):
    st.subheader("Context length vs KV memory")

    c1, c2, c3 = st.columns(3)
    kv_budget_gib = c1.number_input("KV budget (GiB)", min_value=0.0, value=8.0, step=0.5)
    use_pct = c2.number_input("Use % of budget", min_value=1, max_value=100, value=100, step=5)
    max_seq_limit = c3.selectbox("Max seq to plot", [4096, 8192, 16384, 32768, 65536], index=2)

    budget_bytes = int(_gib_to_bytes(kv_budget_gib) * (use_pct / 100.0)) if kv_budget_gib > 0 else 0

    # Current estimate
    est = estimate_kv_cache(spec, batch_size=batch_size, seq_len=seq_len, dtype=dtype)

    # Fits?
    fits = (budget_bytes > 0) and (est.bytes_total <= budget_bytes)

    cA, cB, cC = st.columns(3)
    cA.metric("KV total @ current", format_bytes(est.bytes_total))
    cB.metric("Budget (effective)", format_bytes(budget_bytes) if budget_bytes > 0 else "—")
    cC.metric("Fits?", "YES" if fits else ("NO" if budget_bytes > 0 else "—"))

    if budget_bytes > 0 and est.bytes_per_token > 0:
        max_seq = max_seq_under_budget_bytes(spec, batch_size=batch_size, dtype=dtype, budget_bytes=budget_bytes)
        st.info(f"Max context under budget (approx): **{max_seq:,} tokens**")

    # Sweep (power-of-two-ish) up to max_seq_limit
    seq_lens = [128, 256, 512, 1024, 2048, 4096, 8192, 16384]
    if max_seq_limit > 16384:
        seq_lens += [32768]
    if max_seq_limit > 32768:
        seq_lens += [65536]
    seq_lens = [s for s in seq_lens if s <= max_seq_limit]

    totals, per_layer = sweep_kv(spec, batch_size=batch_size, dtype=dtype, seq_lens=seq_lens)

    st.caption("Plots are linear in sequence length because KV storage scales linearly with tokens.")
    plot_context_vs_memory(seq_lens, totals, per_layer, budget_bytes if budget_bytes > 0 else None)

    with st.expander("Sweep table (GiB)"):
        rows = []
        for s, tb, pl in zip(seq_lens, totals, per_layer):
            rows.append({
                "seq_len": s,
                "total_kv_gib": round(_bytes_to_gib(tb), 4),
                "per_layer_kv_gib": round(_bytes_to_gib(pl), 4),
            })
        st.dataframe(rows, width="stretch")
