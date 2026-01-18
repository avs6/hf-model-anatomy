# app/ui/kv_plots.py
from __future__ import annotations

from typing import List, Optional

import matplotlib.pyplot as plt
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
    fig = plt.figure()
    plt.bar(
        ["Total", "Per-layer"],
        [_bytes_to_gib(int(est.bytes_total)), _bytes_to_gib(int(est.bytes_per_layer))],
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
    budget_bytes: Optional[int] = None,
    heads_kv_override: Optional[int] = None,
) -> List[int]:
    """
    Returns totals_bytes aligned with seqs.
    """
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

    fig = plt.figure()
    plt.plot(seqs, totals_gib, marker="o")
    if budget_bytes is not None and int(budget_bytes) > 0:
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
    heads_kv_override: Optional[int] = None,
) -> None:
    """
    Optional comparison: baseline where kv_heads=heads_q (classic MHA).
    Compares:
      - "As configured" = current (optionally overridden) kv_heads
      - "Baseline"      = kv_heads = heads_q
    """
    # Actual (optionally overridden)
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

    # Baseline: force kv_heads = heads_q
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

    fig = plt.figure()
    plt.plot(seqs, actual, marker="o", label="As configured (effective kv_heads)")
    plt.plot(seqs, baseline, marker="o", label="Baseline (kv_heads=heads_q)")
    plt.xlabel("Sequence length (tokens)")
    plt.ylabel("KV cache (GiB)")
    plt.title("KV vs context (compare baseline)")
    plt.legend()
    st.pyplot(fig, clear_figure=True)


def _max_seq_under_budget_bytes(*, bytes_per_token: int, budget_bytes: int) -> int:
    """
    bytes_total scales ~ linearly with seq for KV.
    If bytes_per_token is delta across all layers for +1 token, then max_seq ≈ budget / bytes_per_token.
    """
    if budget_bytes <= 0 or bytes_per_token <= 0:
        return 0
    return max(0, int(budget_bytes // bytes_per_token))


def _infer_attention_type(spec: CanonicalModelSpec) -> str:
    """
    Infer attention type from heads_q and heads_kv.
    - MHA: heads_kv == heads_q
    - MQA: heads_kv == 1 (and heads_q > 1)
    - GQA: 1 < heads_kv < heads_q
    """
    hq = getattr(spec, "heads_q", None)
    hkv = getattr(spec, "heads_kv", None)

    try:
        hq = int(hq) if hq is not None else None
        hkv = int(hkv) if hkv is not None else None
    except Exception:
        return "Unknown"

    if not hq or not hkv:
        return "Unknown"
    if hkv == hq:
        return "MHA"
    if hkv == 1 and hq > 1:
        return "MQA"
    if 1 < hkv < hq:
        return "GQA"
    return "Unknown"


def _render_head_sharing_plotly(
    *,
    heads_q: int,
    heads_kv: int,
    mode: str,
) -> None:
    """
    Plotly Sankey:
      - Left: Q heads (count = heads_q)
      - Right: KV heads/groups (count depends on mode)
    Edges show which Q heads share a KV head/group.

    For clarity we model "KV" as a single node type (represents shared K/V projections).
    """
    heads_q = max(1, int(heads_q))
    heads_kv = max(1, int(heads_kv))
    mode = (mode or "").upper().strip()

    # Decide how many KV nodes to display by mode
    if mode == "MHA":
        kv_nodes = heads_q
    elif mode == "MQA":
        kv_nodes = 1
    elif mode == "GQA":
        kv_nodes = min(heads_kv, heads_q)
    else:
        kv_nodes = min(heads_kv, heads_q)

    q_labels = [f"Q{q}" for q in range(heads_q)]
    kv_labels = [f"KV{g}" for g in range(kv_nodes)]
    labels = q_labels + kv_labels

    # Build edges Q -> KV group
    sources = []
    targets = []
    values = []

    # Mapping:
    # - MHA: q -> same index kv
    # - MQA: all q -> kv0
    # - GQA: group = floor(q * kv_nodes / heads_q)
    for q in range(heads_q):
        if mode == "MHA":
            g = q  # 1:1
        elif mode == "MQA":
            g = 0  # all share
        else:
            g = int((q * kv_nodes) // heads_q)  # evenly distribute groups

        sources.append(q)
        targets.append(heads_q + g)
        values.append(1)

    fig = go.Figure(
        data=[
            go.Sankey(
                arrangement="snap",
                node=dict(
                    pad=18,
                    thickness=18,
                    label=labels,
                ),
                link=dict(
                    source=sources,
                    target=targets,
                    value=values,
                ),
            )
        ]
    )

    fig.update_layout(
        margin=dict(l=10, r=10, t=30, b=10),
        height=420,
        title_text=f"Head sharing ({mode}) — Q heads → KV groups",
        font=dict(size=12),
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Edges show which query heads share the same KV projection group. "
        "This is about KV head sharing (MQA/GQA), not token-to-token attention weights."
    )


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

    Phase 2.2:
      - Adds KV heads override slider ("Attention what-if") and applies it to plots.
    """
    # -----------------------------
    # Phase 2.2: KV heads override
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
            help="Uses the override only for KV estimates/plots (does not mutate the model spec).",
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

    # Baseline / configured estimate
    est_cfg = estimate_kv_cache(
        spec=spec,
        batch_size=int(batch_size),
        seq_len=int(seq_len),
        dtype=str(dtype),
        heads_kv_override=None,
    )

    # Override estimate (if enabled)
    est_eff = estimate_kv_cache(
        spec=spec,
        batch_size=int(batch_size),
        seq_len=int(seq_len),
        dtype=str(dtype),
        heads_kv_override=effective_override,
    )

    attn_cfg = _attention_type(heads_q, _safe_int(est_cfg.heads_kv, 0))
    attn_eff = _attention_type(heads_q, _safe_int(est_eff.heads_kv, 0))

    mA, mB, mC, mD = st.columns(4)
    mA.metric("Attention (configured)", attn_cfg)
    mB.metric("Attention (effective)", attn_eff)
    mC.metric("KV heads (effective)", _safe_int(est_eff.heads_kv, 0))
    mD.metric("Head dim", _safe_int(est_eff.head_dim, 0))

    cL, cR = st.columns(2)
    with cL:
        st.markdown("**Configured**")
        x1, x2, x3 = st.columns(3)
        x1.metric("Total KV", format_bytes(int(est_cfg.bytes_total)))
        x2.metric("Per-layer", format_bytes(int(est_cfg.bytes_per_layer)))
        x3.metric("Δ / token", format_bytes(int(est_cfg.bytes_per_token)))
    with cR:
        st.markdown("**Effective (override applied)**" if apply_override else "**Effective**")
        y1, y2, y3 = st.columns(3)
        y1.metric("Total KV", format_bytes(int(est_eff.bytes_total)))
        y2.metric("Per-layer", format_bytes(int(est_eff.bytes_per_layer)))
        y3.metric("Δ / token", format_bytes(int(est_eff.bytes_per_token)))

    if est_eff.notes:
        st.caption(est_eff.notes)

    st.markdown("##### Plots")

    # 1) Total vs per-layer bar (use effective)
    _plot_total_vs_per_layer(est_eff)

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
        heads_kv_override=effective_override,
    )

    # 3) Optional baseline comparison
    if compare_pure_transformer:
        _plot_compare_pure_baseline(
            spec,
            batch_size=int(batch_size),
            dtype=str(dtype),
            seqs=seqs,
            heads_kv_override=effective_override,
        )

    # -----------------------------
    # Budget + Sweep Table (kept)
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
        if float(kv_budget_gib) > 0:
            budget_bytes = int(_gib_to_bytes(float(kv_budget_gib)) * (float(use_pct) / 100.0))

        fits = "—"
        if budget_bytes > 0:
            fits = "YES" if int(est_eff.bytes_total) <= int(budget_bytes) else "NO"

        cA, cB, cC = st.columns(3)
        cA.metric("KV total @ current", format_bytes(int(est_eff.bytes_total)))
        cB.metric("Budget (effective)", format_bytes(int(budget_bytes)) if budget_bytes > 0 else "—")
        cC.metric("Fits?", fits)

        if budget_bytes > 0 and int(est_eff.bytes_per_token) > 0:
            max_seq = _max_seq_under_budget_bytes(
                bytes_per_token=int(est_eff.bytes_per_token),
                budget_bytes=int(budget_bytes),
            )
            st.info(f"Max context under budget (approx): **{max_seq:,} tokens**")

        # Sweep: pow2-ish up to max_seq_limit
        seq_lens = [128, 256, 512, 1024, 2048, 4096, 8192, 16384]
        if int(max_seq_limit) >= 32768:
            seq_lens.append(32768)
        if int(max_seq_limit) >= 65536:
            seq_lens.append(65536)
        if int(max_seq_limit) >= 131072:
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
            heads_kv_override=effective_override,
        )

        _plot_per_layer_sweep(
            spec,
            batch_size=int(batch_size),
            dtype=str(dtype),
            seqs=seq_lens,
            title="Per-layer KV vs context (sweep)",
            heads_kv_override=effective_override,
        )

        with st.expander("Sweep table", expanded=True):
            rows = []
            for s, tb in zip(seq_lens, totals_bytes):
                e = estimate_kv_cache(
                    spec=spec,
                    batch_size=int(batch_size),
                    seq_len=int(s),
                    dtype=str(dtype),
                    heads_kv_override=effective_override,
                )
                rows.append(
                    {
                        "seq_len": int(s),
                        "attention": _attention_type(heads_q, _safe_int(e.heads_kv, 0)),
                        "kv_heads": int(e.heads_kv),
                        "total_kv": format_bytes(int(tb)),
                        "total_kv_gib": round(_bytes_to_gib(int(tb)), 4),
                        "per_layer_kv": format_bytes(int(e.bytes_per_layer)),
                        "per_layer_kv_gib": round(_bytes_to_gib(int(e.bytes_per_layer)), 6),
                    }
                )
            st.dataframe(rows, width="stretch", hide_index=True)


__all__ = ["kv_cache_compact_panel", "kv_cache_plots_panel"]
