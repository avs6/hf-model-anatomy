# app/ui/attention_math.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import streamlit as st

from anatomy.normalize.canonical import CanonicalModelSpec


@dataclass(frozen=True)
class AttnMathView:
    layers: int
    d_model: int
    heads_q: int
    heads_kv: int
    head_dim: int
    attention_type: str  # "MHA" | "GQA" | "MQA" | "unknown"
    kv_group_size: Optional[int]  # heads_q / heads_kv when divisible


def _safe_int(x: object) -> int:
    try:
        return int(x)  # type: ignore[arg-type]
    except Exception:
        return 0


def _infer_attention_type(heads_q: int, heads_kv: int) -> str:
    if heads_q <= 0 or heads_kv <= 0:
        return "unknown"
    if heads_kv == heads_q:
        return "MHA"
    if heads_kv == 1:
        return "MQA"
    if heads_kv < heads_q:
        return "GQA"
    # unusual (kv heads > q heads)
    return "unknown"


def _build_view(spec: CanonicalModelSpec) -> AttnMathView:
    layers = _safe_int(getattr(spec, "n_layers", 0))
    d_model = _safe_int(getattr(spec, "hidden_size", 0))
    heads_q = _safe_int(getattr(spec, "heads_q", 0))
    head_dim = _safe_int(getattr(spec, "head_dim", 0))

    # spec.heads_kv may be None for classic models; then KV heads == Q heads.
    hk = getattr(spec, "heads_kv", None)
    heads_kv = _safe_int(hk) if hk is not None else (heads_q or 0)

    attn_type = _infer_attention_type(heads_q, heads_kv)

    group: Optional[int] = None
    if heads_q > 0 and heads_kv > 0 and heads_q % heads_kv == 0:
        group = heads_q // heads_kv

    return AttnMathView(
        layers=layers,
        d_model=d_model,
        heads_q=heads_q,
        heads_kv=heads_kv,
        head_dim=head_dim,
        attention_type=attn_type,
        kv_group_size=group,
    )


def _code_block(s: str) -> None:
    st.code(s, language="text")


def render_attention_math_panel(spec: CanonicalModelSpec) -> None:
    """
    Phase 2.2: Attention math intuition panel (MHA vs GQA vs MQA).
    Pure UI/education: does not change estimation logic.
    """
    v = _build_view(spec)

    st.subheader("Attention math (MHA vs GQA vs MQA)")
    st.caption(
        "This panel explains how Q/K/V shapes and KV-head sharing differ across attention types, "
        "and why KV-cache memory scales with `heads_kv`."
    )

    # High-level summary metrics
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Attention", v.attention_type)
    c2.metric("Layers", v.layers if v.layers else "—")
    c3.metric("Q heads", v.heads_q if v.heads_q else "—")
    c4.metric("KV heads", v.heads_kv if v.heads_kv else "—")
    c5.metric("Head dim", v.head_dim if v.head_dim else "—")

    if v.attention_type == "GQA" and v.kv_group_size:
        st.info(f"GQA grouping: **{v.kv_group_size} Q-heads share 1 KV-head** (heads_q / heads_kv).")
    elif v.attention_type == "MQA":
        st.info("MQA: **all Q-heads share a single KV-head** (heads_kv = 1).")
    elif v.attention_type == "MHA":
        st.info("MHA: **one KV-head per Q-head** (heads_kv = heads_q).")
    else:
        st.warning("Could not confidently infer attention type from the available config fields.")

    st.markdown("### Tensor shapes (conceptual)")

    # Explain shapes with your current KV tab inputs in mind:
    # batch = B, seq = T, head_dim = Dh
    _code_block(
        "\n".join(
            [
                "Let:",
                "  B  = batch size",
                "  T  = sequence length",
                "  Hq = number of query heads (heads_q)",
                "  Hk = number of KV heads (heads_kv)",
                "  Dh = head dimension (head_dim)",
                "",
                "Projection outputs (per token):",
                "  Q: [B, T, Hq, Dh]",
                "  K: [B, T, Hk, Dh]",
                "  V: [B, T, Hk, Dh]",
            ]
        )
    )

    st.markdown("### What changes across MHA / GQA / MQA")

    left, right = st.columns([1, 1])

    with left:
        st.markdown("#### MHA (Multi-Head Attention)")
        _code_block(
            "\n".join(
                [
                    "heads_kv = heads_q",
                    "Each Q head has its own K and V head.",
                    "",
                    "K/V stored per layer:",
                    "  K: [B, Hq, T, Dh]",
                    "  V: [B, Hq, T, Dh]",
                ]
            )
        )
        st.caption("Highest KV memory; simplest head mapping.")

    with right:
        st.markdown("#### GQA / MQA (Grouped / Multi-Query)")
        _code_block(
            "\n".join(
                [
                    "heads_kv < heads_q",
                    "Multiple Q heads share fewer K/V heads.",
                    "",
                    "K/V stored per layer:",
                    "  K: [B, Hk, T, Dh]",
                    "  V: [B, Hk, T, Dh]",
                    "",
                    "Grouping:",
                    "  group_size = heads_q / heads_kv  (when divisible)",
                ]
            )
        )
        st.caption("Lower KV memory (proportional to heads_kv), often better latency for long context.")

    st.markdown("### Why KV-cache memory changes")

    st.write(
        "During autoregressive decoding, we store **K and V** for each layer for all past tokens. "
        "So KV memory scales linearly with:"
    )
    st.markdown("- sequence length (**T**)\n- batch size (**B**)\n- layers (**L**)\n- KV heads (**Hk**)\n- head dim (**Dh**)\n- dtype bytes")

    _code_block(
        "\n".join(
            [
                "Per-layer KV bytes  ≈ 2 * B * Hk * T * Dh * dtype_bytes",
                "Total KV bytes      ≈ L * (per-layer KV bytes)",
                "",
                "So compared to MHA:",
                "  GQA reduces KV memory by ~ (heads_kv / heads_q)",
                "  MQA reduces KV memory by ~ (1 / heads_q)",
            ]
        )
    )

    with st.expander("Concrete example (using this model's heads)", expanded=True):
        if v.heads_q and v.heads_kv and v.head_dim:
            st.write(
                f"For this model: heads_q={v.heads_q}, heads_kv={v.heads_kv}, head_dim={v.head_dim}. "
                "KV memory scales with heads_kv, not heads_q."
            )
            if v.attention_type in {"GQA", "MQA"} and v.heads_q > 0:
                ratio = v.heads_kv / v.heads_q
                st.write(f"KV memory ratio vs MHA (approx): **{ratio:.3f}×**")
        else:
            st.write("Not enough config fields to compute an example ratio.")

    st.markdown("### Notes")
    st.caption(
        "This is a conceptual view. Real implementations may fuse kernels, use FlashAttention, "
        "or store KV in paged blocks (vLLM), but **the dominant KV scaling with heads_kv remains**."
    )
