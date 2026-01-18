# app/ui/gpu_quick.py
from __future__ import annotations

import matplotlib.pyplot as plt
import streamlit as st

from anatomy.analyze.gpu_budget import compute_single_gpu_estimate, bytes_to_gib
from anatomy.analyze.kv_cache import format_bytes
from anatomy.hardware.gpus import GPU_PROFILES
from anatomy.normalize.canonical import CanonicalModelSpec


def _draw_single_gpu_breakdown(
    *,
    vram_gib: float,
    reserve_gib: float,
    overhead_gib: float,
    weights_gib: float,
    kv_gib: float,
):
    fig = plt.figure()
    ax = plt.gca()

    used = reserve_gib + overhead_gib + weights_gib + kv_gib
    free = max(0.0, vram_gib - used)

    labels = ["Reserve", "Overhead", "Weights", "KV", "Free"]
    values = [reserve_gib, overhead_gib, weights_gib, kv_gib, free]

    ax.bar(labels, values)
    ax.set_ylabel("GiB")
    ax.set_title("Single-GPU VRAM breakdown")
    ax.tick_params(axis="x", rotation=20)
    st.pyplot(fig, clear_figure=True)


def single_gpu_quick_panel(
    spec: CanonicalModelSpec,
    *,
    weights_bytes_total: int,
    batch_size: int,
    seq_len: int,
    kv_dtype: str,
) -> dict:
    """
    A clean, self-contained “quick estimator” for single-GPU fit checks.
    Does NOT interfere with the multi-GPU placement panel.

    Returns a JSON-serializable dict for export.
    """
    st.subheader("Single-GPU quick estimator")

    st.caption(
        "Fast sanity-check for **one GPU**. Includes reserve + optional overhead. "
        "You can optionally model TP/PP effects to approximate engine sharding."
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        gpu_name = st.selectbox(
            "GPU profile",
            list(GPU_PROFILES.keys()),
            index=0,
            key="sg_gpu_profile",
        )
    with c2:
        reserve_pct = (
            st.slider(
                "VRAM reserve %",
                min_value=0,
                max_value=50,
                value=15,
                step=5,
                key="sg_reserve_pct",
            )
            / 100.0
        )
    with c3:
        overhead_gib = st.number_input(
            "Overhead (GiB)",
            min_value=0.0,
            value=0.0,
            step=0.5,
            key="sg_overhead_gib",
            help="Optional per-GPU overhead: allocator, CUDA workspaces, activations, fragmentation.",
        )
    with c4:
        st.write("")  # spacer

    m1, m2 = st.columns(2)
    with m1:
        weights_mode_label = st.selectbox(
            "Weights placement",
            ["replicated (single GPU)", "tp_sharded (approx)"],
            index=0,
            key="sg_weights_mode_label",
        )
        weights_mode = "replicated" if weights_mode_label.startswith("replicated") else "tp_sharded"
    with m2:
        kv_mode_label = st.selectbox(
            "KV cache placement",
            ["replicated (worst-case)", "tp_sharded (best-case)"],
            index=0,
            key="sg_kv_mode_label",
        )
        kv_mode = "replicated" if kv_mode_label.startswith("replicated") else "tp_sharded"

    st.markdown("##### Optional: approximate TP/PP sharding effect")
    s1, s2, s3 = st.columns(3)
    with s1:
        tp = st.number_input("TP (for estimate)", min_value=1, value=1, step=1, key="sg_tp")
    with s2:
        pp = st.number_input("PP (for estimate)", min_value=1, value=1, step=1, key="sg_pp")
    with s3:
        st.write("")

    prof = GPU_PROFILES[gpu_name]
    est = compute_single_gpu_estimate(
        spec=spec,
        vram_gib=float(prof.vram_gib),
        reserve_pct=float(reserve_pct),
        overhead_gib=float(overhead_gib),
        weights_bytes_total=int(weights_bytes_total),
        batch_size=int(batch_size),
        seq_len=int(seq_len),
        kv_dtype=str(kv_dtype),
        weights_mode=weights_mode,  # type: ignore
        kv_mode=kv_mode,  # type: ignore
        tp=int(tp),
        pp=int(pp),
    )

    vram_gib = bytes_to_gib(est.vram_bytes)
    reserve_gib = bytes_to_gib(est.reserve_bytes)
    overhead_gib_v = bytes_to_gib(est.overhead_bytes)
    weights_gib = bytes_to_gib(est.weights_bytes)
    kv_gib = bytes_to_gib(est.kv_bytes)

    a, b, c, d, e = st.columns(5)
    a.metric("VRAM", f"{vram_gib:.0f} GiB")
    b.metric("Usable", f"{bytes_to_gib(est.usable_bytes):.2f} GiB")
    c.metric("Fits?", "YES" if est.fits else "NO")
    d.metric("Weights", format_bytes(est.weights_bytes))
    e.metric("KV", format_bytes(est.kv_bytes))

    st.write(
        f"**Total used:** {format_bytes(est.total_bytes)}  •  "
        f"**Headroom:** {format_bytes(est.headroom_bytes)}"
    )

    if est.max_seq_under_budget is not None:
        st.info(f"Max context under this budget (approx): **{est.max_seq_under_budget:,} tokens**")

    if est.notes:
        st.caption(est.notes)

    _draw_single_gpu_breakdown(
        vram_gib=vram_gib,
        reserve_gib=reserve_gib,
        overhead_gib=overhead_gib_v,
        weights_gib=weights_gib,
        kv_gib=kv_gib,
    )

    # JSON-serializable payload
    return {
        "gpu_profile": prof.name,
        "vram_gib": float(prof.vram_gib),
        "reserve_pct": float(reserve_pct),
        "overhead_gib": float(overhead_gib),
        "weights_mode": weights_mode,
        "kv_mode": kv_mode,
        "tp_estimate": int(tp),
        "pp_estimate": int(pp),
        "weights_bytes_total": int(weights_bytes_total),
        "batch_size": int(batch_size),
        "seq_len": int(seq_len),
        "kv_dtype": str(kv_dtype),
        "result": {
            "usable_bytes": int(est.usable_bytes),
            "weights_bytes": int(est.weights_bytes),
            "kv_bytes": int(est.kv_bytes),
            "total_bytes": int(est.total_bytes),
            "headroom_bytes": int(est.headroom_bytes),
            "fits": bool(est.fits),
            "max_seq_under_budget": int(est.max_seq_under_budget) if est.max_seq_under_budget is not None else None,
        },
    }
