from __future__ import annotations

import matplotlib.pyplot as plt
import streamlit as st

from anatomy.analyze.gpu_budget import compute_budget, bytes_to_gib
from anatomy.analyze.kv_cache import format_bytes
from anatomy.hardware.gpus import GPU_PROFILES
from anatomy.normalize.canonical import CanonicalModelSpec


def _draw_gpu_bars(gpus: int, vram_gib: float, reserve_gib: float, weights_gib: float, kv_gib: float):
    # Simple schematic: one stacked bar per GPU
    fig = plt.figure()
    ax = plt.gca()

    xs = list(range(gpus))
    bottoms = [0.0] * gpus

    ax.bar(xs, [reserve_gib] * gpus, bottom=bottoms, label="Reserve")
    bottoms = [b + reserve_gib for b in bottoms]

    ax.bar(xs, [weights_gib] * gpus, bottom=bottoms, label="Weights")
    bottoms = [b + weights_gib for b in bottoms]

    ax.bar(xs, [kv_gib] * gpus, bottom=bottoms, label="KV cache")

    ax.set_xticks(xs, [f"GPU{i}" for i in xs])
    ax.set_ylabel("GiB")
    ax.set_title("Per-GPU VRAM breakdown (schematic)")
    ax.set_ylim(0, max(vram_gib, reserve_gib + weights_gib + kv_gib) * 1.05)
    ax.legend()

    st.pyplot(fig, clear_figure=True)


def gpu_budget_panel(
    spec: CanonicalModelSpec,
    weights_bytes_total: int,
    batch_size: int,
    seq_len: int,
    kv_dtype: str,
):
    st.subheader("Multi-GPU placement + KV/weights budget")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        gpu_name = st.selectbox("GPU profile", list(GPU_PROFILES.keys()), index=0, key="gpu_profile")
    with c2:
        gpus = st.number_input("GPU count", min_value=1, value=4, step=1, key="gpu_count")

    with c3:
        tp_default = st.session_state.get("tp_recommended", min(4, int(gpus)))
        tp = st.number_input(
            "Tensor parallel (TP)",
            min_value=1,
            value=int(tp_default),
            step=1,
            key="tp_input",
        )
        # keep TP <= GPU count
        if int(tp) > int(gpus):
            tp = int(gpus)

    with c4:
        reserve_pct = st.slider("VRAM reserve %", min_value=0, max_value=50, value=15, step=5, key="vram_reserve") / 100.0

    st.caption(
        "Assumptions: TP shards weights. KV may be replicated (worst-case) or sharded by TP (best-case). "
        "Different inference engines can differ; treat this as an analyzer with adjustable assumptions."
    )

    m1, m2 = st.columns(2)
    with m1:
        weights_mode_label = st.selectbox(
            "Weights placement",
            ["tp_sharded (typical TP)", "replicated (worst-case)"],
            index=0,
            key="weights_mode_label",
        )
        weights_mode = "tp_sharded" if weights_mode_label.startswith("tp_sharded") else "replicated"

    with m2:
        kv_mode_label = st.selectbox(
            "KV placement",
            ["tp_sharded (best-case, TP-aware)", "replicated (worst-case)"],
            index=0,
            key="kv_mode_label",
        )
        kv_mode = "tp_sharded" if kv_mode_label.startswith("tp_sharded") else "replicated"

    prof = GPU_PROFILES[gpu_name]

    # Recommend the smallest TP (<= GPU count) that fits under current assumptions
    if st.button("Recommend TP to fit", width="stretch", key="recommend_tp"):
        best = None
        for t in range(1, int(gpus) + 1):
            r = compute_budget(
                spec,
                gpus=int(gpus),
                tp=t,
                vram_gib=float(prof.vram_gib),
                reserve_pct=float(reserve_pct),
                batch_size=int(batch_size),
                seq_len=int(seq_len),
                kv_dtype=str(kv_dtype),
                weights_bytes_total=int(weights_bytes_total),
                weights_mode=weights_mode,  # type: ignore
                kv_mode=kv_mode,            # type: ignore
            )
            if r.fits:
                best = t
                break

        if best is not None:
            st.success(f"Recommended TP: **{best}** (smallest TP that fits)")
            st.session_state["tp_recommended"] = best
            st.rerun()
        else:
            st.error("No TP value up to GPU count fits with current assumptions.")

    res = compute_budget(
        spec,
        gpus=int(gpus),
        tp=int(tp),
        vram_gib=float(prof.vram_gib),
        reserve_pct=float(reserve_pct),
        batch_size=int(batch_size),
        seq_len=int(seq_len),
        kv_dtype=str(kv_dtype),
        weights_bytes_total=int(weights_bytes_total),
        weights_mode=weights_mode,  # type: ignore
        kv_mode=kv_mode,            # type: ignore
    )

    a, b, c, d = st.columns(4)
    a.metric("VRAM / GPU", f"{prof.vram_gib:.0f} GiB")
    b.metric("Usable / GPU", f"{bytes_to_gib(res.usable_bytes):.2f} GiB")
    c.metric("Fits?", "YES" if res.fits else "NO")
    d.metric("Headroom / GPU", f"{bytes_to_gib(res.headroom_per_gpu):.2f} GiB")

    st.write(
        f"**Weights / GPU:** {format_bytes(res.weights_per_gpu)}  •  "
        f"**KV / GPU:** {format_bytes(res.kv_per_gpu)}  •  "
        f"**Reserve / GPU:** {format_bytes(res.reserve_bytes)}"
    )

    if res.max_seq_under_budget is not None:
        st.info(f"Max context under VRAM budget (approx): **{res.max_seq_under_budget:,} tokens**")

    if res.notes:
        st.caption(res.notes)

    # Draw schematic “physical” layout: 1 bar per GPU
    _draw_gpu_bars(
        gpus=int(gpus),
        vram_gib=float(prof.vram_gib),
        reserve_gib=bytes_to_gib(res.reserve_bytes),
        weights_gib=bytes_to_gib(res.weights_per_gpu),
        kv_gib=bytes_to_gib(res.kv_per_gpu),
    )

    with st.expander("Budget details"):
        st.json(
            {
                "gpu_profile": prof.name,
                "gpus": res.gpus,
                "tp": res.tp,
                "weights_mode": res.weights_mode,
                "kv_mode": res.kv_mode,
                "weights_bytes_total": res.weights_bytes_total,
                "kv_bytes_total": res.kv_bytes_total,
                "weights_per_gpu": res.weights_per_gpu,
                "kv_per_gpu": res.kv_per_gpu,
                "reserve_bytes": res.reserve_bytes,
                "usable_bytes": res.usable_bytes,
                "headroom_per_gpu": res.headroom_per_gpu,
            }
        )
