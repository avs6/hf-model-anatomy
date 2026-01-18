# app/ui/gpu_layout.py
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from anatomy.analyze.gpu_budget import compute_budget, bytes_to_gib
from anatomy.analyze.kv_cache import estimate_kv_cache, format_bytes
from anatomy.hardware.gpus import GPU_PROFILES
from anatomy.normalize.canonical import CanonicalModelSpec
from app.ui.hgx_diagram import render_physical_layout


# -----------------------------
# Small helpers (UI-safe)
# -----------------------------

def _safe_int(x, default: int = 1) -> int:
    try:
        return int(x)
    except Exception:
        return default


def _tp_pp_controls(*, gpus: int) -> tuple[int, int]:
    """
    Returns (tp, pp) while avoiding Streamlit slider degenerate-range bugs.
    Also avoids modifying widget-bound session_state keys after instantiation.
    """
    g = max(1, int(gpus))

    c3, c4 = st.columns(2)

    # TP control
    with c3:
        if g == 1:
            st.number_input("Tensor parallel (TP)", min_value=1, max_value=1, value=1, step=1, key="tp_input_disabled", disabled=True)
            tp = 1
        else:
            # valid slider range: [1..g]
            tp_default = st.session_state.get("tp_recommended", min(4, g))
            tp_default = max(1, min(int(tp_default), g))
            tp = st.slider(
                "Tensor parallel (TP)",
                min_value=1,
                max_value=g,
                value=tp_default,
                step=1,
                key="tp_input",
            )

    # PP control
    with c4:
        if g == 1:
            st.number_input("Pipeline parallel (PP)", min_value=1, max_value=1, value=1, step=1, key="pp_input_disabled", disabled=True)
            pp = 1
        else:
            pp_default = st.session_state.get("pp_recommended", max(1, g // max(1, int(tp))))
            pp_default = max(1, min(int(pp_default), g))
            pp = st.slider(
                "Pipeline parallel (PP)",
                min_value=1,
                max_value=g,
                value=pp_default,
                step=1,
                key="pp_input",
            )

    tp_i = max(1, min(int(tp), g))
    pp_i = max(1, min(int(pp), g))
    return tp_i, pp_i


def _draw_gpu_bars_avg(
    active_gpus: int,
    reserve_gib: float,
    overhead_gib: float,
    weights_gib_avg: float,
    kv_gib_avg: float,
):
    fig = plt.figure()
    ax = plt.gca()

    xs = list(range(active_gpus))
    bottoms = [0.0] * active_gpus

    ax.bar(xs, [reserve_gib] * active_gpus, bottom=bottoms, label="Reserve")
    bottoms = [b + reserve_gib for b in bottoms]

    ax.bar(xs, [overhead_gib] * active_gpus, bottom=bottoms, label="Overhead")
    bottoms = [b + overhead_gib for b in bottoms]

    ax.bar(xs, [weights_gib_avg] * active_gpus, bottom=bottoms, label="Weights (avg)")
    bottoms = [b + weights_gib_avg for b in bottoms]

    ax.bar(xs, [kv_gib_avg] * active_gpus, bottom=bottoms, label="KV (avg)")

    ax.set_xticks(xs, [f"GPU{i}" for i in xs])
    ax.set_ylabel("GiB")
    ax.set_title("Per-GPU VRAM breakdown (average of active GPUs)")
    ax.legend()
    st.pyplot(fig, clear_figure=True)


# -----------------------------
# Main panel
# -----------------------------

def gpu_budget_panel(
    spec: CanonicalModelSpec,
    *,
    weights_bytes_total: int,
    batch_size: int,
    seq_len: int,
    kv_dtype: str,
) -> dict:
    """
    Multi-GPU placement + HGX schematic panel.
    Keeps features:
      - TP/PP controls
      - weights_mode / kv_mode
      - reserve slider
      - overhead slider (new)
      - auto-tune TP×PP grid search
      - per-GPU table
      - HGX schematic render
    """
    st.subheader("Multi-GPU placement · TP/PP · KV & weights budget")

    # ---- Controls ----
    c1, c2, c5 = st.columns([2, 2, 2])

    with c1:
        gpu_name = st.selectbox(
            "GPU profile",
            options=list(GPU_PROFILES.keys()),
            index=0,
            key="gpu_profile_name",
        )

    with c2:
        # Force allowed GPU counts only
        allowed = [1, 2, 4, 8, 16]
        # Keep prior selection if valid, else default 8
        prev = _safe_int(st.session_state.get("gpu_count_sel", 8), 8)
        default = prev if prev in allowed else 8
        gpus = st.selectbox(
            "GPU count",
            options=allowed,
            index=allowed.index(default),
            key="gpu_count_sel",
        )

    # TP/PP (safe)
    tp, pp = _tp_pp_controls(gpus=int(gpus))

    with c5:
        reserve_pct = (
            st.slider(
                "VRAM reserve %",
                min_value=0,
                max_value=50,
                value=15,
                step=5,
                key="reserve_pct",
            )
            / 100.0
        )

    # Extra knobs row
    k1, k2, k3 = st.columns(3)
    with k1:
        weights_mode = st.selectbox(
            "Weights mode",
            options=["tp_sharded", "replicated"],
            index=0,
            key="weights_mode",
        )
    with k2:
        kv_mode = st.selectbox(
            "KV mode",
            options=["tp_sharded", "replicated"],
            index=0,
            key="kv_mode",
        )
    with k3:
        overhead_gib = st.slider(
            "Overhead per GPU (GiB)",
            min_value=0.0,
            max_value=40.0,
            value=8.0,
            step=1.0,
            key="overhead_gib",
            help="Flat per-GPU VRAM reserved for activations, workspace, CUDA graphs, etc.",
        )

    prof = GPU_PROFILES[gpu_name]
    vram_gib = float(prof.vram_gib)

    required = int(tp) * int(pp)
    if required > int(gpus):
        st.warning(
            f"TP×PP={required} requires {required} GPUs, but GPU count={gpus}. "
            f"Lower TP or PP (or increase GPU count)."
        )

    # ---- Auto-tune TP×PP (grid search) ----
    st.markdown("##### Auto-tune TP×PP")
    g1, g2 = st.columns([2, 1])
    with g1:
        goal = st.selectbox(
            "Goal",
            ["Max context", "Max headroom", "Min GPUs required"],
            index=0,
            key="autotune_goal",
        )
    with g2:
        run_search = st.button("Find best TP×PP", width="stretch", key="run_tp_pp_search")

    if run_search:
        best = None
        for pp_cand in range(1, int(gpus) + 1):
            for tp_cand in range(1, int(gpus) + 1):
                if tp_cand * pp_cand > int(gpus):
                    continue

                r = compute_budget(
                    spec=spec,
                    gpus=int(gpus),
                    tp=int(tp_cand),
                    pp=int(pp_cand),
                    vram_gib=float(vram_gib),
                    reserve_pct=float(reserve_pct),
                    batch_size=int(batch_size),
                    seq_len=int(seq_len),
                    kv_dtype=str(kv_dtype),
                    weights_bytes_total=int(weights_bytes_total),
                    weights_mode=str(weights_mode),
                    kv_mode=str(kv_mode),
                    overhead_gib_per_gpu=float(overhead_gib),
                )

                if not getattr(r, "fits_all", False):
                    continue

                active = [i for i, s in enumerate(r.stage_of_gpu) if s is not None]
                if not active:
                    continue

                min_headroom = min(r.headroom_per_gpu[i] for i in active)
                max_ctx = r.max_seq_under_budget if r.max_seq_under_budget is not None else 0
                used_gpus = tp_cand * pp_cand

                if goal == "Max context":
                    score = (max_ctx, min_headroom, -used_gpus)
                elif goal == "Max headroom":
                    score = (min_headroom, max_ctx, -used_gpus)
                else:
                    score = (-used_gpus, max_ctx, min_headroom)

                if best is None or score > best["score"]:
                    best = {
                        "tp": tp_cand,
                        "pp": pp_cand,
                        "score": score,
                        "used": used_gpus,
                        "ctx": max_ctx,
                        "head": min_headroom,
                    }

        if best is None:
            st.error("No TP×PP combo (with tp*pp<=GPU count) fits under current assumptions.")
        else:
            st.success(
                f"Best TP×PP: **TP={best['tp']}**, **PP={best['pp']}**  "
                f"(uses {best['used']} GPUs) · max ctx ≈ {best['ctx']:,} · "
                f"min headroom ≈ {bytes_to_gib(best['head']):.2f} GiB"
            )
            # Queue recommendations (do NOT mutate widget keys directly)
            st.session_state["tp_recommended"] = best["tp"]
            st.session_state["pp_recommended"] = best["pp"]
            st.rerun()

    # ---- Compute placement ----
    res = compute_budget(
        spec=spec,
        gpus=int(gpus),
        tp=int(tp),
        pp=int(pp),
        vram_gib=float(vram_gib),
        reserve_pct=float(reserve_pct),
        batch_size=int(batch_size),
        seq_len=int(seq_len),
        kv_dtype=str(kv_dtype),
        weights_bytes_total=int(weights_bytes_total),
        weights_mode=str(weights_mode),
        kv_mode=str(kv_mode),
        overhead_gib_per_gpu=float(overhead_gib),
    )

    # ---- Summary metrics ----
    active = [i for i, s in enumerate(res.stage_of_gpu) if s is not None]
    active_gpus = len(active)
    reserve_gib = bytes_to_gib(res.reserve_bytes)
    overhead_bytes = getattr(res, "overhead_bytes", int(overhead_gib * (1024**3)))
    overhead_gib_effective = bytes_to_gib(overhead_bytes)

    if active_gpus > 0:
        weights_gib_avg = bytes_to_gib(sum(res.weights_per_gpu[i] for i in active) // max(1, active_gpus))
        kv_gib_avg = bytes_to_gib(sum(res.kv_per_gpu[i] for i in active) // max(1, active_gpus))
        min_headroom = min(res.headroom_per_gpu[i] for i in active)
    else:
        weights_gib_avg = 0.0
        kv_gib_avg = 0.0
        min_headroom = min(res.headroom_per_gpu) if res.headroom_per_gpu else 0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("VRAM / GPU", f"{vram_gib:.0f} GiB")
    m2.metric("Active GPUs", str(active_gpus))
    m3.metric("Fits?", "YES" if getattr(res, "fits_all", False) else "NO")
    m4.metric("Min headroom", f"{bytes_to_gib(min_headroom):.2f} GiB")

    if res.max_seq_under_budget is not None:
        st.caption(f"Max seq under budget (rough): {int(res.max_seq_under_budget):,} tokens")

    # ---- Chart ----
    if active_gpus > 0:
        _draw_gpu_bars_avg(
            active_gpus=active_gpus,
            reserve_gib=reserve_gib,
            overhead_gib=overhead_gib_effective,
            weights_gib_avg=weights_gib_avg,
            kv_gib_avg=kv_gib_avg,
        )

    # ---- Table ----
    st.markdown("##### Per-GPU breakdown")
    rows = []
    for i in range(int(gpus)):
        stage = res.stage_of_gpu[i] if i < len(res.stage_of_gpu) else None
        is_active = stage is not None
        rows.append(
            {
                "gpu": f"GPU{i}",
                "stage": (f"S{stage}" if stage is not None else "—"),
                "weights": format_bytes(res.weights_per_gpu[i]) if is_active else "—",
                "kv": format_bytes(res.kv_per_gpu[i]) if is_active else "—",
                "headroom": format_bytes(res.headroom_per_gpu[i]) if is_active else "—",
            }
        )
    df = pd.DataFrame(rows)
    st.dataframe(df, width="stretch", hide_index=True)

    # ---- HGX schematic ----
    st.markdown("##### HGX schematic (placement)")
    render_physical_layout(
        title="Placement view",
        gpu_profile_name=gpu_name,
        gpus=int(gpus),
        vram_bytes=int(res.vram_bytes),
        stage_of_gpu=list(res.stage_of_gpu),
        reserve_bytes=int(res.reserve_bytes + overhead_bytes),
        weights_per_gpu=list(res.weights_per_gpu),
        kv_per_gpu=list(res.kv_per_gpu),
    )

    payload = {
        "gpu_profile": gpu_name,
        "gpus": int(gpus),
        "tp": int(tp),
        "pp": int(pp),
        "reserve_pct": float(reserve_pct),
        "overhead_gib_per_gpu": float(overhead_gib),
        "weights_mode": str(weights_mode),
        "kv_mode": str(kv_mode),
        "weights_bytes_total": int(weights_bytes_total),
        "kv_dtype": str(kv_dtype),
        "batch_size": int(batch_size),
        "seq_len": int(seq_len),
        "fits_all": bool(getattr(res, "fits_all", False)),
        "min_headroom_bytes": int(min_headroom),
        "max_seq_under_budget": (int(res.max_seq_under_budget) if res.max_seq_under_budget is not None else None),
    }
    return payload
