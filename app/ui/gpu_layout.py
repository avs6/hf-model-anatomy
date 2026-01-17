from __future__ import annotations

import matplotlib.pyplot as plt
import streamlit as st

from anatomy.analyze.gpu_budget import compute_budget, bytes_to_gib
from anatomy.analyze.kv_cache import format_bytes
from anatomy.hardware.gpus import GPU_PROFILES
from anatomy.normalize.canonical import CanonicalModelSpec
from app.ui.hgx_diagram import render_physical_layout


def _draw_gpu_bars_avg(
    active_gpus: int,
    vram_gib: float,
    reserve_gib: float,
    weights_gib_avg: float,
    kv_gib_avg: float,
):
    fig = plt.figure()
    ax = plt.gca()

    xs = list(range(active_gpus))
    bottoms = [0.0] * active_gpus

    ax.bar(xs, [reserve_gib] * active_gpus, bottom=bottoms, label="Reserve")
    bottoms = [b + reserve_gib for b in bottoms]

    ax.bar(xs, [weights_gib_avg] * active_gpus, bottom=bottoms, label="Weights (avg)")
    bottoms = [b + weights_gib_avg for b in bottoms]

    ax.bar(xs, [kv_gib_avg] * active_gpus, bottom=bottoms, label="KV (avg)")

    ax.set_xticks(xs, [f"GPU{i}" for i in xs])
    ax.set_ylabel("GiB")
    ax.set_title("Per-GPU VRAM breakdown (average of active GPUs)")
    ax.legend()
    st.pyplot(fig, clear_figure=True)


def gpu_budget_panel(
    spec: CanonicalModelSpec,
    weights_bytes_total: int,
    batch_size: int,
    seq_len: int,
    kv_dtype: str,
) -> None:
    """
    Multi-GPU budget panel with TP + PP stages.
    - PP splits layers (and KV) across stages.
    - TP shards within a stage.
    - KV/weights can be replicated or TP-sharded.
    """
    st.subheader("Multi-GPU placement · TP/PP · KV & weights budget")

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        gpu_name = st.selectbox(
            "GPU profile",
            list(GPU_PROFILES.keys()),
            index=0,
            key="gpu_profile",
        )
    with c2:
        gpus = st.number_input("GPU count", min_value=1, value=8, step=1, key="gpu_count")

    with c3:
        tp_default = st.session_state.get("tp_recommended", min(4, int(gpus)))
        tp = st.number_input(
            "Tensor parallel (TP)",
            min_value=1,
            value=int(tp_default),
            step=1,
            key="tp_input",
        )

    with c4:
        # default PP to fill GPUs: pp ~= gpus/tp, clamped
        pp_default = st.session_state.get(
            "pp_recommended",
            max(1, int(gpus) // max(1, int(tp))),
        )
        pp = st.number_input(
            "Pipeline parallel (PP)",
            min_value=1,
            value=int(pp_default),
            step=1,
            key="pp_input",
        )

    with c5:
        reserve_pct = st.slider(
            "VRAM reserve %",
            min_value=0,
            max_value=50,
            value=15,
            step=5,
            key="reserve_pct",
        ) / 100.0

    # Normalize obvious bad combos (keep UX simple)
    if int(tp) > int(gpus):
        tp = int(gpus)
    if int(pp) > int(gpus):
        pp = int(gpus)

    required = int(tp) * int(pp)
    if required > int(gpus):
        st.warning(
            f"TP×PP={required} requires {required} GPUs, but GPU count={gpus}. "
            f"Lower TP or PP (or increase GPU count). Extra math still runs but placement is incomplete."
        )

    st.caption(
        "Assumptions (DP=1): PP splits layers across stages; TP shards within a stage. "
        "KV cache can be replicated (worst-case) or TP-sharded (best-case, engine-aware)."
    )

    m1, m2 = st.columns(2)
    with m1:
        weights_mode_label = st.selectbox(
            "Weights placement",
            ["tp_sharded (typical)", "replicated (worst-case)"],
            index=0,
            key="weights_mode_label",
        )
        weights_mode = "tp_sharded" if weights_mode_label.startswith("tp_sharded") else "replicated"

    with m2:
        kv_mode_label = st.selectbox(
            "KV cache placement",
            ["tp_sharded (best-case)", "replicated (worst-case)"],
            index=0,
            key="kv_mode_label",
        )
        kv_mode = "tp_sharded" if kv_mode_label.startswith("tp_sharded") else "replicated"

    prof = GPU_PROFILES[gpu_name]

    # ---- Recommend TP×PP (grid search) ----
    st.markdown("##### Auto-tune TP×PP")
    g1, g2 = st.columns([2, 1])
    with g1:
        goal = st.selectbox(
            "Optimization goal",
            ["Max context", "Max headroom", "Min GPUs required"],
            index=0,
            key="tp_pp_goal",
        )
    with g2:
        run_search = st.button("Search TP×PP", width="stretch", key="search_tp_pp")

    if run_search:
        best = None
        # Search sensible ranges: TP=1..gpus, PP=1..gpus, but only combos with tp*pp<=gpus
        for pp_cand in range(1, int(gpus) + 1):
            for tp_cand in range(1, int(gpus) + 1):
                if tp_cand * pp_cand > int(gpus):
                    continue
                r = compute_budget(
                    spec=spec,
                    gpus=int(gpus),
                    tp=tp_cand,
                    pp=pp_cand,
                    vram_gib=float(prof.vram_gib),
                    reserve_pct=float(reserve_pct),
                    batch_size=int(batch_size),
                    seq_len=int(seq_len),
                    kv_dtype=str(kv_dtype),
                    weights_bytes_total=int(weights_bytes_total),
                    weights_mode=weights_mode,  # type: ignore
                    kv_mode=kv_mode,            # type: ignore
                )
                if not r.fits_all:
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
                else:  # Min GPUs required
                    score = (-used_gpus, max_ctx, min_headroom)

                if best is None or score > best["score"]:
                    best = {"tp": tp_cand, "pp": pp_cand, "score": score, "used": used_gpus, "ctx": max_ctx, "head": min_headroom}

        if best is None:
            st.error("No TP×PP combo (with tp*pp<=GPU count) fits under current assumptions.")
        else:
            st.success(
                f"Best TP×PP: **TP={best['tp']}**, **PP={best['pp']}**  "
                f"(uses {best['used']} GPUs) · max ctx ≈ {best['ctx']:,} · min headroom ≈ {bytes_to_gib(best['head']):.2f} GiB"
            )
            st.session_state["tp_recommended"] = best["tp"]
            st.session_state["pp_recommended"] = best["pp"]
            st.rerun()

    # ---- Recommend TP (PP fixed) ----
    if st.button("Recommend TP to fit (PP fixed)", width="stretch", key="recommend_tp"):
        best_tp = None
        for t in range(1, int(gpus) + 1):
            if t * int(pp) > int(gpus):
                continue
            r = compute_budget(
                spec=spec,
                gpus=int(gpus),
                tp=t,
                pp=int(pp),
                vram_gib=float(prof.vram_gib),
                reserve_pct=float(reserve_pct),
                batch_size=int(batch_size),
                seq_len=int(seq_len),
                kv_dtype=str(kv_dtype),
                weights_bytes_total=int(weights_bytes_total),
                weights_mode=weights_mode,  # type: ignore
                kv_mode=kv_mode,            # type: ignore
            )
            if r.fits_all:
                best_tp = t
                break

        if best_tp is not None:
            st.success(f"Recommended TP: **{best_tp}** (PP fixed at {int(pp)})")
            st.session_state["tp_recommended"] = best_tp
            st.rerun()
        else:
            st.error("No TP value fits under current assumptions (PP fixed).")

    # ---- Compute budget ----
    res = compute_budget(
        spec=spec,
        gpus=int(gpus),
        tp=int(tp),
        pp=int(pp),
        vram_gib=float(prof.vram_gib),
        reserve_pct=float(reserve_pct),
        batch_size=int(batch_size),
        seq_len=int(seq_len),
        kv_dtype=str(kv_dtype),
        weights_bytes_total=int(weights_bytes_total),
        weights_mode=weights_mode,  # type: ignore
        kv_mode=kv_mode,            # type: ignore
    )

    active = [i for i, s in enumerate(res.stage_of_gpu) if s is not None]
    active_n = max(1, len(active))

    w_avg = int(sum(res.weights_per_gpu[i] for i in active) / active_n) if active else 0
    k_avg = int(sum(res.kv_per_gpu[i] for i in active) / active_n) if active else 0
    headroom_min = min(res.headroom_per_gpu[i] for i in active) if active else 0

    a, b, c, d, e = st.columns(5)
    a.metric("VRAM / GPU", f"{prof.vram_gib:.0f} GiB")
    b.metric("Usable / GPU", f"{bytes_to_gib(res.usable_bytes):.2f} GiB")
    c.metric("Fits (all active)?", "YES" if res.fits_all else "NO")
    d.metric("Weights avg / GPU", format_bytes(w_avg))
    e.metric("KV avg / GPU", format_bytes(k_avg))

    st.write(
        f"**Tightest headroom (active GPU):** {format_bytes(headroom_min)}  •  "
        f"**Reserve / GPU:** {format_bytes(res.reserve_bytes)}"
    )

    if res.max_seq_under_budget is not None:
        st.info(f"Max context under VRAM budget (tightest active GPU): **{res.max_seq_under_budget:,} tokens**")

    if res.notes:
        st.caption(res.notes)

    _draw_gpu_bars_avg(
        active_gpus=active_n,
        vram_gib=float(prof.vram_gib),
        reserve_gib=bytes_to_gib(res.reserve_bytes),
        weights_gib_avg=bytes_to_gib(w_avg),
        kv_gib_avg=bytes_to_gib(k_avg),
    )

    st.markdown("#### Physical layout (PP stages + per-GPU allocations)")
    render_physical_layout(
        title=f"TP={res.tp} · PP={res.pp} · Weights={res.weights_mode} · KV={res.kv_mode}",
        gpu_profile_name=prof.name,
        gpus=res.gpus,
        vram_bytes=res.vram_bytes,
        stage_of_gpu=res.stage_of_gpu,
        reserve_bytes=res.reserve_bytes,
        weights_per_gpu=res.weights_per_gpu,
        kv_per_gpu=res.kv_per_gpu,
    )

    with st.expander("Per-GPU table"):
        rows = []
        for i in range(res.gpus):
            rows.append(
                {
                    "gpu": f"GPU{i}",
                    "stage": f"S{res.stage_of_gpu[i]}" if res.stage_of_gpu[i] is not None else "IDLE",
                    "weights": format_bytes(res.weights_per_gpu[i]),
                    "kv": format_bytes(res.kv_per_gpu[i]),
                    "total": format_bytes(res.total_per_gpu[i]),
                    "headroom": format_bytes(res.headroom_per_gpu[i]) if res.stage_of_gpu[i] is not None else "—",
                }
            )
        st.dataframe(rows, width="stretch")

    with st.expander("Budget details (raw)"):
        st.json(
            {
                "gpu_profile": prof.name,
                "gpus": res.gpus,
                "tp": res.tp,
                "pp": res.pp,
                "weights_mode": res.weights_mode,
                "kv_mode": res.kv_mode,
                "weights_bytes_total": res.weights_bytes_total,
                "kv_bytes_total": res.kv_bytes_total,
                "reserve_bytes": res.reserve_bytes,
                "usable_bytes": res.usable_bytes,
                "fits_all": res.fits_all,
                "max_seq_under_budget": res.max_seq_under_budget,
            }
        )
