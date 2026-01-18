from __future__ import annotations

from typing import Dict, List

import streamlit as st

try:
    import plotly.graph_objects as go
except Exception:  # pragma: no cover
    go = None  # plotly is optional; we'll fall back to a simple table-only view.

from anatomy.analyze.kv_cache import estimate_kv_cache, format_bytes
from anatomy.normalize.canonical import CanonicalModelSpec


def _bytes_to_gib(b: int) -> float:
    return float(b) / (1024**3)


def _gib_to_bytes(gib: float) -> int:
    return int(float(gib) * (1024**3))


def _default_seq_sweep(max_seq: int) -> List[int]:
    base = [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072]
    return [s for s in base if s <= int(max_seq)]


def kv_vs_gpu_overlay_panel(
    spec: CanonicalModelSpec,
    *,
    batch_size: int,
    dtype: str,
    key_prefix: str = "kv_gpu_overlay",
) -> None:
    """
    P2.x: KV budget vs GPU memory (visual overlay).
    This is a *KV-only* overlay (does NOT include weights unless you reserve for them).
    Keep it self-contained: owns its own GPU inputs to avoid crowding shared KV controls.

    Key handling:
      - key_prefix namespaces widget keys so this panel can be rendered more than once safely.
    """
    kp = (key_prefix or "kv_gpu_overlay").strip()

    with st.expander("KV vs GPU memory (overlay)", expanded=False):
        st.caption(
            "This compares **KV cache** to an effective GPU memory budget. "
            "Set a GPU size and reserve memory for weights + activations/workspace."
        )

        # --- Inputs ---
        c1, c2, c3, c4 = st.columns([1, 1, 1, 1])
        with c1:
            gpu_mem_gib = st.selectbox(
                "GPU memory (GiB)",
                options=[16, 24, 32, 40, 48, 64, 80, 96, 120, 141, 160, 192],
                index=6,  # 80
                key=f"{kp}__gpu_mem_gib",
            )
        with c2:
            reserved_gib = st.number_input(
                "Reserved (GiB)",
                min_value=0.0,
                value=24.0,
                step=1.0,
                help="Reserve for weights + activations/workspace + fragmentation.",
                key=f"{kp}__reserved_gib",
            )
        with c3:
            max_seq = st.selectbox(
                "Max seq to plot",
                options=[4096, 8192, 16384, 32768, 65536, 131072],
                index=3,  # 32768
                key=f"{kp}__max_seq",
            )
        with c4:
            show_per_layer = st.checkbox(
                "Show per-layer line",
                value=False,
                key=f"{kp}__show_per_layer",
            )

        eff_budget_gib = max(0.0, float(gpu_mem_gib) - float(reserved_gib))
        eff_budget_bytes = _gib_to_bytes(eff_budget_gib)

        # --- Current point ---
        est_now = estimate_kv_cache(
            spec=spec,
            batch_size=int(batch_size),
            seq_len=int(st.session_state.get("kv_seq_shared", 2048) or 2048),
            dtype=str(dtype),
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("GPU (GiB)", f"{float(gpu_mem_gib):.0f}")
        m2.metric("Reserved (GiB)", f"{float(reserved_gib):.1f}")
        m3.metric("Effective KV budget", f"{eff_budget_gib:.1f} GiB")
        fits_now = "—"
        if eff_budget_bytes > 0 and int(est_now.bytes_total) > 0:
            fits_now = "YES" if int(est_now.bytes_total) <= eff_budget_bytes else "NO"
        m4.metric("Fits @ current seq?", fits_now)

        # --- Sweep ---
        seqs = _default_seq_sweep(int(max_seq))
        totals_gib: List[float] = []
        per_layer_gib: List[float] = []
        deltas_gib: List[float] = []
        rows: List[Dict[str, object]] = []

        for i, s in enumerate(seqs):
            e = estimate_kv_cache(spec=spec, batch_size=int(batch_size), seq_len=int(s), dtype=str(dtype))
            t_gib = _bytes_to_gib(int(e.bytes_total))
            pl_gib = _bytes_to_gib(int(e.bytes_per_layer))

            # Calculate Delta (marginal cost)
            d_gib = (t_gib - totals_gib[i-1]) if i > 0 else 0.0
            
            totals_gib.append(t_gib)
            per_layer_gib.append(pl_gib)
            deltas_gib.append(d_gib)

            fits = "—"
            if eff_budget_bytes > 0 and int(e.bytes_total) > 0:
                fits = "YES" if int(e.bytes_total) <= eff_budget_bytes else "NO"

            rows.append(
                {
                    "seq_len": int(s),
                    "kv_total": format_bytes(int(e.bytes_total)),
                    "kv_total_gib": round(t_gib, 4),
                    "kv_per_layer": format_bytes(int(e.bytes_per_layer)),
                    "kv_per_layer_gib": round(pl_gib, 6),
                    "fits?": fits,
                }
            )

        # --- Plotly chart ---
        if go is not None:
            fig = go.Figure()

            fig.add_trace(
                go.Scatter(
                    x=seqs,
                    y=totals_gib,
                    customdata=deltas_gib,
                    mode="lines+markers",
                    name="KV total (GiB)",
                    hovertemplate=(
                        "<b>Seq: %{x}</b><br>"
                        "Total: %{y:.3f} GiB<br>"
                        "Delta: +%{customdata:.3f} GiB"
                        "<extra></extra>"
                    ),
                )
            )

            if show_per_layer:
                fig.add_trace(
                    go.Scatter(
                        x=seqs,
                        y=per_layer_gib,
                        mode="lines+markers",
                        name="KV per-layer (GiB)",
                        hovertemplate="seq=%{x}<br>per-layer=%{y:.6f} GiB<extra></extra>",
                    )
                )

            if eff_budget_gib > 0:
                fig.add_hline(
                    y=eff_budget_gib,
                    line_width=2,
                    line_dash="dash",
                    line_color="red",
                    annotation_text="Effective KV budget",
                    annotation_position="top left",
                )

            fig.update_layout(
                title=dict(
                    text="KV vs GPU memory (overlay)",
                    x=0.0,
                    y=0.95,
                    yanchor="top"
                ),
                height=450,
                margin=dict(l=10, r=10, t=100, b=10),
                xaxis_title="Sequence length (tokens)",
                yaxis_title="Memory (GiB)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                hovermode="x unified"
            )
            st.plotly_chart(fig, use_container_width=True, key=f"{kp}__plotly")

        else:
            st.info("Plotly not available; showing table only.")

        # --- Table ---
        with st.expander("Sweep table", expanded=True):
            st.dataframe(rows, width="stretch", hide_index=True)

        st.caption(
            "Tip: If you want this to be closer to reality, set **Reserved (GiB)** to cover "
            "weights + activations/workspace + fragmentation. KV cache is only one slice of GPU memory."
        )


__all__ = ["kv_vs_gpu_overlay_panel"]