# app/ui/hgx_diagram.py
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import streamlit as st


# ---------------------------------------
# HGX-style schematic layout (portable)
# ---------------------------------------
# Goals:
# - No st.mermaid (not available in many Streamlit versions)
# - Stable layout for GPU counts: 1,2,4,8,16 (and fallback)
# - Avoid UI collisions / overwritten text
# - Keep rendering lightweight: HTML cards + optional Mermaid code block


@dataclass(frozen=True)
class GpuBox:
    idx: int
    stage: Optional[int]
    reserve: str
    weights: str
    kv: str
    total: str
    headroom: str
    active: bool


# ---------- NVLink topology helpers ----------

def _nvlink_pairs_8() -> List[tuple[int, int]]:
    """
    Schematic mesh for 8 GPUs (2x4):
      row: 0-1-2-3 and 4-5-6-7
      col: 0-4, 1-5, 2-6, 3-7
      extra diagonals for "mesh feel"
    """
    pairs: List[tuple[int, int]] = []
    row0 = [0, 1, 2, 3]
    row1 = [4, 5, 6, 7]

    for r in (row0, row1):
        pairs += [(r[i], r[i + 1]) for i in range(len(r) - 1)]

    pairs += [(0, 4), (1, 5), (2, 6), (3, 7)]
    pairs += [(1, 4), (2, 7)]
    return pairs


def _nvlink_pairs_linear(n: int) -> List[tuple[int, int]]:
    return [(i, i + 1) for i in range(max(0, n - 1))]


def _render_topology_mermaid(gpus: int, show_nvlink: bool) -> str:
    lines = ["flowchart LR"]
    for i in range(gpus):
        lines.append(f'  G{i}["GPU{i}"]')

    if not show_nvlink:
        return "\n".join(lines)

    pairs = _nvlink_pairs_8() if gpus == 8 else _nvlink_pairs_linear(gpus)
    for a, b in pairs:
        if a < gpus and b < gpus:
            lines.append(f"  G{a} ---|NVLink| G{b}")

    return "\n".join(lines)


# ---------- Formatting helpers ----------

def _bytes_to_human_gib(b: int) -> str:
    gib = b / (1024**3)
    if abs(gib) < 0.01:
        return f"{b} B"
    return f"{gib:.2f} GiB"


def _gpu_card_html(box: GpuBox, vram_gib: float) -> str:
    stage_txt = f"S{box.stage}" if box.stage is not None else "IDLE"
    border = "2px solid #22c55e" if box.active else "1px solid rgba(148,163,184,.45)"
    bg = "rgba(15,23,42,.85)" if box.active else "rgba(2,6,23,.65)"

    # Slightly larger min-width helps avoid text wrapping overlap on narrow layouts
    return f"""
    <div style="
        border:{border};
        border-radius:16px;
        padding:10px 12px;
        background:{bg};
        min-width:200px;
        font-family: ui-sans-serif, system-ui, -apple-system;
    ">
      <div style="display:flex; justify-content:space-between; align-items:baseline;">
        <div style="font-weight:800;">GPU{box.idx}</div>
        <div style="opacity:.9; font-size:12px;">{stage_txt}</div>
      </div>

      <div style="opacity:.8; font-size:12px; margin:6px 0 8px 0;">
        VRAM: {vram_gib:.0f} GiB
      </div>

      <div style="font-size:12px; line-height:1.55;">
        <div><span style="opacity:.85;"><b>Reserve</b>:</span> {box.reserve}</div>
        <div><span style="opacity:.85;"><b>Weights</b>:</span> {box.weights}</div>
        <div><span style="opacity:.85;"><b>KV</b>:</span> {box.kv}</div>
        <div><span style="opacity:.85;"><b>Total</b>:</span> {box.total}</div>
        <div><span style="opacity:.85;"><b>Headroom</b>:</span> {box.headroom}</div>
      </div>
    </div>
    """


def _rows_for_gpu_count(g: int) -> List[List[int]]:
    """
    Explicit layouts (as requested):
      1  -> [0]
      2  -> [0,1]
      4  -> [0,1] / [2,3]
      8  -> [0..3] / [4..7]
      16 -> 4 rows of 4
    Fallback: 1 row of up to 4 per row.
    """
    if g <= 0:
        return []

    if g == 1:
        return [[0]]
    if g == 2:
        return [[0, 1]]
    if g == 4:
        return [[0, 1], [2, 3]]
    if g == 8:
        return [[0, 1, 2, 3], [4, 5, 6, 7]]
    if g == 16:
        return [
            [0, 1, 2, 3],
            [4, 5, 6, 7],
            [8, 9, 10, 11],
            [12, 13, 14, 15],
        ]

    per_row = 4 if g >= 4 else g
    return [list(range(r, min(r + per_row, g))) for r in range(0, g, per_row)]


def _safe_cols(n: int) -> Sequence:
    """
    streamlit.columns(1) works, but we still guard just in case.
    """
    n = max(1, int(n))
    return st.columns(n)


# ---------- Main renderer ----------

def render_physical_layout(
    *,
    title: str,
    gpu_profile_name: str,
    gpus: int,
    vram_bytes: int,
    stage_of_gpu: List[Optional[int]],
    reserve_bytes: int,
    weights_per_gpu: List[int],
    kv_per_gpu: List[int],
) -> None:
    g = int(max(1, gpus))
    vram_gib = float(vram_bytes) / (1024**3)

    st.markdown(f"**{title}**")
    st.caption(f"Topology: {gpu_profile_name} · GPUs={g}")

    show_nvlink = st.checkbox(
        "Show NVLink connections (schematic)",
        value=True,
        key="show_nvlink_schematic",
    )

    # Mermaid diagram as code block (portable)
    with st.expander("NVLink / fabric diagram (Mermaid code)", expanded=False):
        diagram = _render_topology_mermaid(g, bool(show_nvlink))
        st.markdown(f"```mermaid\n{diagram}\n```")

    # ---- Build GPU box payloads (no overlap; one card per GPU) ----
    boxes: List[GpuBox] = []
    for i in range(g):
        stage = stage_of_gpu[i] if i < len(stage_of_gpu) else None
        active = stage is not None

        w = int(weights_per_gpu[i]) if i < len(weights_per_gpu) else 0
        k = int(kv_per_gpu[i]) if i < len(kv_per_gpu) else 0

        total = int(reserve_bytes) + w + k
        head = int(vram_bytes) - total if active else 0

        boxes.append(
            GpuBox(
                idx=i,
                stage=stage,
                reserve=_bytes_to_human_gib(int(reserve_bytes)),
                weights=_bytes_to_human_gib(w),
                kv=_bytes_to_human_gib(k),
                total=_bytes_to_human_gib(total),
                headroom=_bytes_to_human_gib(head) if active else "—",
                active=active,
            )
        )

    st.markdown("##### GPUs (physical placement schematic)")
    rows = _rows_for_gpu_count(g)

    for r in rows:
        cols = _safe_cols(len(r))
        for j, gpu_idx in enumerate(r):
            with cols[j]:
                st.markdown(_gpu_card_html(boxes[gpu_idx], vram_gib), unsafe_allow_html=True)
