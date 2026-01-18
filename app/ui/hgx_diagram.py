# app/ui/hgx_diagram.py
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import streamlit as st


# ---------------------------
# Simple “HGX-style” topology
# ---------------------------
# - 8 GPU → 2×4 grid
# - NVLink schematic (row + column + cross links)
# - Portable rendering (Markdown Mermaid)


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
    pairs = []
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


# ---------- GPU card HTML ----------

def _gpu_card_html(box: GpuBox, vram_gib: float) -> str:
    stage_txt = f"S{box.stage}" if box.stage is not None else "IDLE"
    border = "2px solid #16a34a" if box.active else "1px solid #374151"
    bg = "#0b1220" if box.active else "#0b0f19"

    return f"""
    <div style="
        border:{border};
        border-radius:14px;
        padding:10px 12px;
        background:{bg};
        min-width:170px;
        font-family: ui-sans-serif, system-ui, -apple-system;
    ">
      <div style="font-weight:700; margin-bottom:6px;">
        GPU{box.idx} · {stage_txt}
      </div>
      <div style="opacity:.85; font-size:12px; margin-bottom:6px;">
        VRAM: {vram_gib:.0f} GiB
      </div>
      <div style="font-size:12px; line-height:1.45;">
        <div><b>Reserve</b>: {box.reserve}</div>
        <div><b>Weights</b>: {box.weights}</div>
        <div><b>KV</b>: {box.kv}</div>
        <div><b>Total</b>: {box.total}</div>
        <div><b>Headroom</b>: {box.headroom}</div>
      </div>
    </div>
    """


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
    g = max(1, int(gpus))
    vram_gib = float(vram_bytes) / (1024**3)

    st.markdown(f"**{title}**")
    st.caption(f"Topology: {gpu_profile_name} · GPUs={g}")

    # IMPORTANT: unique key to avoid collisions if this is rendered in >1 panel/tab
    nv_key = f"show_nvlink_schematic::{gpu_profile_name}::{g}::{title}"

    show_nvlink = st.checkbox(
        "Show NVLink connections (schematic)",
        value=True,
        key=nv_key,
    )

    # ---- Mermaid topology (portable) ----
    st.markdown("##### NVLink / fabric (schematic)")
    diagram = _render_topology_mermaid(g, bool(show_nvlink))
    st.markdown(f"```mermaid\n{diagram}\n```")

    # ---- GPU cards ----
    st.markdown("##### GPUs (physical placement schematic)")

    def _smart(b: int) -> str:
        gib = float(b) / (1024**3)
        if gib < 0.01:
            return f"{int(b)} B"
        return f"{gib:.2f} GiB"

    # Safely read arrays even if callers pass shorter lists
    def _get_stage(i: int) -> Optional[int]:
        return stage_of_gpu[i] if i < len(stage_of_gpu) else None

    def _get_w(i: int) -> int:
        return int(weights_per_gpu[i]) if i < len(weights_per_gpu) else 0

    def _get_k(i: int) -> int:
        return int(kv_per_gpu[i]) if i < len(kv_per_gpu) else 0

    boxes: List[GpuBox] = []
    for i in range(g):
        stage = _get_stage(i)
        active = stage is not None
        w = _get_w(i)
        k = _get_k(i)
        tot = int(reserve_bytes) + int(w) + int(k)
        head = int(vram_bytes) - tot if active else 0

        boxes.append(
            GpuBox(
                idx=i,
                stage=stage,
                reserve=_smart(int(reserve_bytes)),
                weights=_smart(w),
                kv=_smart(k),
                total=_smart(tot),
                headroom=_smart(head) if active else "—",
                active=active,
            )
        )

    # ---------------- Layout (exact shapes for 1/2/4/8/16) ----------------
    if g == 1:
        rows = [[0]]
    elif g == 2:
        rows = [[0, 1]]
    elif g == 4:
        rows = [[0, 1], [2, 3]]
    elif g == 8:
        rows = [[0, 1, 2, 3], [4, 5, 6, 7]]
    elif g == 16:
        rows = [
            [0, 1, 2, 3],
            [4, 5, 6, 7],
            [8, 9, 10, 11],
            [12, 13, 14, 15],
        ]
    else:
        # fallback
        rows = [list(range(g))]

    for r in rows:
        if not r:
            continue
        cols = st.columns(len(r))
        for j, gpu_idx in enumerate(r):
            with cols[j]:
                st.markdown(
                    _gpu_card_html(boxes[gpu_idx], vram_gib),
                    unsafe_allow_html=True,
                )
