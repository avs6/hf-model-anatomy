from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict

import matplotlib.pyplot as plt
import streamlit as st

from anatomy.analyze.gpu_budget import bytes_to_gib


@dataclass(frozen=True)
class GPUBox:
    idx: int
    x: float
    y: float
    w: float
    h: float


def _center(b: GPUBox) -> Tuple[float, float]:
    return (b.x + b.w / 2.0, b.y + b.h / 2.0)


def _line(ax, a: GPUBox, b: GPUBox, style: str = "-", lw: float = 1.2):
    ax.plot([_center(a)[0], _center(b)[0]], [_center(a)[1], _center(b)[1]], style, linewidth=lw)


def _layout_grid(gpus: int) -> Tuple[int, int]:
    if gpus <= 2:
        return 1, gpus
    if gpus <= 4:
        return 2, 2
    if gpus <= 6:
        return 2, 3
    return 2, 4  # 7..8 -> HGX-ish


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
):
    gpus = max(1, int(gpus))
    rows, cols = _layout_grid(gpus)

    # geometry
    pad_x, pad_y = 0.35, 0.35
    gap_x, gap_y = 0.35, 0.35
    box_w, box_h = 1.75, 0.95

    width = pad_x * 2 + cols * box_w + (cols - 1) * gap_x
    height = pad_y * 2 + rows * box_h + (rows - 1) * gap_y

    fig = plt.figure()
    ax = plt.gca()
    ax.set_title(f"{title} · {gpu_profile_name} · {gpus} GPU")
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")

    # boxes row-major but visually top row first
    boxes: List[GPUBox] = []
    idx = 0
    for r in range(rows):
        y = height - pad_y - box_h - r * (box_h + gap_y)
        for c in range(cols):
            x = pad_x + c * (box_w + gap_x)
            boxes.append(GPUBox(idx=idx, x=x, y=y, w=box_w, h=box_h))
            idx += 1

    # NVLink-ish adjacency + cross links for 2-row boards
    def active(i: int) -> bool:
        return i < gpus and stage_of_gpu[i] is not None

    for r in range(rows):
        for c in range(cols):
            i = r * cols + c
            if not active(i):
                continue
            if c + 1 < cols:
                j = r * cols + (c + 1)
                if active(j):
                    _line(ax, boxes[i], boxes[j], "-", 1.1)
            if r + 1 < rows:
                j = (r + 1) * cols + c
                if active(j):
                    _line(ax, boxes[i], boxes[j], "-", 1.1)

    if rows == 2:
        for c in range(cols - 1):
            a = 0 * cols + c
            b = 1 * cols + (c + 1)
            if active(a) and active(b):
                _line(ax, boxes[a], boxes[b], "--", 1.0)

            a2 = 0 * cols + (c + 1)
            b2 = 1 * cols + c
            if active(a2) and active(b2):
                _line(ax, boxes[a2], boxes[b2], "--", 1.0)

    # per-GPU text
    vram_gib = bytes_to_gib(vram_bytes)
    reserve_gib = bytes_to_gib(reserve_bytes)

    for b in boxes:
        i = b.idx
        rect = plt.Rectangle((b.x, b.y), b.w, b.h, fill=False)
        ax.add_patch(rect)

        if i >= gpus:
            ax.text(b.x + 0.08, b.y + b.h - 0.15, f"GPU{i}", fontsize=10, va="top")
            ax.text(b.x + 0.08, b.y + b.h - 0.35, "N/A", fontsize=9, va="top")
            continue

        s = stage_of_gpu[i]
        ax.text(b.x + 0.08, b.y + b.h - 0.15, f"GPU{i}  (S{s if s is not None else '—'})", fontsize=10, va="top")

        if s is None:
            ax.text(b.x + 0.08, b.y + b.h - 0.35, "IDLE", fontsize=9, va="top")
            continue

        w_g = bytes_to_gib(weights_per_gpu[i])
        k_g = bytes_to_gib(kv_per_gpu[i])
        used = reserve_gib + w_g + k_g
        free = vram_gib - used

        lines = [
            f"VRAM: {vram_gib:.0f} GiB",
            f"Reserve: {reserve_gib:.2f}",
            f"Weights: {w_g:.2f}",
            f"KV: {k_g:.2f}",
            f"Free: {free:.2f}",
        ]
        yy = b.y + b.h - 0.34
        for ln in lines:
            ax.text(b.x + 0.08, yy, ln, fontsize=9, va="top")
            yy -= 0.16

    # stage boxes (PP)
    # Compute a bounding rectangle around all GPUs in each stage
    stage_to_boxes: Dict[int, List[GPUBox]] = {}
    for i in range(min(gpus, len(stage_of_gpu))):
        s = stage_of_gpu[i]
        if s is None:
            continue
        stage_to_boxes.setdefault(s, []).append(boxes[i])

    for s, bxs in stage_to_boxes.items():
        min_x = min(b.x for b in bxs) - 0.08
        min_y = min(b.y for b in bxs) - 0.08
        max_x = max(b.x + b.w for b in bxs) + 0.08
        max_y = max(b.y + b.h for b in bxs) + 0.08
        stage_rect = plt.Rectangle((min_x, min_y), max_x - min_x, max_y - min_y, fill=False, linestyle=":")
        ax.add_patch(stage_rect)
        ax.text(min_x + 0.06, max_y - 0.06, f"Stage S{s}", fontsize=10, va="top")

    st.pyplot(fig, clear_figure=True)
