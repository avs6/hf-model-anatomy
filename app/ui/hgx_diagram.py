from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import matplotlib.pyplot as plt
import streamlit as st

from anatomy.analyze.gpu_budget import bytes_to_gib


@dataclass(frozen=True)
class GPUBox:
    label: str
    x: float
    y: float
    w: float = 1.75
    h: float = 0.95


def _draw_box(ax, box: GPUBox, title: str, lines: List[str]):
    rect = plt.Rectangle((box.x, box.y), box.w, box.h, fill=False)
    ax.add_patch(rect)
    ax.text(box.x + 0.08, box.y + box.h - 0.14, title, fontsize=10, va="top")
    yy = box.y + box.h - 0.32
    for ln in lines:
        ax.text(box.x + 0.08, yy, ln, fontsize=9, va="top")
        yy -= 0.16


def _center(box: GPUBox) -> Tuple[float, float]:
    return (box.x + box.w / 2.0, box.y + box.h / 2.0)


def _line(ax, a: GPUBox, b: GPUBox, style: str = "-", lw: float = 1.4):
    ax.plot([_center(a)[0], _center(b)[0]], [_center(a)[1], _center(b)[1]], style, linewidth=lw)


def _layout_grid(gpus: int) -> Tuple[int, int]:
    """
    Return (rows, cols) for a "board-like" layout.
    - 1..2: 1xN
    - 3..4: 2x2
    - 5..6: 2x3
    - 7..8: 2x4 (HGX-like)
    """
    if gpus <= 2:
        return 1, gpus
    if gpus <= 4:
        return 2, 2
    if gpus <= 6:
        return 2, 3
    return 2, 4


def render_physical_layout(
    *,
    gpu_profile_name: str,
    gpus: int,
    vram_bytes: int,
    reserve_bytes: int,
    weights_per_gpu: int,
    kv_per_gpu: int,
):
    """
    Auto-draws a physical schematic:
    - 2x4 board for 8 GPUs (HGX-style)
    - other counts use a compact grid
    Includes simple "NVLink-ish" lines for visual intuition.
    """

    gpus = max(1, int(gpus))
    rows, cols = _layout_grid(gpus)

    # compute geometry
    pad_x = 0.35
    pad_y = 0.35
    gap_x = 0.35
    gap_y = 0.35

    box_w = 1.75
    box_h = 0.95

    width = pad_x * 2 + cols * box_w + (cols - 1) * gap_x
    height = pad_y * 2 + rows * box_h + (rows - 1) * gap_y

    fig = plt.figure()
    ax = plt.gca()
    board_title = f"Physical layout schematic · {gpu_profile_name} · {gpus} GPU"
    if rows == 2 and cols == 4 and gpus == 8:
        board_title += " (HGX 2×4 style)"
    ax.set_title(board_title)
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")

    # build boxes (row-major), but visually top row first
    boxes: List[GPUBox] = []
    idx = 0
    for r in range(rows):
        # y from top to bottom
        y = height - pad_y - box_h - r * (box_h + gap_y)
        for c in range(cols):
            x = pad_x + c * (box_w + gap_x)
            label = f"GPU{idx}"
            boxes.append(GPUBox(label=label, x=x, y=y, w=box_w, h=box_h))
            idx += 1

    # draw "NVLink-ish" mesh for intuition
    # - connect adjacent horizontally and vertically for the active GPUs only
    # - add a few diagonals for 2xN boards
    def is_active(i: int) -> bool:
        return i < gpus

    for r in range(rows):
        for c in range(cols):
            i = r * cols + c
            if not is_active(i):
                continue
            # right neighbor
            if c + 1 < cols:
                j = r * cols + (c + 1)
                if is_active(j):
                    _line(ax, boxes[i], boxes[j], style="-", lw=1.2)
            # down neighbor
            if r + 1 < rows:
                j = (r + 1) * cols + c
                if is_active(j):
                    _line(ax, boxes[i], boxes[j], style="-", lw=1.2)

    # diagonals for 2-row boards (looks HGX-like)
    if rows == 2:
        for c in range(cols):
            top = 0 * cols + c
            bot = 1 * cols + c
            if is_active(top) and is_active(bot):
                # light dashed to indicate "cross links"
                pass

        # cross links between rows and adjacent cols
        for c in range(cols - 1):
            a = 0 * cols + c
            b = 1 * cols + (c + 1)
            if is_active(a) and is_active(b):
                _line(ax, boxes[a], boxes[b], style="--", lw=1.0)

            a2 = 0 * cols + (c + 1)
            b2 = 1 * cols + c
            if is_active(a2) and is_active(b2):
                _line(ax, boxes[a2], boxes[b2], style="--", lw=1.0)

    # values (same per GPU in our current model)
    vram_gib = bytes_to_gib(vram_bytes)
    reserve_gib = bytes_to_gib(reserve_bytes)
    weights_gib = bytes_to_gib(weights_per_gpu)
    kv_gib = bytes_to_gib(kv_per_gpu)
    used_gib = reserve_gib + weights_gib + kv_gib
    free_gib = vram_gib - used_gib

    # render boxes
    for i, b in enumerate(boxes):
        if i < gpus:
            lines = [
                f"VRAM: {vram_gib:.0f} GiB",
                f"Reserve: {reserve_gib:.2f}",
                f"Weights: {weights_gib:.2f}",
                f"KV: {kv_gib:.2f}",
                f"Free: {free_gib:.2f}",
            ]
            _draw_box(ax, b, b.label, lines)
        else:
            _draw_box(ax, b, b.label, ["N/A"])

    st.pyplot(fig, clear_figure=True)
