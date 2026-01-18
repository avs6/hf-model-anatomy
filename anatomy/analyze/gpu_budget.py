# anatomy/analyze/gpu_budget.py
from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import List, Optional, Literal

from anatomy.analyze.kv_cache import estimate_kv_cache
from anatomy.normalize.canonical import CanonicalModelSpec


# ----------------------------
# Helpers
# ----------------------------

def gib_to_bytes(gib: float) -> int:
    return int(gib * 1024**3)


def bytes_to_gib(n: int) -> float:
    return n / (1024**3)


# ----------------------------
# Single-GPU estimate
# ----------------------------

@dataclass(frozen=True)
class MemoryEstimate:
    vram_bytes: int
    reserve_bytes: int
    overhead_bytes: int
    usable_bytes: int

    weights_bytes: int
    kv_bytes: int

    total_bytes: int
    headroom_bytes: int
    fits: bool

    max_seq_under_budget: Optional[int]
    notes: str


def estimate_single_gpu_memory(
    spec: CanonicalModelSpec,
    *,
    vram_gib: float,
    reserve_pct: float,
    overhead_gib: float,
    batch_size: int,
    seq_len: int,
    kv_dtype: str,
    weights_bytes_total: int,
    kv_mode: Literal["replicated", "tp_sharded"] = "replicated",
    tp: int = 1,
) -> MemoryEstimate:
    """
    Single-GPU static memory estimate.
    Used for:
      - quick sanity checks
      - standalone “single GPU” panel
      - internal validation
    """

    vram_bytes = gib_to_bytes(vram_gib)
    reserve_bytes = int(vram_bytes * reserve_pct)
    overhead_bytes = gib_to_bytes(overhead_gib)
    usable_bytes = max(0, vram_bytes - reserve_bytes - overhead_bytes)

    # Weights
    if kv_mode == "tp_sharded" and tp > 1:
        weights_bytes = weights_bytes_total // tp
    else:
        weights_bytes = weights_bytes_total

    # KV
    kv_est = estimate_kv_cache(
        spec=spec,
        batch_size=batch_size,
        seq_len=seq_len,
        dtype=kv_dtype,
    )
    kv_total = kv_est.bytes_total

    if kv_mode == "tp_sharded" and tp > 1:
        kv_bytes = kv_total // tp
    else:
        kv_bytes = kv_total

    total = weights_bytes + kv_bytes
    headroom = usable_bytes - total
    fits = headroom >= 0

    # Max-seq heuristic
    max_seq = None
    if kv_est.bytes_per_token > 0:
        max_seq = int(seq_len + max(0, headroom) // kv_est.bytes_per_token)

    return MemoryEstimate(
        vram_bytes=vram_bytes,
        reserve_bytes=reserve_bytes,
        overhead_bytes=overhead_bytes,
        usable_bytes=usable_bytes,
        weights_bytes=weights_bytes,
        kv_bytes=kv_bytes,
        total_bytes=total,
        headroom_bytes=headroom,
        fits=fits,
        max_seq_under_budget=max_seq,
        notes="Static single-GPU estimate. Engines may page/recompute KV.",
    )


# ----------------------------
# Multi-GPU placement result
# ----------------------------

@dataclass(frozen=True)
class PlacementResult:
    gpus: int
    tp: int
    pp: int

    vram_bytes: int
    usable_bytes: int
    reserve_bytes: int
    overhead_bytes: int

    weights_bytes_total: int
    kv_bytes_total: int

    weights_mode: Literal["replicated", "tp_sharded"]
    kv_mode: Literal["replicated", "tp_sharded"]

    stage_of_gpu: List[Optional[int]]
    weights_per_gpu: List[int]
    kv_per_gpu: List[int]

    total_per_gpu: List[int]
    headroom_per_gpu: List[int]

    fits_all: bool
    max_seq_under_budget: Optional[int]
    notes: str


# ----------------------------
# Core PP + TP computation
# ----------------------------

def compute_placement(
    spec: CanonicalModelSpec,
    *,
    gpus: int,
    tp: int,
    pp: int,
    vram_gib: float,
    reserve_pct: float,
    overhead_gib_per_gpu: float,
    batch_size: int,
    seq_len: int,
    kv_dtype: str,
    weights_bytes_total: int,
    weights_mode: Literal["replicated", "tp_sharded"],
    kv_mode: Literal["replicated", "tp_sharded"],
) -> PlacementResult:
    """
    PP + TP aware static placement model.
    Keeps:
      - HGX layouts
      - per-GPU arrays
      - headroom + max context logic
    """

    gpus = max(1, int(gpus))
    tp = max(1, int(tp))
    pp = max(1, int(pp))

    vram_bytes = gib_to_bytes(vram_gib)
    reserve_bytes = int(vram_bytes * reserve_pct)
    overhead_bytes = gib_to_bytes(overhead_gib_per_gpu)
    usable_bytes = max(0, vram_bytes - reserve_bytes - overhead_bytes)

    # ---- KV estimate (full model)
    kv_est = estimate_kv_cache(
        spec=spec,
        batch_size=batch_size,
        seq_len=seq_len,
        dtype=kv_dtype,
    )
    kv_total = int(kv_est.bytes_total)

    # ---- GPU → PP stage mapping
    required = tp * pp
    stage_of_gpu: List[Optional[int]] = []
    for i in range(gpus):
        if i < required:
            stage_of_gpu.append(i // tp)
        else:
            stage_of_gpu.append(None)

    # ---- Split weights across PP
    weights_by_stage = [0] * pp
    if weights_bytes_total > 0:
        base = weights_bytes_total // pp
        rem = weights_bytes_total % pp
        for s in range(pp):
            weights_by_stage[s] = base + (1 if s < rem else 0)

    # ---- Split KV across PP (layer-even)
    kv_by_stage = [0] * pp
    if kv_total > 0:
        base = kv_total // pp
        rem = kv_total % pp
        for s in range(pp):
            kv_by_stage[s] = base + (1 if s < rem else 0)

    weights_per_gpu = [0] * gpus
    kv_per_gpu = [0] * gpus

    for i in range(gpus):
        s = stage_of_gpu[i]
        if s is None:
            continue

        # Weights
        if weights_mode == "replicated":
            weights_per_gpu[i] = weights_bytes_total
        else:
            weights_per_gpu[i] = int(ceil(weights_by_stage[s] / tp))

        # KV
        if kv_mode == "replicated":
            kv_per_gpu[i] = kv_by_stage[s]
        else:
            kv_per_gpu[i] = int(ceil(kv_by_stage[s] / tp))

    total_per_gpu = [
        reserve_bytes + overhead_bytes + weights_per_gpu[i] + kv_per_gpu[i]
        if stage_of_gpu[i] is not None
        else 0
        for i in range(gpus)
    ]

    headroom_per_gpu = [
        vram_bytes - total_per_gpu[i] if stage_of_gpu[i] is not None else 0
        for i in range(gpus)
    ]

    fits_all = all(
        headroom_per_gpu[i] >= 0
        for i in range(min(gpus, required))
    )

    # ---- Max context heuristic
    max_seq = None
    if kv_est.bytes_per_token > 0:
        active = [i for i in range(gpus) if stage_of_gpu[i] is not None]
        if active:
            kv_budget_min = min(
                usable_bytes - weights_per_gpu[i]
                for i in active
            )
            if kv_budget_min > 0:
                per_gpu_bpt = kv_est.bytes_per_token
                per_gpu_bpt = int(ceil(per_gpu_bpt / pp))
                if kv_mode == "tp_sharded" and tp > 1:
                    per_gpu_bpt = int(ceil(per_gpu_bpt / tp))
                if per_gpu_bpt > 0:
                    max_seq = kv_budget_min // per_gpu_bpt

    return PlacementResult(
        gpus=gpus,
        tp=tp,
        pp=pp,
        vram_bytes=vram_bytes,
        usable_bytes=usable_bytes,
        reserve_bytes=reserve_bytes,
        overhead_bytes=overhead_bytes,
        weights_bytes_total=weights_bytes_total,
        kv_bytes_total=kv_total,
        weights_mode=weights_mode,
        kv_mode=kv_mode,
        stage_of_gpu=stage_of_gpu,
        weights_per_gpu=weights_per_gpu,
        kv_per_gpu=kv_per_gpu,
        total_per_gpu=total_per_gpu,
        headroom_per_gpu=headroom_per_gpu,
        fits_all=fits_all,
        max_seq_under_budget=max_seq,
        notes="Static PP+TP estimate. Real runtimes may page, recompute, or fuse.",
    )


# ----------------------------
# Backward-compatible wrapper
# ----------------------------

def compute_budget(
    spec: CanonicalModelSpec,
    *,
    gpus: int,
    tp: int,
    pp: int,
    vram_gib: float,
    reserve_pct: float,
    batch_size: int,
    seq_len: int,
    kv_dtype: str,
    weights_bytes_total: int,
    weights_mode: Literal["replicated", "tp_sharded"],
    kv_mode: Literal["replicated", "tp_sharded"],
    overhead_gib_per_gpu: float = 0.0,
):
    """
    Compatibility wrapper used by existing UI code.
    Returns PlacementResult (same fields UI expects).
    """

    return compute_placement(
        spec=spec,
        gpus=gpus,
        tp=tp,
        pp=pp,
        vram_gib=vram_gib,
        reserve_pct=reserve_pct,
        overhead_gib_per_gpu=overhead_gib_per_gpu,
        batch_size=batch_size,
        seq_len=seq_len,
        kv_dtype=kv_dtype,
        weights_bytes_total=weights_bytes_total,
        weights_mode=weights_mode,
        kv_mode=kv_mode,
    )
