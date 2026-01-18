# anatomy/analyze/gpu_budget.py
from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import List, Literal, Optional

from anatomy.analyze.kv_cache import estimate_kv_cache
from anatomy.normalize.canonical import CanonicalModelSpec

WeightsMode = Literal["replicated", "tp_sharded"]
KVMode = Literal["replicated", "tp_sharded"]


def bytes_to_gib(n: int) -> float:
    return float(n) / (1024**3)


def gib_to_bytes(gib: float) -> int:
    return int(float(gib) * 1024**3)


def _split_even(total: int, parts: int) -> List[int]:
    if parts <= 0:
        return []
    base = total // parts
    rem = total % parts
    out = [base] * parts
    for i in range(rem):
        out[i] += 1
    return out


@dataclass(frozen=True)
class MemoryEstimate:
    """
    Single-GPU memory estimate (no PP).
    This is used for a "quick estimator" panel or sanity checks.
    """

    vram_bytes: int
    usable_bytes: int
    reserve_bytes: int
    overhead_bytes: int

    weights_bytes_total: int
    kv_bytes_total: int

    weights_mode: WeightsMode
    kv_mode: KVMode
    tp: int  # tp affects sharding assumptions even in single-gpu estimator

    weights_bytes_on_gpu: int
    kv_bytes_on_gpu: int
    total_bytes_on_gpu: int
    headroom_bytes: int
    fits: bool

    max_seq_under_budget: Optional[int]
    notes: str


@dataclass(frozen=True)
class PlacementResult:
    """
    Multi-GPU placement result for TP + PP (DP=1 assumption).
    """

    vram_bytes: int
    usable_bytes: int
    reserve_bytes: int
    overhead_bytes: int

    gpus: int
    tp: int
    pp: int
    required_gpus: int

    weights_mode: WeightsMode
    kv_mode: KVMode

    weights_bytes_total: int
    kv_bytes_total: int

    # Per-GPU arrays (len=gpus). Idle GPUs get 0.
    stage_of_gpu: List[Optional[int]]
    weights_per_gpu: List[int]
    kv_per_gpu: List[int]
    total_per_gpu: List[int]
    headroom_per_gpu: List[int]

    fits_all: bool
    max_seq_under_budget: Optional[int]
    notes: str


def estimate_single_gpu_memory(
    spec: CanonicalModelSpec,
    *,
    vram_gib: float,
    reserve_pct: float,
    overhead_gib: float,
    weights_bytes_total: int,
    batch_size: int,
    seq_len: int,
    kv_dtype: str,
    tp: int = 1,
    weights_mode: WeightsMode = "tp_sharded",
    kv_mode: KVMode = "tp_sharded",
) -> MemoryEstimate:
    """
    Single-GPU estimator (conceptual). No PP here; TP just affects "tp_sharded" math.

    - weights_mode:
        replicated -> full weights on GPU
        tp_sharded -> weights/TP

    - kv_mode:
        replicated -> full KV on GPU
        tp_sharded -> KV/TP (best-case)
    """
    tp_i = max(1, int(tp))
    vram_bytes = gib_to_bytes(vram_gib)
    reserve_bytes = int(vram_bytes * float(reserve_pct))
    overhead_bytes = gib_to_bytes(overhead_gib)
    usable_bytes = max(0, vram_bytes - reserve_bytes - overhead_bytes)

    kv = estimate_kv_cache(spec=spec, batch_size=int(batch_size), seq_len=int(seq_len), dtype=str(kv_dtype))
    kv_total = int(kv.bytes_total)

    if weights_mode == "replicated":
        w_on = int(weights_bytes_total)
    else:
        w_on = int(ceil(int(weights_bytes_total) / tp_i)) if weights_bytes_total else 0

    if kv_mode == "replicated":
        k_on = kv_total
    else:
        k_on = int(ceil(kv_total / tp_i)) if kv_total else 0

    total = w_on + k_on
    headroom = usable_bytes - total
    fits = headroom >= 0

    # max seq under budget: (usable - weights) / per_gpu_bytes_per_token
    max_seq = None
    if kv.bytes_per_token > 0:
        kv_budget = usable_bytes - w_on
        if kv_budget <= 0:
            max_seq = 0
        else:
            per_gpu_bpt = int(kv.bytes_per_token)
            if kv_mode == "tp_sharded" and tp_i > 1:
                per_gpu_bpt = int(ceil(per_gpu_bpt / tp_i))
            max_seq = int(kv_budget // max(1, per_gpu_bpt))

    notes = (
        "Single-GPU static estimate. Engines with paging (vLLM), "
        "KV quantization, activation recompute, or fused kernels may differ."
    )

    return MemoryEstimate(
        vram_bytes=vram_bytes,
        usable_bytes=usable_bytes,
        reserve_bytes=reserve_bytes,
        overhead_bytes=overhead_bytes,
        weights_bytes_total=int(weights_bytes_total),
        kv_bytes_total=kv_total,
        weights_mode=weights_mode,
        kv_mode=kv_mode,
        tp=tp_i,
        weights_bytes_on_gpu=w_on,
        kv_bytes_on_gpu=k_on,
        total_bytes_on_gpu=total,
        headroom_bytes=headroom,
        fits=fits,
        max_seq_under_budget=max_seq,
        notes=notes,
    )


def compute_budget(
    spec: CanonicalModelSpec,
    *,
    gpus: int,
    tp: int,
    pp: int,
    vram_gib: float,
    reserve_pct: float,
    overhead_gib_per_gpu: float = 0.0,
    batch_size: int,
    seq_len: int,
    kv_dtype: str,
    weights_bytes_total: int,
    weights_mode: WeightsMode = "tp_sharded",
    kv_mode: KVMode = "tp_sharded",
) -> PlacementResult:
    """
    Multi-GPU PP + TP inference memory model (DP=1).

    Key assumptions:
      - Required GPUs for full placement = tp * pp
      - Stage mapping: first tp GPUs -> stage 0, next tp -> stage 1, ...
      - PP splits layers (thus KV) roughly evenly across stages.
      - TP shards within a stage:
          - weights_mode=tp_sharded -> weights split by PP, then sharded by TP
          - kv_mode=tp_sharded -> stage KV sharded by TP (best-case)

    Overhead:
      - overhead_gib_per_gpu is subtracted from usable VRAM on each GPU (workspace, fragmentation, activations, etc.)
    """
    gpus_i = max(1, int(gpus))
    tp_i = max(1, int(tp))
    pp_i = max(1, int(pp))

    vram_bytes = gib_to_bytes(vram_gib)
    reserve_bytes = int(vram_bytes * float(reserve_pct))
    overhead_bytes = gib_to_bytes(overhead_gib_per_gpu)
    usable_bytes = max(0, vram_bytes - reserve_bytes - overhead_bytes)

    kv = estimate_kv_cache(spec=spec, batch_size=int(batch_size), seq_len=int(seq_len), dtype=str(kv_dtype))
    kv_total = int(kv.bytes_total)

    required = tp_i * pp_i

    # GPU -> stage mapping
    stage_of_gpu: List[Optional[int]] = []
    for i in range(gpus_i):
        stage_of_gpu.append(i // tp_i if i < required else None)

    # Split weights across PP stages (even)
    weights_by_stage = _split_even(int(weights_bytes_total), pp_i) if weights_bytes_total else [0] * pp_i

    # Split KV across PP stages (even)
    kv_by_stage = _split_even(int(kv_total), pp_i) if kv_total else [0] * pp_i

    weights_per_gpu: List[int] = [0] * gpus_i
    kv_per_gpu: List[int] = [0] * gpus_i

    for i in range(gpus_i):
        s = stage_of_gpu[i]
        if s is None:
            continue

        # Weights on this GPU
        if weights_mode == "replicated":
            weights_per_gpu[i] = int(weights_bytes_total)
        else:
            weights_per_gpu[i] = int(ceil(weights_by_stage[s] / tp_i)) if weights_bytes_total else 0

        # KV on this GPU
        if kv_mode == "replicated":
            kv_per_gpu[i] = int(kv_by_stage[s])
        else:
            kv_per_gpu[i] = int(ceil(kv_by_stage[s] / tp_i)) if kv_total else 0

    total_per_gpu = [weights_per_gpu[i] + kv_per_gpu[i] for i in range(gpus_i)]
    headroom_per_gpu = [usable_bytes - total_per_gpu[i] for i in range(gpus_i)]

    # Only consider active GPUs for "fits_all"
    active_indices = [i for i in range(gpus_i) if stage_of_gpu[i] is not None]
    fits_all = all(headroom_per_gpu[i] >= 0 for i in active_indices) if active_indices else False

    # Max context: tightest active GPU after weights
    max_seq = None
    if kv.bytes_per_token > 0 and active_indices:
        # min KV budget across active GPUs
        kv_budget_min = min(usable_bytes - weights_per_gpu[i] for i in active_indices)
        if kv_budget_min <= 0:
            max_seq = 0
        else:
            per_gpu_bpt = int(kv.bytes_per_token)
            # PP splits layers -> /pp
            if pp_i > 1:
                per_gpu_bpt = int(ceil(per_gpu_bpt / pp_i))
            # KV TP sharding -> /tp
            if kv_mode == "tp_sharded" and tp_i > 1:
                per_gpu_bpt = int(ceil(per_gpu_bpt / tp_i))
            max_seq = int(kv_budget_min // max(1, per_gpu_bpt))

    notes = (
        "Static estimate (DP=1). PP splits layers/KV across stages; TP shards within stage. "
        "Real runtime may differ due to paging (vLLM), KV quantization, fusion, allocator behavior, and workspace."
    )

    return PlacementResult(
        vram_bytes=vram_bytes,
        usable_bytes=usable_bytes,
        reserve_bytes=reserve_bytes,
        overhead_bytes=overhead_bytes,
        gpus=gpus_i,
        tp=tp_i,
        pp=pp_i,
        required_gpus=required,
        weights_mode=weights_mode,
        kv_mode=kv_mode,
        weights_bytes_total=int(weights_bytes_total),
        kv_bytes_total=kv_total,
        stage_of_gpu=stage_of_gpu,
        weights_per_gpu=weights_per_gpu,
        kv_per_gpu=kv_per_gpu,
        total_per_gpu=total_per_gpu,
        headroom_per_gpu=headroom_per_gpu,
        fits_all=fits_all,
        max_seq_under_budget=max_seq,
        notes=notes,
    )
