from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Literal, Optional, List

from anatomy.analyze.kv_cache import estimate_kv_cache
from anatomy.normalize.canonical import CanonicalModelSpec


def gib_to_bytes(gib: float) -> int:
    return int(gib * 1024**3)


def bytes_to_gib(n: int) -> float:
    return float(n) / (1024**3)


@dataclass
class BudgetResult:
    vram_bytes: int
    usable_bytes: int
    reserve_bytes: int

    weights_bytes_total: int
    kv_bytes_total: int

    gpus: int
    tp: int
    pp: int

    weights_mode: Literal["replicated", "tp_sharded"]
    kv_mode: Literal["replicated", "tp_sharded"]

    # Per-GPU arrays (len = gpus). Idle GPUs get 0 weights/kv.
    weights_per_gpu: List[int]
    kv_per_gpu: List[int]
    stage_of_gpu: List[Optional[int]]

    # Aggregates
    total_per_gpu: List[int]
    headroom_per_gpu: List[int]
    fits_all: bool

    # Context bound under the tightest GPU headroom
    max_seq_under_budget: Optional[int]

    notes: str


def _split_even(total: int, parts: int) -> List[int]:
    if parts <= 0:
        return []
    base = total // parts
    rem = total % parts
    out = [base] * parts
    for i in range(rem):
        out[i] += 1
    return out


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
    weights_mode: Literal["replicated", "tp_sharded"] = "tp_sharded",
    kv_mode: Literal["replicated", "tp_sharded"] = "tp_sharded",
) -> BudgetResult:
    """
    PP-aware budget model (DP=1).

    Assumptions:
      - Model layers split across PP stages (~even).
      - Each stage uses TP-way tensor parallel within the stage.
      - Total required GPUs for full placement = tp * pp.
      - If gpus > tp*pp, extras are treated as idle.
      - If gpus < tp*pp, we still compute, but you'll likely be "NO FIT" / incomplete placement.

    Weights:
      - replicated: full weights on each active GPU (worst-case)
      - tp_sharded: weights split by PP then sharded by TP within each stage
        => weights_per_active_gpu ~ weights_total / (pp*tp)

    KV:
      - KV tied to layers, so it splits across PP stages:
        kv_stage ~ kv_total / pp
      - replicated: each GPU in that stage holds full stage KV (worst-case)
      - tp_sharded: shard stage KV across TP GPUs in the stage (best-case)
    """
    gpus = max(1, int(gpus))
    tp = max(1, int(tp))
    pp = max(1, int(pp))

    vram_bytes = gib_to_bytes(vram_gib)
    reserve_bytes = int(vram_bytes * reserve_pct)
    usable_bytes = max(0, vram_bytes - reserve_bytes)

    kv = estimate_kv_cache(spec, batch_size=batch_size, seq_len=seq_len, dtype=kv_dtype)
    kv_total = int(kv.bytes_total)

    # GPU -> stage mapping: first tp GPUs are stage 0, next tp GPUs stage 1, ...
    required = tp * pp
    stage_of_gpu: List[Optional[int]] = []
    for i in range(gpus):
        if i < required:
            stage_of_gpu.append(i // tp)
        else:
            stage_of_gpu.append(None)

    # Split weights across PP stages (even)
    weights_by_stage = _split_even(int(weights_bytes_total), pp) if weights_bytes_total else [0] * pp

    # Split KV across stages (even; can refine later by layer counts per stage)
    kv_by_stage = _split_even(int(kv_total), pp) if kv_total else [0] * pp

    weights_per_gpu: List[int] = [0] * gpus
    kv_per_gpu: List[int] = [0] * gpus

    for i in range(gpus):
        s = stage_of_gpu[i]
        if s is None:
            continue

        # Weights per GPU
        if weights_mode == "replicated":
            weights_per_gpu[i] = int(weights_bytes_total)
        else:
            # stage shard then TP shard
            weights_per_gpu[i] = int(ceil(weights_by_stage[s] / tp)) if weights_bytes_total else 0

        # KV per GPU
        if kv_mode == "replicated":
            kv_per_gpu[i] = int(kv_by_stage[s])
        else:
            kv_per_gpu[i] = int(ceil(kv_by_stage[s] / tp)) if kv_total else 0

    total_per_gpu = [weights_per_gpu[i] + kv_per_gpu[i] for i in range(gpus)]
    headroom_per_gpu = [usable_bytes - total_per_gpu[i] for i in range(gpus)]
    fits_all = all(h >= 0 for h in headroom_per_gpu[: min(gpus, required)])  # check active GPUs only

    notes = ""
    max_seq = None

    # Max context: limited by tightest active GPU KV headroom after weights
    if kv.bytes_per_token > 0:
        # For each active GPU, compute available bytes for KV at seq (ignoring current seq)
        # kv_budget = usable - weights_per_gpu (KV allocation depends on mode)
        active_indices = [i for i in range(gpus) if stage_of_gpu[i] is not None]
        if active_indices:
            kv_budget_min = min(usable_bytes - weights_per_gpu[i] for i in active_indices)
            if kv_budget_min <= 0:
                max_seq = 0
            else:
                # bytes_per_token is for full model. With PP+TP sharding, per-GPU bytes/token changes:
                # - PP splits layers => /pp
                # - TP sharding (best-case) => /tp
                # - replicated KV => no TP division
                per_gpu_bytes_per_token = kv.bytes_per_token

                # account PP
                per_gpu_bytes_per_token = int(ceil(per_gpu_bytes_per_token / pp)) if pp > 1 else per_gpu_bytes_per_token

                # account KV mode
                if kv_mode == "tp_sharded" and tp > 1:
                    per_gpu_bytes_per_token = int(ceil(per_gpu_bytes_per_token / tp))

                if per_gpu_bytes_per_token > 0:
                    max_seq = int(kv_budget_min // per_gpu_bytes_per_token)
                else:
                    max_seq = 0
    else:
        notes = "KV estimate not available (missing layers/heads/head_dim)."

    return BudgetResult(
        vram_bytes=vram_bytes,
        usable_bytes=usable_bytes,
        reserve_bytes=reserve_bytes,
        weights_bytes_total=int(weights_bytes_total),
        kv_bytes_total=kv_total,
        gpus=gpus,
        tp=tp,
        pp=pp,
        weights_mode=weights_mode,
        kv_mode=kv_mode,
        weights_per_gpu=weights_per_gpu,
        kv_per_gpu=kv_per_gpu,
        stage_of_gpu=stage_of_gpu,
        total_per_gpu=total_per_gpu,
        headroom_per_gpu=headroom_per_gpu,
        fits_all=fits_all,
        max_seq_under_budget=max_seq,
        notes=notes,
    )
