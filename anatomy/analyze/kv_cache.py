from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict

from anatomy.normalize.canonical import CanonicalModelSpec


DTYPE_BYTES: Dict[str, int] = {
    "fp16": 2,
    "bf16": 2,
    "fp32": 4,
    "int8": 1,
}


@dataclass
class KVCacheEstimate:
    batch_size: int
    seq_len: int
    dtype: str

    layers: int
    heads_kv: int
    head_dim: int

    bytes_total: int
    bytes_per_layer: int
    bytes_per_token: int  # across all layers, per batch element? (see below)
    bytes_per_token_per_layer: int

    notes: str


def _safe_int(x: Optional[int]) -> Optional[int]:
    try:
        return int(x) if x is not None else None
    except Exception:
        return None


def estimate_kv_cache(
    spec: CanonicalModelSpec,
    batch_size: int,
    seq_len: int,
    dtype: str = "bf16",
) -> KVCacheEstimate:
    """
    KV cache size estimate for decoder-only style attention caches.

    Assumptions:
      - Stores K and V for each layer.
      - Cache shape per layer (conceptual):
          K: [batch, heads_kv, seq, head_dim]
          V: [batch, heads_kv, seq, head_dim]
      - Total bytes:
          bytes = 2 (K+V) * batch * layers * heads_kv * seq * head_dim * dtype_bytes
    """
    layers = _safe_int(spec.n_layers) or 0
    head_dim = _safe_int(spec.head_dim) or 0

    # Determine kv heads:
    # - If specified, use it
    # - Else fallback to q heads (classic MHA)
    heads_q = _safe_int(spec.heads_q) or 0
    heads_kv = _safe_int(spec.heads_kv) or (heads_q if heads_q else 0)

    dtype = (dtype or "bf16").lower()
    if dtype not in DTYPE_BYTES:
        dtype = "bf16"
    b = DTYPE_BYTES[dtype]

    if layers <= 0 or head_dim <= 0 or heads_kv <= 0:
        return KVCacheEstimate(
            batch_size=batch_size,
            seq_len=seq_len,
            dtype=dtype,
            layers=layers,
            heads_kv=heads_kv,
            head_dim=head_dim,
            bytes_total=0,
            bytes_per_layer=0,
            bytes_per_token=0,
            bytes_per_token_per_layer=0,
            notes="Insufficient config to estimate KV cache (need layers, head_dim, heads).",
        )

    bytes_per_layer = 2 * batch_size * heads_kv * seq_len * head_dim * b
    bytes_total = bytes_per_layer * layers

    # "per token" here means: add one token to seq_len (delta bytes), per batch element, across all layers
    bytes_per_token_per_layer = 2 * batch_size * heads_kv * head_dim * b
    bytes_per_token = bytes_per_token_per_layer * layers

    notes = (
        "KV cache estimate assumes dense per-layer K/V storage. "
        "Paged KV caches (e.g., vLLM) change allocation behavior but not the fundamental byte math."
    )

    return KVCacheEstimate(
        batch_size=batch_size,
        seq_len=seq_len,
        dtype=dtype,
        layers=layers,
        heads_kv=heads_kv,
        head_dim=head_dim,
        bytes_total=bytes_total,
        bytes_per_layer=bytes_per_layer,
        bytes_per_token=bytes_per_token,
        bytes_per_token_per_layer=bytes_per_token_per_layer,
        notes=notes,
    )


def format_bytes(n: int) -> str:
    # Human-friendly binary units (binary multiples)
    if n is None:
        return "—"
    n = float(n)
    units = ["B", "KiB", "MiB", "GiB", "TiB", "PiB"]
    i = 0
    while n >= 1024.0 and i < len(units) - 1:
        n /= 1024.0
        i += 1
    return f"{n:.2f} {units[i]}"
