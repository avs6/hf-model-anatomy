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


def _attn_type(*, heads_q: int, heads_kv: int) -> str:
    """
    Heuristic label:
      - heads_kv == heads_q  -> MHA
      - heads_kv == 1        -> MQA
      - else                 -> GQA
    """
    if heads_q <= 0 or heads_kv <= 0:
        return "unknown"
    if heads_kv == heads_q:
        return "MHA"
    if heads_kv == 1:
        return "MQA"
    return "GQA"


def estimate_kv_cache(
    spec: CanonicalModelSpec,
    batch_size: int,
    seq_len: int,
    dtype: str = "bf16",
    heads_kv_override: int | None = None,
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

    Notes:
      - heads_kv_override is a pure what-if knob for UI intuition and does NOT mutate spec.
    """
    # Defensive input normalization
    batch_size = max(1, int(batch_size))
    seq_len = max(1, int(seq_len))

    layers = _safe_int(spec.n_layers) or 0
    head_dim = _safe_int(spec.head_dim) or 0

    # Determine q heads (needed for attn type labeling + fallback)
    heads_q = _safe_int(getattr(spec, "heads_q", None)) or 0

    # Determine kv heads:
    #  - If override is provided, it wins (clamped >=1)
    #  - Else use spec.heads_kv if present, otherwise fall back to heads_q
    if heads_kv_override is not None:
        heads_kv = max(1, int(heads_kv_override))
    else:
        spec_heads_kv = _safe_int(getattr(spec, "heads_kv", None))
        heads_kv = _safe_int(spec_heads_kv) or (heads_q if heads_q else 0)

    dtype = (dtype or "bf16").lower()
    if dtype not in DTYPE_BYTES:
        dtype = "bf16"
    b = int(DTYPE_BYTES[dtype])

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

    # Add attention type + override annotation for UI clarity
    attn = _attn_type(heads_q=max(1, heads_q) if heads_q > 0 else 0, heads_kv=heads_kv)
    override_note = ""
    if heads_kv_override is not None:
        override_note = f" (heads_kv override={heads_kv_override})"

    notes = (
        f"Attention: {attn}{override_note}. "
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
