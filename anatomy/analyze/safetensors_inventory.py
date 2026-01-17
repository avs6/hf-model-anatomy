from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from anatomy.parse.safetensors_header import SafetensorsHeader


DTYPE_BYTES = {
    "F16": 2,
    "BF16": 2,
    "F32": 4,
    "F64": 8,
    "I8": 1,
    "U8": 1,
    "I16": 2,
    "I32": 4,
    "I64": 8,
}


@dataclass
class TensorRow:
    tensor: str
    dtype: str
    shape: str
    n_elems: int
    approx_bytes: int


def _numel(shape: List[int]) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


def header_to_rows(h: SafetensorsHeader, limit: int = 500) -> List[dict]:
    rows = []
    for name, t in h.tensors.items():
        n = _numel(t.shape)
        bpe = DTYPE_BYTES.get(t.dtype.upper(), 0)
        approx = n * bpe if bpe else (t.data_offsets[1] - t.data_offsets[0])
        rows.append({
            "tensor": name,
            "dtype": t.dtype,
            "shape": str(t.shape),
            "n_elems": n,
            "approx_bytes": approx,
        })
        if len(rows) >= limit:
            break

    rows.sort(key=lambda r: r["approx_bytes"], reverse=True)
    return rows


def summarize(h: SafetensorsHeader) -> dict:
    total = 0
    for _, t in h.tensors.items():
        total += (t.data_offsets[1] - t.data_offsets[0])
    return {
        "tensor_count": len(h.tensors),
        "payload_bytes_from_offsets": total,
        "metadata_keys": list(h.metadata.keys())[:20],
    }
