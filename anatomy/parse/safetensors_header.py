from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, Any, Tuple


@dataclass
class TensorInfo:
    dtype: str
    shape: list[int]
    data_offsets: Tuple[int, int]


@dataclass
class SafetensorsHeader:
    tensors: Dict[str, TensorInfo]
    metadata: Dict[str, Any]


def parse_safetensors_header(blob: bytes) -> SafetensorsHeader:
    """
    blob is the full header region: first 8 bytes length + header JSON bytes.
    """
    if len(blob) < 8:
        raise ValueError("Header blob too small")

    header_len = int.from_bytes(blob[0:8], byteorder="little", signed=False)
    expected = 8 + header_len
    if len(blob) < expected:
        raise ValueError(f"Incomplete header: expected {expected} bytes, got {len(blob)}")

    header_json = blob[8:8 + header_len]
    obj = json.loads(header_json.decode("utf-8"))

    meta = obj.get("__metadata__", {}) if isinstance(obj, dict) else {}
    tensors: Dict[str, TensorInfo] = {}

    for name, info in obj.items():
        if name == "__metadata__":
            continue
        if not isinstance(info, dict):
            continue
        dtype = info.get("dtype")
        shape = info.get("shape")
        offs = info.get("data_offsets")
        if dtype is None or shape is None or offs is None:
            continue
        tensors[name] = TensorInfo(dtype=str(dtype), shape=list(shape), data_offsets=(int(offs[0]), int(offs[1])))

    return SafetensorsHeader(tensors=tensors, metadata=meta)
