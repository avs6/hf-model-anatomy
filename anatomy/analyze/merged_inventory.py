from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

from anatomy.parse.safetensors_header import SafetensorsHeader
from anatomy.analyze.shards import layer_to_shards, _extract_layer_id  # reuse layer extraction


@dataclass
class FileInventory:
    filename: str
    tensor_count: int
    payload_bytes_from_offsets: int


def summarize_file(filename: str, header: SafetensorsHeader) -> FileInventory:
    total = 0
    for _, t in header.tensors.items():
        total += (t.data_offsets[1] - t.data_offsets[0])
    return FileInventory(
        filename=filename,
        tensor_count=len(header.tensors),
        payload_bytes_from_offsets=total,
    )


def merged_weight_map(headers: Dict[str, SafetensorsHeader]) -> Dict[str, str]:
    """
    Build a pseudo weight_map: tensor_name -> filename
    If duplicates exist (rare), the first seen wins.
    """
    out: Dict[str, str] = {}
    for fname, h in headers.items():
        for tname in h.tensors.keys():
            out.setdefault(tname, fname)
    return out


def layer_to_files(weight_map: Dict[str, str]) -> Dict[int, Dict[str, int]]:
    """
    layer_id -> { filename -> tensor_count }
    Best-effort, based on tensor name patterns.
    """
    out: Dict[int, Dict[str, int]] = {}
    for tname, fname in weight_map.items():
        layer = _extract_layer_id(tname)
        if layer is None:
            continue
        if layer not in out:
            out[layer] = {}
        out[layer][fname] = out[layer].get(fname, 0) + 1
    return out


def layer_distribution_rows_from_map(weight_map: Dict[str, str]) -> List[dict]:
    mapping = layer_to_files(weight_map)
    rows: List[dict] = []
    for layer in sorted(mapping.keys()):
        shard_counts = mapping[layer]
        shards_sorted = sorted(shard_counts.items(), key=lambda x: (-x[1], x[0]))
        shards_str = ", ".join([f"{s}({c})" for s, c in shards_sorted[:8]])
        total = sum(shard_counts.values())
        rows.append({"layer": str(layer), "tensors_total": str(total), "files": shards_str})
    return rows
