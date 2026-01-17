from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from anatomy.parse.index import WeightIndex


LAYER_PATTERNS = [
    # Llama/Qwen/Mistral style
    re.compile(r"(?:^|\.)(?:model\.)?layers\.(\d+)\."),
    # GPT-2 / GPT-like
    re.compile(r"(?:^|\.)(?:transformer\.)?h\.(\d+)\."),
    # T5 encoder/decoder blocks
    re.compile(r"(?:^|\.)(?:encoder|decoder)\.block\.(\d+)\."),
]


@dataclass
class ShardSummary:
    shard_file: str
    tensor_count: int


def shard_summaries(idx: WeightIndex) -> List[ShardSummary]:
    counts: Dict[str, int] = {}
    for _, shard in idx.weight_map.items():
        counts[shard] = counts.get(shard, 0) + 1
    return sorted(
        [ShardSummary(shard_file=k, tensor_count=v) for k, v in counts.items()],
        key=lambda x: (-x.tensor_count, x.shard_file),
    )


def tensor_search(idx: WeightIndex, query: str, limit: int = 200) -> List[Tuple[str, str]]:
    q = (query or "").strip().lower()
    if not q:
        return []
    hits = []
    for tname, shard in idx.weight_map.items():
        if q in tname.lower():
            hits.append((tname, shard))
            if len(hits) >= limit:
                break
    return hits


def _extract_layer_id(tensor_name: str) -> Optional[int]:
    for pat in LAYER_PATTERNS:
        m = pat.search(tensor_name)
        if m:
            try:
                return int(m.group(1))
            except Exception:
                return None
    return None


def layer_to_shards(idx: WeightIndex) -> Dict[int, Dict[str, int]]:
    """
    Returns:
      layer_id -> { shard_file -> tensor_count_in_that_layer_and_shard }
    Best-effort extraction of layer ids from tensor names.
    """
    out: Dict[int, Dict[str, int]] = {}
    for tname, shard in idx.weight_map.items():
        layer = _extract_layer_id(tname)
        if layer is None:
            continue
        if layer not in out:
            out[layer] = {}
        out[layer][shard] = out[layer].get(shard, 0) + 1
    return out


def layer_distribution_rows(idx: WeightIndex, max_layers: int = 2000) -> List[Dict[str, str]]:
    """
    Flattened rows for UI:
      layer, shards (comma list), tensors_total
    """
    mapping = layer_to_shards(idx)
    rows: List[Dict[str, str]] = []
    for layer in sorted(mapping.keys()):
        if layer > max_layers:
            break
        shard_counts = mapping[layer]
        shards_sorted = sorted(shard_counts.items(), key=lambda x: (-x[1], x[0]))
        shards_str = ", ".join([f"{s}({c})" for s, c in shards_sorted[:8]])
        total = sum(shard_counts.values())
        rows.append({"layer": str(layer), "tensors_total": str(total), "shards": shards_str})
    return rows
