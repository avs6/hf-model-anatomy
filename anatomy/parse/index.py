from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Any, Union


@dataclass
class WeightIndex:
    filename: str
    weight_map: Dict[str, str]          # tensor_name -> shard_filename
    metadata: Dict[str, Any]            # may include total_size, etc.


def load_weight_index(path: Union[str, Path]) -> WeightIndex:
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    weight_map = data.get("weight_map") or {}
    metadata = data.get("metadata") or {}
    return WeightIndex(filename=path.name, weight_map=weight_map, metadata=metadata)
