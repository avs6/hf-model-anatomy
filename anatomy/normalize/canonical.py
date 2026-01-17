from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class CanonicalModelSpec:
    repo_id: str
    revision: str

    # High-level classification
    arch_type: str  # decoder_only | encoder_only | encoder_decoder | unknown
    family: Optional[str] = None  # llama | mistral | qwen | t5 | bert | gpt2 | unknown

    # Core transformer dimensions
    n_layers: Optional[int] = None
    hidden_size: Optional[int] = None
    heads_q: Optional[int] = None
    heads_kv: Optional[int] = None
    head_dim: Optional[int] = None
    mlp_dim: Optional[int] = None

    # Other config
    activation: Optional[str] = None
    norm_type: Optional[str] = None
    vocab_size: Optional[int] = None
    max_context: Optional[int] = None
    positional_type: Optional[str] = None  # rope | absolute | alibi | unknown
    torch_dtype: Optional[str] = None

    # Attention classification
    attention_type: Optional[str] = None  # MHA | GQA | MQA | unknown

    # Files & notes
    files_present: Dict[str, bool] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    # Keep a small subset of raw config keys for debugging
    raw_hints: Dict[str, Any] = field(default_factory=dict)
