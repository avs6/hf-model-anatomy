from __future__ import annotations

from typing import Dict, List, Any

import pandas as pd
import streamlit as st

from anatomy.normalize.canonical import CanonicalModelSpec


def show_table(rows, *, caption: str | None = None):
    """Arrow-safe table display for small list-of-dict tables."""
    if caption:
        st.caption(caption)
    if rows is None:
        st.write("—")
        return
    df = pd.DataFrame(rows)
    # Cast to string to avoid Arrow issues with mixed types/dicts/lists
    df = df.astype(str)
    st.dataframe(df, width="stretch", hide_index=True)


def spec_to_rows(spec: CanonicalModelSpec) -> List[Dict[str, Any]]:
    def fmt(x):
        return "—" if x is None else x

    return [
        {"field": "repo_id", "value": spec.repo_id},
        {"field": "revision", "value": spec.revision},
        {"field": "arch_type", "value": fmt(spec.arch_type)},
        {"field": "family", "value": fmt(spec.family)},
        {"field": "n_layers", "value": fmt(spec.n_layers)},
        {"field": "hidden_size", "value": fmt(spec.hidden_size)},
        {"field": "heads_q", "value": fmt(spec.heads_q)},
        {"field": "heads_kv", "value": fmt(spec.heads_kv)},
        {"field": "head_dim", "value": fmt(spec.head_dim)},
        {"field": "mlp_dim", "value": fmt(spec.mlp_dim)},
        {"field": "activation", "value": fmt(spec.activation)},
        {"field": "norm_type", "value": fmt(spec.norm_type)},
        {"field": "vocab_size", "value": fmt(spec.vocab_size)},
        {"field": "max_context", "value": fmt(spec.max_context)},
        {"field": "positional_type", "value": fmt(spec.positional_type)},
        {"field": "attention_type", "value": fmt(spec.attention_type)},
        {"field": "torch_dtype", "value": fmt(spec.torch_dtype)},
    ]
