from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from graphviz import Digraph

from anatomy.normalize.canonical import CanonicalModelSpec


@dataclass
class DiagramOptions:
    expanded: bool = False  # if True, show Attention/MLP internals instead of just "N× Block"


def _label_kv(spec: CanonicalModelSpec) -> str:
    if spec.attention_type:
        return spec.attention_type
    return "unknown"


def build_architecture_diagram(spec: CanonicalModelSpec, opts: DiagramOptions = DiagramOptions()) -> Digraph:
    """
    Returns a Graphviz Digraph representing a canonical Transformer (best-effort).
    Avoids drawing every layer; uses 'N× Transformer Block' for readability.
    """
    g = Digraph("hf_model_anatomy", format="svg")
    g.attr(rankdir="TB", splines="ortho")

    title = f"{spec.repo_id}\\n{spec.arch_type} • {spec.family}"
    subtitle = []
    if spec.n_layers is not None:
        subtitle.append(f"layers={spec.n_layers}")
    if spec.hidden_size is not None:
        subtitle.append(f"d_model={spec.hidden_size}")
    if spec.heads_q is not None:
        subtitle.append(f"heads={spec.heads_q}")
    if spec.heads_kv is not None:
        subtitle.append(f"kv_heads={spec.heads_kv}")
    if spec.head_dim is not None:
        subtitle.append(f"head_dim={spec.head_dim}")
    if spec.mlp_dim is not None:
        subtitle.append(f"mlp={spec.mlp_dim}")

    header = title
    if subtitle:
        header += "\\n" + " • ".join(subtitle)

    g.node("hdr", label=header, shape="box", style="rounded")

    # Embeddings
    emb = "Token Embedding"
    if spec.vocab_size is not None and spec.hidden_size is not None:
        emb += f"\\n[vocab={spec.vocab_size}, dim={spec.hidden_size}]"
    g.node("emb", label=emb, shape="box", style="rounded")

    # Positional encoding
    pos = f"Positional Encoding\\n({spec.positional_type or 'unknown'})"
    g.node("pos", label=pos, shape="box", style="rounded")

    # Transformer blocks
    n = spec.n_layers if spec.n_layers is not None else "N"
    block_label = f"{n}× Transformer Block"
    if spec.attention_type:
        block_label += f"\\nAttention: {_label_kv(spec)}"
    g.node("blk", label=block_label, shape="box", style="rounded")

    # Optional expanded internals
    if opts.expanded:
        with g.subgraph(name="cluster_block") as c:
            c.attr(label="Transformer Block (conceptual)", style="rounded")
            c.node("b_norm1", label="Norm", shape="box", style="rounded")
            c.node("b_attn", label=f"Self-Attention\\n({_label_kv(spec)})", shape="box", style="rounded")
            c.node("b_res1", label="Residual Add", shape="box", style="rounded")
            c.node("b_norm2", label="Norm", shape="box", style="rounded")
            c.node("b_mlp", label="MLP / FFN", shape="box", style="rounded")
            c.node("b_res2", label="Residual Add", shape="box", style="rounded")

            c.edges([
                ("b_norm1", "b_attn"),
                ("b_attn", "b_res1"),
                ("b_res1", "b_norm2"),
                ("b_norm2", "b_mlp"),
                ("b_mlp", "b_res2"),
            ])

    # Output head
    final = "Final Norm"
    g.node("fnorm", label=final, shape="box", style="rounded")
    head = "Output Head"
    if spec.arch_type == "decoder_only":
        head += "\\n(LM Head / logits)"
    elif spec.arch_type == "encoder_only":
        head += "\\n(Task Head)"
    elif spec.arch_type == "encoder_decoder":
        head += "\\n(Decoder / LM Head)"
    g.node("head", label=head, shape="box", style="rounded")

    # Connect top-level flow
    g.edge("hdr", "emb")
    g.edge("emb", "pos")
    g.edge("pos", "blk")
    g.edge("blk", "fnorm")
    g.edge("fnorm", "head")

    return g
