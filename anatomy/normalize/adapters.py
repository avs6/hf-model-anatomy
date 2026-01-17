from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from .canonical import CanonicalModelSpec


def _get_first(cfg: Dict[str, Any], keys: list[str]) -> Optional[Any]:
    for k in keys:
        if k in cfg and cfg.get(k) is not None:
            return cfg.get(k)
    return None


def _infer_arch_type(cfg: Dict[str, Any]) -> str:
    # Most reliable: is_encoder_decoder flag
    if cfg.get("is_encoder_decoder") is True:
        return "encoder_decoder"

    archs = cfg.get("architectures") or []
    if isinstance(archs, str):
        archs = [archs]

    # Heuristics based on architecture class names
    arch_text = " ".join(archs).lower()
    if "causallm" in arch_text or "forcausallm" in arch_text:
        return "decoder_only"
    if "maskedlm" in arch_text or "formaskedlm" in arch_text:
        return "encoder_only"
    if "seq2seq" in arch_text or "conditionalgeneration" in arch_text:
        return "encoder_decoder"

    # Some models use explicit is_decoder flag
    if cfg.get("is_decoder") is True:
        return "decoder_only"
    if cfg.get("is_decoder") is False and cfg.get("add_cross_attention") is False:
        # best-effort for encoder-only
        return "encoder_only"

    return "unknown"


def _infer_family(cfg: Dict[str, Any]) -> str:
    mt = (cfg.get("model_type") or "").lower()

    # Common model_type strings
    if mt in {"llama"}:
        return "llama"
    if mt in {"mistral"}:
        return "mistral"
    if mt in {"qwen2", "qwen2_moe", "qwen"}:
        return "qwen"
    if mt in {"t5", "mt5", "flan-t5"}:
        return "t5"
    if mt in {"bert", "roberta", "deberta", "deberta-v2"}:
        return "bert"
    if mt in {"gpt2"}:
        return "gpt2"
    if mt in {"gpt_neox"}:
        return "gpt_neox"
    if mt in {"bloom"}:
        return "bloom"
    if mt in {"falcon"}:
        return "falcon"

    # fallback
    return mt if mt else "unknown"


def _infer_attention_type(heads_q: Optional[int], heads_kv: Optional[int]) -> str:
    if heads_q is None:
        return "unknown"
    if heads_kv is None:
        return "MHA"  # assume classic MHA if kv heads not provided
    if heads_kv == heads_q:
        return "MHA"
    if heads_kv == 1:
        return "MQA"
    if 1 < heads_kv < heads_q:
        return "GQA"
    return "unknown"


def normalize_config(
    repo_id: str,
    revision: str,
    cfg: Dict[str, Any],
    files_present: Dict[str, bool],
) -> CanonicalModelSpec:
    spec = CanonicalModelSpec(
        repo_id=repo_id,
        revision=revision,
        arch_type=_infer_arch_type(cfg),
        family=_infer_family(cfg),
        files_present=files_present or {},
    )

    # Common dimension keys across families
    spec.n_layers = _get_first(cfg, ["num_hidden_layers", "n_layer", "num_layers", "n_layers"])
    spec.hidden_size = _get_first(cfg, ["hidden_size", "n_embd", "d_model", "dim"])
    spec.heads_q = _get_first(cfg, ["num_attention_heads", "n_head", "num_heads", "n_heads"])
    spec.heads_kv = _get_first(cfg, ["num_key_value_heads", "num_kv_heads", "n_kv_head", "n_head_kv"])
    spec.mlp_dim = _get_first(cfg, ["intermediate_size", "n_inner", "ffn_dim", "d_ff"])

    # dtype hint
    td = cfg.get("torch_dtype")
    if isinstance(td, str):
        spec.torch_dtype = td

    # Activation / norm types if present
    spec.activation = _get_first(cfg, ["hidden_act", "activation_function"])
    # Norm type is often not explicit; keep as hint if present
    spec.norm_type = _get_first(cfg, ["norm_type", "layer_norm_type", "normalization_type"])

    # Vocab/context
    spec.vocab_size = _get_first(cfg, ["vocab_size"])
    spec.max_context = _get_first(cfg, ["max_position_embeddings", "n_positions", "seq_length", "max_seq_len"])

    # Positional encoding (best-effort)
    if "rope_theta" in cfg or "rope_scaling" in cfg or (cfg.get("position_embedding_type") == "rope"):
        spec.positional_type = "rope"
    else:
        pet = cfg.get("position_embedding_type")
        if isinstance(pet, str):
            spec.positional_type = pet
        else:
            spec.positional_type = "unknown"

    # head_dim inference
    if spec.hidden_size and spec.heads_q:
        if spec.hidden_size % spec.heads_q != 0:
            spec.warnings.append(
                f"hidden_size ({spec.hidden_size}) is not divisible by num_attention_heads ({spec.heads_q}); "
                "head_dim is non-integer."
            )
        else:
            spec.head_dim = spec.hidden_size // spec.heads_q

    # Attention type
    spec.attention_type = _infer_attention_type(spec.heads_q, spec.heads_kv)

    # Helpful raw hints for debugging
    spec.raw_hints = {
        "model_type": cfg.get("model_type"),
        "architectures": cfg.get("architectures"),
        "rope_scaling": cfg.get("rope_scaling"),
        "bos_token_id": cfg.get("bos_token_id"),
        "eos_token_id": cfg.get("eos_token_id"),
    }

    return spec
