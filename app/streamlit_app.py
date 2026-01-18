# app/streamlit_app.py
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

import streamlit as st

# Ensure repo root is on PYTHONPATH
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

st.set_page_config(page_title="hf-model-anatomy", layout="wide")

st.markdown(
    """
    <style>
    /* -----------------------------
       App title (h1) size control
       ----------------------------- */
    h1 {
        font-size: 1.9rem !important;
        margin-bottom: 0.25rem !important;
    }

    /* Optional: subtitle spacing */
    div[data-testid="stCaption"] {
        margin-top: -0.25rem;
        margin-bottom: 0.75rem;
    }

    /* -----------------------------
       Tabs: bigger + more readable
       ----------------------------- */
    button[data-baseweb="tab"] {
        font-size: 1.05rem !important;
        padding: 0.6rem 1.1rem !important;
        min-height: 3rem !important;
    }

    /* Active tab emphasis */
    button[data-baseweb="tab"][aria-selected="true"] {
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


try:
    # ✅ Correct import: parse_model_input lives in anatomy.hf.repo (NOT anatomy.hf.fetch)
    from anatomy.hf.repo import parse_model_input
    from anatomy.parse.config import load_json

    from app.ui.tables import spec_to_rows, show_table
    from app.ui.charts import kv_cache_panel
    from app.ui.kv_plots import kv_cache_plots_panel  # plots panel
    from app.ui.attention_math import render_attention_math_panel
    from app.ui.shards_ui import render_shards_panel
    from app.ui.gpu_layout import gpu_budget_panel
    from app.ui.export import export_panel
    from anatomy.hf.fetch import test_hf_token_access
    from anatomy.visualize.graphviz import build_architecture_diagram, DiagramOptions

    from app.auth import require_login, logout_button
    from app.auth_store import (
        list_hf_tokens,
        upsert_hf_token,
        delete_hf_token,
        rename_hf_token,
    )
    from app.cache_registry import register_model_cache, list_cached_models

    # ✅ NEW: token-safe caching wrappers (restores "cache" feature cleanly)
    from app.ui.cache_wrappers import fetch_and_normalize

except Exception as e:
    st.error("Backend import failed ❌")
    st.exception(e)
    st.stop()

require_login()

st.title("hf-model-anatomy 🧬")
st.caption("Inspect Hugging Face model configs + sharding without downloading weights.")

DEFAULTS: Dict[str, Any] = {
    "loaded_repo_id": None,
    "loaded_revision": None,
    "fetch_result": None,   # can be FetchResult OR dict payload from cache_wrappers
    "cfg": None,
    "spec": None,
    "last_error": None,
}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)

# Widget-bound values (never mutate after instantiation)
st.session_state.setdefault("model_input", "")
st.session_state.setdefault("include_tokenizer_json", False)
st.session_state.setdefault("cache_dir", "")
st.session_state.setdefault("use_cache", True)

# Shared KV inputs across tabs
st.session_state.setdefault("kv_batch_shared", 1)
st.session_state.setdefault("kv_seq_shared", 2048)
st.session_state.setdefault("kv_dtype_shared", "bf16")
st.session_state.setdefault("kv_compare_pure", False)

# Cached model load bridge keys
st.session_state.setdefault("queued_model_input", None)
st.session_state.setdefault("queued_revision_override", None)
st.session_state.setdefault("auto_analyze", False)


def _reset_loaded() -> None:
    for k in DEFAULTS:
        st.session_state[k] = DEFAULTS[k]


def _queue_cached_model_load(repo_id: str, revision: str) -> None:
    # DO NOT touch st.session_state["model_input"] here (widget already instantiated).
    st.session_state["queued_model_input"] = repo_id
    st.session_state["queued_revision_override"] = revision
    st.session_state["auto_analyze"] = True


def _fr_get(fr: Any, key: str, default: Any = None) -> Any:
    """
    fr can be:
      - real FetchResult object (has attributes)
      - dict payload from cache_wrappers (json-serializable)
    """
    if fr is None:
        return default
    if isinstance(fr, dict):
        return fr.get(key, default)
    return getattr(fr, key, default)


def _fr_local_paths(fr: Any) -> Dict[str, str]:
    lp = _fr_get(fr, "local_paths", {}) or {}
    # real FetchResult uses Path values; cached dict uses str values
    out: Dict[str, str] = {}
    for k, v in lp.items():
        out[k] = str(v)
    return out


def _fr_available_files(fr: Any) -> Any:
    return _fr_get(fr, "available_files", []) or []


def _fr_files_present(fr: Any) -> Dict[str, bool]:
    return _fr_get(fr, "files_present", {}) or {}


# ---------------- Sidebar ----------------

with st.sidebar:
    logout_button()
    user = st.session_state.get("auth_user")

    st.subheader("Add / Load Model")

    # Instantiate widget FIRST
    _ = st.text_input(
        "Model repo or URL",
        placeholder="meta-llama/Llama-3.1-8B",
        key="model_input",
    )

    st.caption("Optional fetch settings")
    c_a, c_b = st.columns(2)
    with c_a:
        st.checkbox(
            "Download tokenizer.json",
            value=bool(st.session_state.get("include_tokenizer_json", False)),
            key="include_tokenizer_json",
            help="Some models have multi-MB tokenizer.json; keep off unless needed.",
        )
    with c_b:
        st.checkbox(
            "Use cache",
            value=bool(st.session_state.get("use_cache", True)),
            key="use_cache",
            help="Caches public model fetch + config normalization. Tokened (gated) fetches are still safe.",
        )

    st.text_input(
        "Cache dir (optional)",
        value=str(st.session_state.get("cache_dir", "")),
        key="cache_dir",
        help="Leave empty to use default HF cache behavior.",
    )

    # Token dropdown (wired for analysis)
    tokens = list_hf_tokens(user) if user else []
    token_names = ["(none)"] + [t["name"] for t in tokens]
    st.session_state.setdefault("active_hf_token_name", "(none)")

    active_name = st.selectbox(
        "Use token for analysis",
        token_names,
        index=token_names.index(st.session_state["active_hf_token_name"])
        if st.session_state["active_hf_token_name"] in token_names
        else 0,
        key="hf_token_select_active",
        help="Choose a token for gated/private model config reads.",
    )
    st.session_state["active_hf_token_name"] = active_name

    active_token_value = None
    if active_name != "(none)":
        for t in tokens:
            if t["name"] == active_name:
                active_token_value = t["token"]
                break
    # ---------------- Token Test (NEW) ----------------
    # Minimal, non-destructive "does this token have access?"
    # Uses list_repo_files via test_hf_token_access (no downloads).
    col_tt1, col_tt2 = st.columns([1, 1])
    with col_tt1:
        test_token_btn = st.button("Test token", width="stretch", key="test_token_btn")
    with col_tt2:
        # show which token is currently selected
        st.caption(f"Selected: {st.session_state.get('active_hf_token_name', '(none)')}")

    if test_token_btn:
        model_probe = (st.session_state.get("model_input") or "").strip()
        if not model_probe:
            st.warning("Enter a model repo/URL first, then click Test token.")
        elif active_token_value is None:
            st.warning("Select a token (not '(none)') to test access.")
        else:
            try:
                # Use the same parsing logic as Analyze so URLs work too.
                ref_probe = parse_model_input(str(model_probe))
                test_hf_token_access(
                    repo_id=str(ref_probe.repo_id),
                    revision=str(ref_probe.revision),
                    token=active_token_value,
                )
                st.success("✅ Token OK — can access this repo/revision.")
            except Exception as e:
                st.error(f"❌ Token test failed: {e}")

    analyze = st.button("Analyze", width="stretch", key="analyze_btn")

    c1, c2 = st.columns(2)
    with c1:
        clear = st.button("Clear", width="stretch", key="clear_btn")
    with c2:
        # Restore an explicit cache/registry button (even though we also auto-register on load)
        cache_this = st.button("Cache this model", width="stretch", key="cache_btn")

    if clear:
        _reset_loaded()
        st.rerun()

    if cache_this and st.session_state.get("loaded_repo_id") and user:
        try:
            register_model_cache(
                user,
                str(st.session_state.get("loaded_repo_id")),
                str(st.session_state.get("loaded_revision") or "main"),
            )
            st.success("Cached.")
        except Exception as e:
            st.error(str(e))
        st.rerun()

    st.divider()

    st.subheader("Cached Models")
    cached = list_cached_models(user) if user else []
    if not cached:
        st.caption("No cached models yet.")
    else:
        for cm in cached:
            label = f"{cm.repo_id} ({cm.revision})"
            sub = f"last: {cm.last_loaded_at}" if cm.last_loaded_at else ""
            if st.button(label, key=f"cached_{cm.repo_id}_{cm.revision}"):
                _queue_cached_model_load(cm.repo_id, cm.revision)
                st.rerun()
            if sub:
                st.caption(sub)

    st.divider()

    st.subheader("Hugging Face Tokens")
    with st.expander("Manage tokens", expanded=False):
        with st.form("add_token_form", clear_on_submit=True):
            name = st.text_input("Token name")
            token_val = st.text_input("Token value", type="password")
            save = st.form_submit_button("Save")

        if save:
            try:
                upsert_hf_token(user, name, token_val)
                st.rerun()
            except Exception as e:
                st.error(str(e))

        if tokens:
            st.divider()
            for t in tokens:
                c1, c2, c3 = st.columns([2, 2, 1])
                c1.write(f"**{t['name']}**")
                new_name = c2.text_input("Rename", t["name"], key=f"rn_{t['id']}")
                if c3.button("Apply", key=f"ap_{t['id']}"):
                    try:
                        rename_hf_token(user, t["id"], new_name)
                        if st.session_state.get("active_hf_token_name") == t["name"]:
                            st.session_state["active_hf_token_name"] = new_name
                        st.rerun()
                    except Exception as e:
                        st.error(str(e))

                if st.button("Delete", key=f"del_{t['id']}"):
                    try:
                        delete_hf_token(user, t["id"])
                        if st.session_state.get("active_hf_token_name") == t["name"]:
                            st.session_state["active_hf_token_name"] = "(none)"
                        st.rerun()
                    except Exception as e:
                        st.error(str(e))

# ---- SAFE APPLY queued model AFTER sidebar widget instantiation ----
queued_model = st.session_state.get("queued_model_input")
if queued_model:
    st.query_params["model"] = str(queued_model)
    st.query_params["rev"] = str(st.session_state.get("queued_revision_override") or "")
    st.query_params["autorun"] = "1"
    st.session_state["queued_model_input"] = None
    st.session_state["queued_revision_override"] = None
    st.rerun()

qp = st.query_params
if qp.get("autorun") == "1":
    st.session_state["auto_analyze"] = True

auto_analyze = bool(st.session_state.get("auto_analyze", False))
if auto_analyze:
    st.session_state["auto_analyze"] = False

revision_override = qp.get("rev") if qp.get("rev") else None

# ---------------- Analyze / Load ----------------

if analyze or qp.get("autorun") == "1":
    # consume autorun flag
    if "autorun" in qp:
        del st.query_params["autorun"]

    try:
        model_for_analysis = qp.get("model") or (st.session_state.get("model_input") or "")
        if "model" in qp:
            del st.query_params["model"]
        if "rev" in qp:
            del st.query_params["rev"]

        ref = parse_model_input(str(model_for_analysis))

        if revision_override:
            # small shim with repo_id + revision
            class _Ref:
                def __init__(self, repo_id: str, revision: str):
                    self.repo_id = repo_id
                    self.revision = revision

            ref = _Ref(ref.repo_id, str(revision_override))

        include_tokenizer_json = bool(st.session_state.get("include_tokenizer_json", False))
        cache_dir = (st.session_state.get("cache_dir") or "").strip() or None
        use_cache = bool(st.session_state.get("use_cache", True))

        fr, cfg, spec = fetch_and_normalize(
            repo_id=str(ref.repo_id),
            revision=str(ref.revision),
            include_tokenizer_json=include_tokenizer_json,
            cache_dir=cache_dir,
            token=active_token_value,
            use_cache=use_cache,
        )

        st.session_state.loaded_repo_id = str(spec.repo_id)
        st.session_state.loaded_revision = str(spec.revision)
        st.session_state.fetch_result = fr
        st.session_state.cfg = cfg
        st.session_state.spec = spec
        st.session_state.last_error = None

        if user:
            # Always register in DB; cached models list uses this.
            register_model_cache(user, str(spec.repo_id), str(spec.revision))

        st.rerun()

    except Exception as e:
        st.session_state.last_error = str(e)
        st.rerun()

if st.session_state.last_error:
    st.error(st.session_state.last_error)

if not st.session_state.spec:
    st.info("Enter a model and click Analyze.")
    st.stop()

# ---------------- Render ----------------

fr = st.session_state.fetch_result
cfg = st.session_state.cfg
spec = st.session_state.spec

st.success(f"Loaded: {spec.repo_id} @ {spec.revision}")

tab_home, tab_kv, tab_gpu, tab_shards, tab_export = st.tabs(
    ["Home", "KV Cache", "GPU", "Shards", "Export"]
)

with tab_home:
    st.subheader("Summary")
    show_table(spec_to_rows(spec))

    st.subheader("Architecture")
    expanded = st.checkbox(
        "Show expanded Transformer block internals",
        value=False,
        key="arch_expanded",
    )
    g = build_architecture_diagram(spec, DiagramOptions(expanded=expanded))
    st.graphviz_chart(g)

    # Useful debugging (kept; not removing features)
    with st.expander("Raw hints"):
        st.json(spec.raw_hints)

    with st.expander("Full config.json"):
        st.json(cfg)

with tab_kv:
    st.subheader("KV Cache (static, no weights)")

    kv_c1, kv_c2, kv_c3, kv_c4 = st.columns([1, 1, 1, 1])
    with kv_c1:
        kv_batch = st.number_input("Batch", min_value=1, value=int(st.session_state.get("kv_batch_shared", 1)), step=1, key="kv_batch_shared")
    with kv_c2:
        kv_seq = st.number_input("Seq", min_value=128, value=int(st.session_state.get("kv_seq_shared", 2048)), step=128, key="kv_seq_shared")
    with kv_c3:
        kv_dtype = st.selectbox("KV dtype", ["bf16", "fp16", "fp32", "int8"], index=["bf16", "fp16", "fp32", "int8"].index(str(st.session_state.get("kv_dtype_shared", "bf16"))), key="kv_dtype_shared")
    with kv_c4:
        compare_pure = st.checkbox("Compare pure Transformer baseline", value=bool(st.session_state.get("kv_compare_pure", False)), key="kv_compare_pure")

    _ = kv_cache_panel(
        spec,
        batch_size=int(kv_batch),
        seq_len=int(kv_seq),
        dtype=str(kv_dtype),
    )

    kv_cache_plots_panel(
        spec,
        batch_size=int(kv_batch),
        seq_len=int(kv_seq),
        dtype=str(kv_dtype),
        compare_pure_transformer=bool(compare_pure),
    )

    # -----------------------------
    # Phase 2.2: Attention intuition (static / explanatory)
    # -----------------------------
    with st.expander("Attention intuition: MHA vs GQA vs MQA (Phase 2.2)", expanded=False):
        # Pull values safely
        n_layers = int(getattr(spec, "n_layers", 0) or 0)
        heads_q = int(getattr(spec, "heads_q", 0) or 0)
        heads_kv = int(getattr(spec, "heads_kv", 0) or 0) or heads_q
        head_dim = int(getattr(spec, "head_dim", 0) or 0)

        # Derive attention type using the same logic as normalize/adapters.py
        attn_type = "unknown"
        if heads_q > 0 and heads_kv > 0:
            if heads_kv == heads_q:
                attn_type = "MHA"
            elif heads_kv == 1:
                attn_type = "MQA"
            elif 1 < heads_kv < heads_q:
                attn_type = "GQA"

        st.markdown("##### What attention type is this model using?")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Attention type", attn_type)
        c2.metric("Q heads", heads_q if heads_q else "—")
        c3.metric("KV heads", heads_kv if heads_kv else "—")
        c4.metric("Head dim", head_dim if head_dim else "—")

        st.markdown(
            """
            **Key idea:** KV cache size is dominated by how many **KV heads** you store.

            - **MHA**: `kv_heads == q_heads` → highest KV memory, best “independent head” capacity.
            - **GQA**: `1 < kv_heads < q_heads` → KV memory drops by ~`q_heads / kv_heads`.
            - **MQA**: `kv_heads == 1` → minimal KV memory, most sharing.
            """
        )

        st.markdown("##### Tensor shapes (per layer)")
        if heads_q and heads_kv and head_dim:
            st.code(
                f"""
            Q: [batch, {heads_q}, seq, {head_dim}]
            K: [batch, {heads_kv}, seq, {head_dim}]
            V: [batch, {heads_kv}, seq, {head_dim}]
            """,
                language="text",
            )
        else:
            st.caption("Not enough config fields to render concrete shapes (need heads + head_dim).")

        st.markdown("##### Why KV memory changes")
        st.markdown(
            """
            Per layer KV bytes (dense cache) is approximately:

            `bytes_per_layer ≈ 2 × batch × kv_heads × seq × head_dim × dtype_bytes`

            So if you go from **MHA → GQA**, KV drops roughly in proportion to the KV head reduction.
            """
        )



with tab_gpu:
    # weights bytes (optional)
    weights_bytes = 0
    try:
        local_paths = _fr_local_paths(fr)
        if "model.safetensors.index.json" in local_paths:
            idx = load_json(Path(local_paths["model.safetensors.index.json"]))
            weights_bytes = int(idx.get("metadata", {}).get("total_size", 0))
        elif "pytorch_model.bin.index.json" in local_paths:
            idx = load_json(Path(local_paths["pytorch_model.bin.index.json"]))
            weights_bytes = int(idx.get("metadata", {}).get("total_size", 0))
    except Exception:
        weights_bytes = 0

    gpu_budget_payload = gpu_budget_panel(
        spec,
        weights_bytes_total=int(weights_bytes),
        batch_size=int(st.session_state.get("kv_batch_shared", 1)),
        seq_len=int(st.session_state.get("kv_seq_shared", 2048)),
        kv_dtype=str(st.session_state.get("kv_dtype_shared", "bf16")),
    )

with tab_shards:
    # shards panel expects mapping-like local_paths and available_files
    local_paths = _fr_local_paths(fr)
    available_files = _fr_available_files(fr)
    render_shards_panel(str(spec.repo_id), str(spec.revision), local_paths, available_files)

with tab_export:
    kv_inputs_payload = {
        "batch_size": int(st.session_state.get("kv_batch_shared", 1)),
        "seq_len": int(st.session_state.get("kv_seq_shared", 2048)),
        "kv_dtype": str(st.session_state.get("kv_dtype_shared", "bf16")),
        "compare_pure_transformer": bool(st.session_state.get("kv_compare_pure", False)),
        "hf_token_name_used": st.session_state.get("active_hf_token_name", "(none)"),
        "use_cache": bool(st.session_state.get("use_cache", True)),
        "include_tokenizer_json": bool(st.session_state.get("include_tokenizer_json", False)),
        "cache_dir": (st.session_state.get("cache_dir") or "").strip(),
    }

    kv_est_for_export = kv_cache_panel(
        spec,
        batch_size=kv_inputs_payload["batch_size"],
        seq_len=kv_inputs_payload["seq_len"],
        dtype=kv_inputs_payload["kv_dtype"],
    )

    gpu_payload = gpu_budget_payload if isinstance(gpu_budget_payload, dict) else None

    export_panel(
        spec=spec,
        cfg=cfg,
        kv_inputs=kv_inputs_payload,
        kv_estimate=kv_est_for_export,
        gpu_budget_payload=gpu_payload,
    )
