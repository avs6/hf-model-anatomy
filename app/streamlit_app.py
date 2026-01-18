# app/streamlit_app.py
from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import streamlit as st

# Ensure repo root is on PYTHONPATH
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# ----------------------------
# Local, robust input parsing
# (keeps app independent of where parse_model_input lives)
# ----------------------------
@dataclass(frozen=True)
class ModelRef:
    repo_id: str
    revision: str


def parse_model_input(s: str, *, default_revision: str = "main") -> ModelRef:
    """
    Accept:
      - "org/name"
      - "org/name@rev"
      - "https://huggingface.co/org/name"
      - "https://huggingface.co/org/name/tree/rev"
      - "https://huggingface.co/org/name/resolve/rev/..."
    Returns (repo_id, revision).
    """
    raw = (s or "").strip()
    if not raw:
        raise ValueError("Empty model input")

    # Allow repo@rev shorthand
    if "@" in raw and not raw.startswith("http"):
        repo, rev = raw.split("@", 1)
        repo = repo.strip().strip("/")
        rev = rev.strip()
        if not repo:
            raise ValueError("Invalid repo id")
        return ModelRef(repo_id=repo, revision=rev or default_revision)

    # If it's a HF URL, extract org/name and revision if present
    if raw.startswith("http://") or raw.startswith("https://"):
        # Normalize
        # Examples:
        #  https://huggingface.co/meta-llama/Llama-3.1-8B
        #  https://huggingface.co/meta-llama/Llama-3.1-8B/tree/main
        #  https://huggingface.co/meta-llama/Llama-3.1-8B/resolve/main/config.json
        m = re.search(r"huggingface\.co/([^/]+/[^/]+)(?:/|$)", raw)
        if not m:
            raise ValueError("Could not parse Hugging Face URL")
        repo_id = m.group(1)

        # rev if present in /tree/<rev>/ or /resolve/<rev>/
        mrev = re.search(r"/(?:tree|resolve)/([^/]+)", raw)
        revision = mrev.group(1) if mrev else default_revision
        return ModelRef(repo_id=repo_id, revision=revision)

    # Plain repo id
    repo_id = raw.strip().strip("/")
    if repo_id.count("/") != 1 and repo_id not in {"gpt2"}:
        # allow single-name legacy like gpt2; otherwise expect org/name
        # (still permissive; fetch_minimal_files may accept other forms)
        pass
    return ModelRef(repo_id=repo_id, revision=default_revision)


# ----------------------------
# Imports (guarded)
# ----------------------------
try:
    from anatomy.hf.fetch import fetch_minimal_files
    from anatomy.parse.config import load_json
    from anatomy.normalize.adapters import normalize_config

    from anatomy.visualize.graphviz import build_architecture_diagram, DiagramOptions

    from app.auth import require_login, logout_button
    from app.auth_store import list_hf_tokens, upsert_hf_token, delete_hf_token, rename_hf_token

    from app.cache_registry import register_model_cache, list_cached_models

    from app.ui.tables import spec_to_rows, show_table
    from app.ui.charts import kv_cache_panel
    from app.ui.gpu_layout import gpu_budget_panel
    from app.ui.shards_ui import render_shards_panel
    from app.ui.export import export_panel

    # Token-safe streamlit cache wrappers
    from app.ui.cache_wrappers import cached_fetch, cached_config_and_spec

    # KV plot helpers
    from app.ui.kv_plots import kv_cache_compact_panel, kv_size_vs_seq_plot
except Exception as e:
    st.error("Backend import failed ❌")
    st.exception(e)
    st.stop()


# ----------------------------
# Auth gate
# ----------------------------
require_login()

st.title("hf-model-anatomy 🧬")
st.caption("Inspect Hugging Face model configs + sharding without downloading weights.")

# ----------------------------
# Session defaults
# ----------------------------
DEFAULTS = {
    "loaded_repo_id": None,
    "loaded_revision": None,
    "fetch_result": None,
    "cfg": None,
    "spec": None,
    "last_error": None,
    "include_tokenizer_json": False,
    "cache_dir": "",
    "active_hf_token_name": "(none)",
}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)

# Widget-bound keys
st.session_state.setdefault("model_input", "")
st.session_state.setdefault("queued_model_input", None)
st.session_state.setdefault("queued_revision_override", None)


def _reset_loaded() -> None:
    for k, v in DEFAULTS.items():
        st.session_state[k] = v
    # keep widget text as-is; user might want to retry


def _queue_cached_model_load(repo_id: str, revision: str) -> None:
    # Do NOT touch widget key directly (streamlit restriction).
    st.session_state["queued_model_input"] = repo_id
    st.session_state["queued_revision_override"] = revision


# ----------------------------
# Sidebar
# ----------------------------
with st.sidebar:
    logout_button()

    user = st.session_state.get("auth_user")

    st.subheader("Add / Load Model")
    st.text_input(
        "Model repo or URL",
        placeholder="meta-llama/Llama-3.1-8B",
        key="model_input",
    )

    tokens = list_hf_tokens(user) if user else []
    token_names = ["(none)"] + [t["name"] for t in tokens]

    active_name = st.selectbox(
        "Use token for analysis",
        token_names,
        index=token_names.index(st.session_state.get("active_hf_token_name", "(none)"))
        if st.session_state.get("active_hf_token_name", "(none)") in token_names
        else 0,
        key="hf_token_select_active",
    )
    st.session_state["active_hf_token_name"] = active_name

    active_token_value: Optional[str] = None
    if active_name != "(none)":
        for t in tokens:
            if t["name"] == active_name:
                active_token_value = t["token"]
                break

    analyze = st.button("Analyze", width="stretch", key="analyze_btn")

    c1, c2 = st.columns(2)
    with c1:
        clear = st.button("Clear", width="stretch", key="clear_btn")
    with c2:
        cache_btn = st.button("Cache current", width="stretch", key="cache_btn")

    if clear:
        _reset_loaded()
        st.rerun()

    st.divider()
    st.subheader("Cached Models")

    cached = list_cached_models(user) if user else []
    if not cached:
        st.caption("No cached models yet.")
    else:
        for cm in cached:
            label = f"{cm.repo_id} ({cm.revision})"
            if st.button(label, key=f"cached_{cm.repo_id}_{cm.revision}"):
                _queue_cached_model_load(cm.repo_id, cm.revision)
                st.rerun()
            if cm.last_loaded_at:
                st.caption(f"last: {cm.last_loaded_at}")

    st.divider()
    st.subheader("Hugging Face Tokens")
    with st.expander("Manage tokens", expanded=False):
        st.caption("Tokens are stored locally per user (SQLite).")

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
                colA, colB, colC = st.columns([2, 2, 1])
                colA.write(f"**{t['name']}**")
                new_name = colB.text_input("Rename", t["name"], key=f"rn_{t['id']}")
                if colC.button("Apply", key=f"ap_{t['id']}"):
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


# ----------------------------
# Apply queued cached-model selection (safe)
# ----------------------------
qp = st.query_params

queued_model = st.session_state.get("queued_model_input")
if queued_model:
    st.query_params["model"] = str(queued_model)
    if st.session_state.get("queued_revision_override"):
        st.query_params["rev"] = str(st.session_state["queued_revision_override"])
    else:
        st.query_params["rev"] = ""
    st.query_params["autorun"] = "1"
    st.session_state["queued_model_input"] = None
    st.session_state["queued_revision_override"] = None
    st.rerun()

autorun = qp.get("autorun") == "1"

# ----------------------------
# Cache current button behavior (restore)
# ----------------------------
if cache_btn:
    spec = st.session_state.get("spec")
    if not spec:
        st.warning("Load a model first, then click Cache current.")
    else:
        try:
            register_model_cache(st.session_state.get("auth_user"), spec.repo_id, spec.revision)
            st.success("Cached.")
        except Exception as e:
            st.error(str(e))

# ----------------------------
# Analyze flow
# ----------------------------
if analyze or autorun:
    try:
        # Pull model from query params (cached-model load) or the widget
        model_for_analysis = (qp.get("model") or "").strip() or (st.session_state.get("model_input") or "").strip()
        if not model_for_analysis:
            raise ValueError("Provide a model repo or URL")

        ref = parse_model_input(model_for_analysis)

        rev_override = (qp.get("rev") or "").strip()
        if rev_override:
            ref = ModelRef(repo_id=ref.repo_id, revision=rev_override)

        # consume autorun/query params
        if "autorun" in qp:
            del st.query_params["autorun"]
        if "model" in qp:
            del st.query_params["model"]
        if "rev" in qp:
            del st.query_params["rev"]

        st.session_state["last_error"] = None

        # ---- Fetch minimal files ----
        # Use token-safe cache wrapper FIRST.
        # If the repo is gated and needs a token, cached_fetch will likely fail
        # (because it calls fetch_minimal_files with token=None). In that case,
        # fall back to direct fetch with the active token.
        try:
            fr = cached_fetch(
                repo_id=ref.repo_id,
                revision=ref.revision,
                cache_dir=(st.session_state.get("cache_dir") or None) or None,
                include_tokenizer_json=bool(st.session_state.get("include_tokenizer_json", False)),
            )
        except Exception:
            fr = fetch_minimal_files(
                repo_id=ref.repo_id,
                revision=ref.revision,
                cache_dir=(st.session_state.get("cache_dir") or None) or None,
                include_tokenizer_json=bool(st.session_state.get("include_tokenizer_json", False)),
                token=active_token_value,
            )

        if "config.json" not in fr.local_paths:
            raise RuntimeError("config.json not found in repo; cannot infer architecture.")

        # ---- Normalize ----
        cfg, spec = cached_config_and_spec(
            repo_id=fr.repo_id,
            revision=fr.revision,
            config_path=str(fr.local_paths["config.json"]),
            files_present=fr.files_present,
        )

        # persist
        st.session_state["loaded_repo_id"] = fr.repo_id
        st.session_state["loaded_revision"] = fr.revision
        st.session_state["fetch_result"] = fr
        st.session_state["cfg"] = cfg
        st.session_state["spec"] = spec

        if st.session_state.get("auth_user"):
            register_model_cache(st.session_state["auth_user"], fr.repo_id, fr.revision)

        st.rerun()

    except Exception as e:
        st.session_state["last_error"] = str(e)
        st.rerun()

# ----------------------------
# Error / empty state
# ----------------------------
if st.session_state.get("last_error"):
    st.error(st.session_state["last_error"])

if not st.session_state.get("spec"):
    st.info("Enter a model and click Analyze.")
    st.stop()

# ----------------------------
# Render
# ----------------------------
fr = st.session_state["fetch_result"]
cfg = st.session_state["cfg"]
spec = st.session_state["spec"]

st.success(f"Loaded: {spec.repo_id} @ {spec.revision}")

tab_home, tab_kv, tab_gpu, tab_shards, tab_export = st.tabs(
    ["Home", "KV Cache", "GPU", "Shards", "Export"]
)

with tab_home:
    st.subheader("Summary")
    show_table(spec_to_rows(spec))

    st.subheader("Architecture")
    expanded = st.checkbox("Show expanded Transformer block internals", value=False, key="arch_expanded")
    g = build_architecture_diagram(spec, DiagramOptions(expanded=expanded))
    st.graphviz_chart(g)

    with st.expander("Files available (what we can read)"):
        present_rows = [{"file": k, "available": "✅" if v else "—"} for k, v in fr.files_present.items()]
        show_table(present_rows)

    with st.expander("Downloaded locally"):
        rows = [{"file": k, "path": str(v)} for k, v in fr.local_paths.items()]
        show_table(rows)

    if spec.warnings:
        st.warning("Warnings")
        for w in spec.warnings:
            st.write(f"- {w}")

with tab_kv:
    st.subheader("KV Cache (static, no weights)")

    kv_c1, kv_c2, kv_c3, kv_c4 = st.columns([1, 1, 1, 1])
    with kv_c1:
        kv_batch = st.number_input("Batch", min_value=1, value=1, step=1, key="kv_batch_shared")
    with kv_c2:
        kv_seq = st.number_input("Seq", min_value=128, value=2048, step=128, key="kv_seq_shared")
    with kv_c3:
        kv_dtype = st.selectbox("KV dtype", ["bf16", "fp16", "fp32", "int8"], index=0, key="kv_dtype_shared")
    with kv_c4:
        st.checkbox("Compare pure Transformer baseline", value=False, key="kv_compare_pure")

    kv_est = kv_cache_panel(
        spec,
        batch_size=int(kv_batch),
        seq_len=int(kv_seq),
        dtype=str(kv_dtype),
    )

    st.divider()
    kv_cache_compact_panel(spec)

    st.divider()
    kv_size_vs_seq_plot(
        spec,
        batch_size=int(kv_batch),
        dtype=str(kv_dtype),
        max_seq=int(min(65536, max(4096, int(spec.max_context or 32768)))),
    )

with tab_gpu:
    # best-effort weights bytes from index metadata (if present)
    weights_bytes = 0
    try:
        if "model.safetensors.index.json" in fr.local_paths:
            idx = load_json(Path(fr.local_paths["model.safetensors.index.json"]))
            weights_bytes = int(idx.get("metadata", {}).get("total_size", 0))
        elif "pytorch_model.bin.index.json" in fr.local_paths:
            idx = load_json(Path(fr.local_paths["pytorch_model.bin.index.json"]))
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
    st.session_state["gpu_budget_payload"] = gpu_budget_payload

with tab_shards:
    render_shards_panel(fr.repo_id, fr.revision, fr.local_paths, fr.available_files)

with tab_export:
    kv_inputs_payload = {
        "batch_size": int(st.session_state.get("kv_batch_shared", 1)),
        "seq_len": int(st.session_state.get("kv_seq_shared", 2048)),
        "kv_dtype": str(st.session_state.get("kv_dtype_shared", "bf16")),
        "compare_pure_transformer": bool(st.session_state.get("kv_compare_pure", False)),
        "hf_token_name_used": st.session_state.get("active_hf_token_name", "(none)"),
    }

    kv_est_for_export = kv_cache_panel(
        spec,
        batch_size=kv_inputs_payload["batch_size"],
        seq_len=kv_inputs_payload["seq_len"],
        dtype=kv_inputs_payload["kv_dtype"],
    )

    gpu_payload = st.session_state.get("gpu_budget_payload")
    if not isinstance(gpu_payload, dict):
        gpu_payload = None

    export_panel(
        spec=spec,
        cfg=cfg,
        kv_inputs=kv_inputs_payload,
        kv_estimate=kv_est_for_export,
        gpu_budget_payload=gpu_payload,
    )
