import sys
from pathlib import Path

import streamlit as st

# Ensure repo root is on PYTHONPATH
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

st.set_page_config(page_title="hf-model-anatomy", layout="wide")

try:
    from anatomy.hf.repo import parse_model_input
    from anatomy.hf.fetch import fetch_minimal_files
    from anatomy.parse.config import load_json
    from anatomy.normalize.adapters import normalize_config

    from app.ui.tables import spec_to_rows, show_table
    from app.ui.charts import kv_cache_panel
    from app.ui.kv_plots import kv_budget_panel
    from app.ui.shards_ui import render_shards_panel
    from app.ui.gpu_layout import gpu_budget_panel
    from anatomy.visualize.graphviz import build_architecture_diagram, DiagramOptions

    # Multi-token HF vault
    from app.auth_store import list_hf_tokens, upsert_hf_token, delete_hf_token, rename_hf_token

    # App auth
    from app.auth import require_login, logout_button
except Exception as e:
    st.error("Backend import failed ❌")
    st.exception(e)
    st.stop()

# ---- App auth gate FIRST ----
require_login()

# ---- Main app header ----
st.title("hf-model-anatomy 🧬")
st.caption("Inspect Hugging Face model configs + sharding without downloading weights.")

# ---- Session state keys ----
DEFAULTS = {
    "loaded_repo_id": None,
    "loaded_revision": None,
    "fetch_result": None,
    "cfg": None,
    "spec": None,
    "last_error": None,
}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def reset_loaded():
    for k in DEFAULTS:
        st.session_state[k] = DEFAULTS[k]


# ---- Sidebar: Auth + Tokens + Model inputs ----
with st.sidebar:
    logout_button()

    st.header("Hugging Face Tokens")

    user = st.session_state.get("auth_user")
    tokens = list_hf_tokens(user) if user else []

    # ---- Select token for analysis ----
    token_options = ["(none)"] + [t["name"] for t in tokens]
    st.session_state.setdefault("selected_hf_token_name", "(none)")

    default_idx = 0
    if st.session_state["selected_hf_token_name"] in token_options:
        default_idx = token_options.index(st.session_state["selected_hf_token_name"])

    selected_name = st.selectbox(
        "Use token",
        token_options,
        index=default_idx,
        key="hf_token_select",
        help="Choose which token to use for gated/private model config reads.",
    )
    st.session_state["selected_hf_token_name"] = selected_name

    selected_token_value = None
    if selected_name != "(none)":
        for t in tokens:
            if t["name"] == selected_name:
                selected_token_value = t["token"]
                break

    # ---- Manage tokens ----
    with st.expander("Manage tokens"):
        st.caption("Add tokens with a friendly name. Tokens are stored locally per user (SQLite).")

        with st.form("add_token_form", clear_on_submit=True):
            name = st.text_input("Token name", placeholder="hf-token1 / work / personal")
            token_val = st.text_input("Token value", type="password", placeholder="hf_... or api_...")
            save = st.form_submit_button("Save token")

        if save:
            try:
                upsert_hf_token(user, name, token_val)
                st.success(f"Saved token: {name}")
                st.rerun()
            except Exception as e:
                st.error(str(e))

        if tokens:
            st.divider()
            st.subheader("Existing tokens")

            for t in tokens:
                c1, c2, c3 = st.columns([2, 2, 1])
                with c1:
                    st.write(f"**{t['name']}**")
                with c2:
                    new_name = st.text_input(
                        "Rename",
                        value=t["name"],
                        key=f"rename_{t['id']}",
                        label_visibility="collapsed",
                    )
                with c3:
                    del_clicked = st.button("Delete", key=f"del_{t['id']}", width="stretch")

                c4, c5 = st.columns([1, 3])
                with c4:
                    if st.button("Apply rename", key=f"apply_rename_{t['id']}"):
                        try:
                            rename_hf_token(user, int(t["id"]), new_name)
                            st.success("Renamed.")
                            st.rerun()
                        except Exception as e:
                            st.error(str(e))
                with c5:
                    st.caption("Token value is hidden; re-save to update it (same name).")

                if del_clicked:
                    delete_hf_token(user, int(t["id"]))
                    if st.session_state.get("selected_hf_token_name") == t["name"]:
                        st.session_state["selected_hf_token_name"] = "(none)"
                    st.success("Deleted.")
                    st.rerun()

    # ✅ This is the only token used for fetch
    hf_token = selected_token_value

    st.divider()
    st.header("Model")

    user_input = st.text_input(
        "Hugging Face model URL or repo id",
        placeholder="gpt2 or meta-llama/Llama-3.1-8B-Instruct",
        key="model_input",
    )
    include_tokenizer_json = st.checkbox(
        "Also download tokenizer.json (can be a few MB)",
        value=False,
        key="include_tokenizer_json",
    )
    cache_dir = st.text_input("Cache dir (optional)", value="", key="cache_dir")

    c1, c2 = st.columns(2)
    with c1:
        analyze = st.button("Analyze", type="primary", width="stretch")
    with c2:
        clear = st.button("Clear", width="stretch")

    if clear:
        reset_loaded()
        st.rerun()

# If model already loaded, show it
if st.session_state.loaded_repo_id and st.session_state.spec:
    st.success(f"Loaded: {st.session_state.loaded_repo_id} @ {st.session_state.loaded_revision}")

# On Analyze: fetch + persist
if analyze:
    try:
        ref = parse_model_input(user_input)
        st.session_state.last_error = None
    except Exception as e:
        st.session_state.last_error = f"Invalid input: {e}"
        st.rerun()

    try:
        fr = fetch_minimal_files(
            repo_id=ref.repo_id,
            revision=ref.revision,
            cache_dir=cache_dir or None,
            include_tokenizer_json=include_tokenizer_json,
            token=hf_token,  # ✅ uses selected token (or None)
        )

        if "config.json" not in fr.local_paths:
            raise RuntimeError("config.json not found in repo; cannot infer architecture.")

        cfg = load_json(fr.local_paths["config.json"])
        spec = normalize_config(
            repo_id=fr.repo_id,
            revision=fr.revision,
            cfg=cfg,
            files_present=fr.files_present,
        )

        st.session_state.loaded_repo_id = fr.repo_id
        st.session_state.loaded_revision = fr.revision
        st.session_state.fetch_result = fr
        st.session_state.cfg = cfg
        st.session_state.spec = spec
        st.session_state.last_error = None

        st.rerun()
    except Exception as e:
        st.session_state.last_error = str(e)
        st.rerun()

# Show persisted error
if st.session_state.last_error:
    st.error(st.session_state.last_error)

# If nothing loaded yet, stop
if not st.session_state.spec:
    st.info("Enter a Hugging Face model URL or repo id, then click **Analyze**.")
    st.stop()

# ---- Render from session_state ----
fr = st.session_state.fetch_result
cfg = st.session_state.cfg
spec = st.session_state.spec

st.info(f"Repo: `{spec.repo_id}` • Revision: `{spec.revision}`")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Files available (what we can read)")
    present_rows = [{"file": k, "available": "✅" if v else "—"} for k, v in fr.files_present.items()]
    show_table(present_rows)

with col2:
    st.subheader("Downloaded locally")
    rows = [{"file": k, "path": str(v)} for k, v in fr.local_paths.items()]
    show_table(rows)

st.subheader("Model Anatomy")
show_table(spec_to_rows(spec))

st.subheader("Architecture Diagram")
expanded = st.checkbox("Show expanded Transformer block internals", value=False)
g = build_architecture_diagram(spec, DiagramOptions(expanded=expanded))
st.graphviz_chart(g)

st.divider()
render_shards_panel(fr.repo_id, fr.revision, fr.local_paths, fr.available_files)

if spec.warnings:
    st.warning("Warnings")
    for w in spec.warnings:
        st.write(f"- {w}")

st.divider()

st.subheader("KV Cache (static, no weights)")

kv_c1, kv_c2, kv_c3 = st.columns(3)
with kv_c1:
    kv_batch = st.number_input("Batch size", min_value=1, value=1, step=1, key="kv_batch_shared")
with kv_c2:
    kv_seq = st.number_input("Sequence length", min_value=1, value=2048, step=128, key="kv_seq_shared")
with kv_c3:
    kv_dtype = st.selectbox("KV dtype", ["bf16", "fp16", "fp32", "int8"], index=0, key="kv_dtype_shared")

kv_cache_panel(spec)
kv_budget_panel(spec, batch_size=int(kv_batch), seq_len=int(kv_seq), dtype=str(kv_dtype))

weights_bytes_total = 0
try:
    if "model.safetensors.index.json" in fr.local_paths:
        idx = load_json(fr.local_paths["model.safetensors.index.json"])
        weights_bytes_total = int(idx.get("metadata", {}).get("total_size", 0))
    elif "pytorch_model.bin.index.json" in fr.local_paths:
        idx = load_json(fr.local_paths["pytorch_model.bin.index.json"])
        weights_bytes_total = int(idx.get("metadata", {}).get("total_size", 0))
except Exception:
    weights_bytes_total = 0

st.divider()

gpu_budget_panel(
    spec,
    weights_bytes_total=weights_bytes_total,
    batch_size=int(kv_batch),
    seq_len=int(kv_seq),
    kv_dtype=str(kv_dtype),
)

with st.expander("Raw hints"):
    st.json(spec.raw_hints)

with st.expander("Full config.json"):
    st.json(cfg)
