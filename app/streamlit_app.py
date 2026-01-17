import sys
from pathlib import Path
import streamlit as st

import pandas as pd

def show_table(rows, *, caption=None):
    """Arrow-safe table display for small list-of-dict tables."""
    if caption:
        st.caption(caption)
    if rows is None:
        st.write("—")
        return
    # Normalize to DataFrame and cast to string to avoid Arrow dtype issues
    df = pd.DataFrame(rows)
    df = df.astype(str)
    st.dataframe(df, width="stretch", hide_index=True)


# Ensure repo root is on PYTHONPATH
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

st.set_page_config(page_title="hf-model-anatomy", layout="wide")
st.title("hf-model-anatomy 🧬")
st.caption("Inspect Hugging Face model configs + sharding without downloading weights.")

try:
    from anatomy.hf.repo import parse_model_input
    from anatomy.hf.fetch import fetch_minimal_files
    from anatomy.parse.config import load_json
    from anatomy.normalize.adapters import normalize_config
    from app.ui.tables import spec_to_rows
except Exception as e:
    st.error("Backend import failed ❌")
    st.exception(e)
    st.stop()

with st.sidebar:
    st.header("Model")
    user_input = st.text_input(
        "Hugging Face model URL or repo id",
        placeholder="gpt2 or meta-llama/Llama-3.1-8B-Instruct",
    )
    include_tokenizer_json = st.checkbox("Also download tokenizer.json (can be a few MB)", value=False)
    cache_dir = st.text_input("Cache dir (optional)", value="")
    analyze = st.button("Analyze", type="primary")

if analyze:
    try:
        ref = parse_model_input(user_input)
    except Exception as e:
        st.error(f"Invalid input: {e}")
        st.stop()

    st.info(f"Repo: `{ref.repo_id}` • Revision: `{ref.revision}`")

    try:
        fr = fetch_minimal_files(
            repo_id=ref.repo_id,
            revision=ref.revision,
            cache_dir=cache_dir or None,
            include_tokenizer_json=include_tokenizer_json,
        )
    except Exception as e:
        st.error(str(e))
        st.stop()

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Files available (what we can read)")
        present_rows = [{"file": k, "available": "✅" if v else "—"} for k, v in fr.files_present.items()]
        show_table(present_rows)

    with col2:
        st.subheader("Downloaded locally")
        rows = [{"file": k, "path": str(v)} for k, v in fr.local_paths.items()]
        show_table(rows)

    if "config.json" not in fr.local_paths:
        st.warning("config.json not found; cannot infer architecture.")
        st.write(fr.available_files)
        st.stop()

    cfg = load_json(fr.local_paths["config.json"])

    spec = normalize_config(
        repo_id=fr.repo_id,
        revision=fr.revision,
        cfg=cfg,
        files_present=fr.files_present,
    )

    st.subheader("Model Anatomy")
    show_table(spec_to_rows(spec))

    if spec.warnings:
        st.warning("Warnings")
        for w in spec.warnings:
            st.write(f"- {w}")

    with st.expander("Raw hints"):
        st.json(spec.raw_hints)

    with st.expander("Full config.json"):
        st.json(cfg)
