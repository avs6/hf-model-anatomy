import sys
from pathlib import Path
import streamlit as st

# Ensure repo root is on PYTHONPATH (fixes ModuleNotFoundError for `anatomy.*`)
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

st.set_page_config(page_title="hf-model-anatomy", layout="wide")
st.title("hf-model-anatomy 🧬")
st.caption("Inspect Hugging Face model configs + sharding without downloading weights.")

st.write("UI loaded ✅")

try:
    from anatomy.hf.repo import parse_model_input
    from anatomy.hf.fetch import fetch_minimal_files
    from anatomy.parse.config import load_json
    st.success("Backend imports OK ✅")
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
    ref = parse_model_input(user_input)
    st.info(f"Repo: `{ref.repo_id}` • Revision: `{ref.revision}`")

    fr = fetch_minimal_files(
        repo_id=ref.repo_id,
        revision=ref.revision,
        cache_dir=cache_dir or None,
        include_tokenizer_json=include_tokenizer_json,
    )

    st.subheader("Files available (what we can read)")
    st.dataframe(
        [{"file": k, "available": ("✅" if v else "—")} for k, v in fr.files_present.items()],
        use_container_width=True,
        hide_index=True,
    )

    if "config.json" not in fr.local_paths:
        st.warning("config.json not found; cannot infer architecture.")
        st.write(fr.available_files)
        st.stop()

    cfg = load_json(fr.local_paths["config.json"])
    st.subheader("config.json (quick summary)")
    st.json({k: cfg.get(k) for k in [
        "model_type","architectures","num_hidden_layers","hidden_size",
        "num_attention_heads","num_key_value_heads","intermediate_size",
        "vocab_size","max_position_embeddings","rope_theta","rope_scaling","torch_dtype"
    ] if k in cfg})

