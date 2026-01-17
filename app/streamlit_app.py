import streamlit as st

st.set_page_config(page_title="hf-model-anatomy", layout="wide")
st.title("hf-model-anatomy 🧬")
st.caption("Inspect Hugging Face model configs + sharding without downloading weights.")

model = st.text_input(
    "Hugging Face model URL or repo id",
    placeholder="meta-llama/Llama-3.1-8B-Instruct or https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct",
)

if st.button("Analyze", type="primary"):
    st.success("Streamlit is working ✅")
    st.write({"input": model})
