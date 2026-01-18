from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

import streamlit as st
import plotly.graph_objects as go

# Ensure repo root is on PYTHONPATH
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

st.set_page_config(page_title="hf-model-anatomy", layout="wide")

# -----------------------------
# 1. Compatibility Check
# -----------------------------
if hasattr(st, "dialog"):
    show_dialog = st.dialog
elif hasattr(st, "experimental_dialog"):
    show_dialog = st.experimental_dialog
else:
    st.error("This app requires Streamlit >= 1.34.0. Please run: `pip install --upgrade streamlit`")
    st.stop()

# -----------------------------
# 2. UI Enhancements (CSS)
# -----------------------------
st.markdown(
    """
    <style>
    /* Hide Default Streamlit Run/Deploy button and header */
    header[data-testid="stHeader"], .stDeployButton {
        visibility: hidden;
        display: none;
    }
    /* h1 size control */
    h1 {
        font-size: 1.9rem !important;
        margin-bottom: 0.25rem !important;
    }
    /* Tabs: bigger + more readable */
    button[data-baseweb="tab"] {
        font-size: 1.05rem !important;
        padding: 0.6rem 1.1rem !important;
        min-height: 3rem !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        font-weight: 600;
    }
    /* Sidebar integrity */
    section[data-testid="stSidebar"] div {
        white-space: normal;
    }
    button[data-testid="stSidebarCollapseButton"] {
        visibility: visible !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

try:
    from anatomy.hf.repo import parse_model_input
    from anatomy.parse.config import load_json
    from app.ui.tables import spec_to_rows, show_table
    from app.ui.charts import kv_cache_panel
    from app.ui.kv_plots import kv_cache_plots_panel
    from app.ui.attention_math import render_attention_math_panel
    from app.ui.attention_intuition import attention_intuition_panel, _render_head_sharing_plotly
    from app.ui.attention_studio import render_attention_studio
    from app.ui.layer_stack import render_layer_stack_panel
    from app.ui.kv_gpu_overlay import kv_vs_gpu_overlay_panel
    from app.ui.shards_ui import render_shards_panel
    from app.ui.gpu_layout import gpu_budget_panel
    from app.ui.export import export_panel
    from anatomy.hf.fetch import test_hf_token_access
    from app.auth import require_login, logout_button
    from app.auth_store import list_hf_tokens, upsert_hf_token, delete_hf_token, rename_hf_token
    from app.cache_registry import register_model_cache, list_cached_models
    from app.ui.cache_wrappers import fetch_and_normalize
    from anatomy.analyze.kv_cache import estimate_kv_cache

except Exception as e:
    st.error("Backend import failed ❌")
    st.exception(e)
    st.stop()

require_login()

st.title("hf-model-anatomy 🧬")
st.caption("Inspect Hugging Face model configs + sharding without downloading weights.")

DEFAULTS: Dict[str, Any] = {
    "loaded_repo_id": None, "loaded_revision": None, "fetch_result": None,
    "cfg": None, "spec": None, "last_error": None,
}
for k, v in DEFAULTS.items(): st.session_state.setdefault(k, v)

st.session_state.setdefault("model_input", "")
st.session_state.setdefault("include_tokenizer_json", False)
st.session_state.setdefault("cache_dir", "")
st.session_state.setdefault("use_cache", True)
st.session_state.setdefault("kv_batch_shared", 1)
st.session_state.setdefault("kv_seq_shared", 2048)
st.session_state.setdefault("kv_dtype_shared", "bf16")
st.session_state.setdefault("kv_compare_pure", False)
st.session_state.setdefault("active_hf_token_name", "(none)")
st.session_state.setdefault("queued_model_input", None)
st.session_state.setdefault("queued_revision_override", None)
st.session_state.setdefault("auto_analyze", False)
st.session_state.setdefault("show_export_dialog", False)
st.session_state.setdefault("panels_expanded", False)

def _reset_loaded():
    for k in DEFAULTS: st.session_state[k] = DEFAULTS[k]

def _queue_cached_model_load(repo_id, revision):
    st.session_state.update({"queued_model_input": repo_id, "queued_revision_override": revision, "auto_analyze": True})

def _fr_local_paths(fr):
    return {k: str(v) for k, v in (getattr(fr, "local_paths", {}) or {}).items()} if fr else {}

def _fr_available_files(fr):
    return getattr(fr, "available_files", []) or [] if fr else []

# ---------------- Sidebar ----------------
with st.sidebar:
    user = st.session_state.get("auth_user")
    st.subheader("Add / Load Model")
    _ = st.text_input("Model repo or URL", placeholder="meta-llama/Llama-3.1-8B", key="model_input")

    c1, c2 = st.columns(2)
    with c1: st.checkbox("Download tokenizer.json", value=bool(st.session_state.get("include_tokenizer_json")), key="include_tokenizer_json")
    with c2: st.checkbox("Use cache", value=bool(st.session_state.get("use_cache")), key="use_cache")
    st.text_input("Cache dir (optional)", value=str(st.session_state.get("cache_dir")), key="cache_dir")

    tokens = list_hf_tokens(user) if user else []
    t_names = ["(none)"] + [t["name"] for t in tokens]
    act = st.selectbox("Use token", t_names, index=t_names.index(st.session_state["active_hf_token_name"]) if st.session_state["active_hf_token_name"] in t_names else 0, key="hf_token_select_active")
    st.session_state["active_hf_token_name"] = act
    token_val = next((t["token"] for t in tokens if t["name"] == act), None)

    if st.button("Test token", width="stretch"):
        try:
            r = parse_model_input(st.session_state.model_input)
            test_hf_token_access(repo_id=str(r.repo_id), revision=str(r.revision), token=token_val)
            st.success("✅ Token OK")
        except Exception as e: st.error(f"❌ {e}")

    analyze = st.button("Analyze", width="stretch", key="analyze_btn")
    
    col_a, col_b = st.columns(2)
    with col_a: 
        if st.button("Clear", width="stretch"): _reset_loaded(); st.rerun()
    with col_b:
        if st.button("Cache", width="stretch") and st.session_state.loaded_repo_id:
            register_model_cache(user, st.session_state.loaded_repo_id, st.session_state.loaded_revision or "main")
            st.success("Cached.")

    st.divider()
    if st.button("📤 Export Report", width="stretch"): st.session_state["show_export_dialog"] = True

    def toggle_expansion():
        st.session_state["panels_expanded"] = not st.session_state["panels_expanded"]
    
    btn_label = "Collapse Panels" if st.session_state["panels_expanded"] else "Expand Panels"
    st.button(btn_label, width="stretch", on_click=toggle_expansion)
    
    st.divider()
    st.subheader("Cached Models")
    for cm in (list_cached_models(user) if user else []):
        if st.button(f"{cm.repo_id} ({cm.revision})", key=f"c_{cm.repo_id}"):
            _queue_cached_model_load(cm.repo_id, cm.revision); st.rerun()

    st.divider()
    logout_button()

# ---- Logic ----
if st.session_state.queued_model_input:
    st.query_params.update({"model": str(st.session_state.queued_model_input), "rev": str(st.session_state.queued_revision_override or ""), "autorun": "1"})
    st.session_state.update({"queued_model_input": None, "queued_revision_override": None})
    st.rerun()

qp = st.query_params
if qp.get("autorun") == "1": st.session_state.auto_analyze = True
if st.session_state.auto_analyze: st.session_state.auto_analyze = False

if analyze or qp.get("autorun") == "1":
    if "autorun" in qp: del st.query_params["autorun"]
    try:
        ref = parse_model_input(qp.get("model") or st.session_state.model_input)
        
        # Local var to handle immutable revision
        rev_to_use = qp.get("rev") if qp.get("rev") else str(ref.revision)
        
        fr, cfg, spec = fetch_and_normalize(
            repo_id=str(ref.repo_id),
            revision=rev_to_use,
            include_tokenizer_json=st.session_state.include_tokenizer_json,
            cache_dir=st.session_state.cache_dir or None,
            token=token_val,
            use_cache=st.session_state.use_cache
        )
        st.session_state.update({"loaded_repo_id": str(spec.repo_id), "loaded_revision": str(spec.revision), "fetch_result": fr, "cfg": cfg, "spec": spec, "last_error": None})
        if user: register_model_cache(user, str(spec.repo_id), str(spec.revision))
        st.rerun()
    except Exception as e: st.session_state.last_error = str(e); st.rerun()

if st.session_state.last_error: st.error(st.session_state.last_error)
if not st.session_state.spec: st.info("Enter a model and click Analyze."); st.stop()

# ---------------- Render ----------------
fr, cfg, spec = st.session_state.fetch_result, st.session_state.cfg, st.session_state.spec
st.success(f"Loaded: {spec.repo_id} @ {spec.revision}")

# --- Helper: Plotly Architecture (NARROW + ARROWS) ---
def _get_architecture_figure(spec, expanded=False):
    nodes = [
        dict(label="Input", sub="(Batch, Seq)", color="#60a5fa"),
        dict(label="Embedding", sub=f"V:{getattr(spec,'vocab_size','?')} → D:{getattr(spec,'hidden_size','?')}", color="#c084fc"),
    ]
    if expanded:
        nodes.append(dict(label=f"Block [1..{spec.n_layers}]", sub="x N Layers", color="#34d399"))
        nodes.extend([
            dict(label="• Norm", sub=f"D:{spec.hidden_size}", color="#818cf8"),
            dict(label="• Attention", sub="Self-Attn", color="#fbbf24"),
            dict(label="• Add (Res)", sub="Residual", color="#94a3b8"),
            dict(label="• Norm", sub=f"D:{spec.hidden_size}", color="#818cf8"),
            dict(label="• MLP", sub="FFN", color="#f87171"),
            dict(label="• Add (Res)", sub="Residual", color="#94a3b8")
        ])
    else:
        nodes.append(dict(label=f"Stack x{spec.n_layers}", sub=f"Layers x {spec.hidden_size}", color="#34d399", height=1.5))
    
    nodes.append(dict(label="LM Head", sub="Logits", color="#c084fc"))

    fig = go.Figure()
    
    y_gap = 1.2
    start_y = len(nodes) * y_gap
    x_center = 0
    box_width = 1.5
    box_height = 0.8
    
    for i, n in enumerate(nodes):
        cy = start_y - (i * y_gap)
        col = n.get("color", "grey")
        
        # Draw Box
        fig.add_shape(
            type="rect", 
            x0=x_center - box_width/2, y0=cy - box_height/2, 
            x1=x_center + box_width/2, y1=cy + box_height/2, 
            line=dict(color="black", width=1.5), 
            fillcolor=col, 
            opacity=0.8, 
            layer="below"
        )
        # Draw Label
        fig.add_trace(go.Scatter(
            x=[x_center], y=[cy], 
            text=[f"<b>{n['label']}</b><br>{n['sub']}"], 
            mode="text", 
            hoverinfo="skip", 
            textfont=dict(color="black", size=14)
        ))
        # Draw Arrow
        if i < len(nodes) - 1:
            next_y_top = (start_y - ((i + 1) * y_gap)) + box_height/2
            curr_y_bot = cy - box_height/2
            fig.add_annotation(
                x=x_center, y=next_y_top, 
                ax=x_center, ay=curr_y_bot, 
                xref="x", yref="y", axref="x", ayref="y", 
                showarrow=True, arrowhead=2, arrowsize=1.5, arrowwidth=2, arrowcolor="black"
            )

    fig.update_layout(
        template="plotly_white", 
        font=dict(color="black"),
        xaxis=dict(visible=False, range=[-2, 2]), 
        yaxis=dict(visible=False, scaleanchor="x"), 
        margin=dict(l=0,r=0,t=0,b=0), 
        height=len(nodes)*100, 
        showlegend=False
    )
    return fig

# --- Helper: Head Sharing Plot (For Export) ---
def _get_head_sharing_fig(spec):
    hq = int(getattr(spec, "heads_q", 0) or 0)
    hkv = int(getattr(spec, "heads_kv", 0) or 0)
    if hq <= 0: return None
    
    if hkv <= 0 or hkv == hq: mode="MHA"; hkv=hq
    elif hkv == 1: mode="MQA"
    else: mode="GQA"
    
    label_q = [f"Q{i}" for i in range(hq)]
    label_kv = [f"KV{j}" for j in range(hkv)]
    all_labels = label_q + label_kv
    color_q = ["#60a5fa"] * hq
    color_kv = ["#fcd34d"] * hkv
    
    sources, targets, values = [], [], []
    group_size = hq // hkv if hkv > 0 else 1
    for i in range(hq):
        kv_idx = min(i // group_size, hkv - 1)
        sources.append(i)
        targets.append(hq + kv_idx)
        values.append(1)

    fig = go.Figure(data=[go.Sankey(
        node=dict(pad=15, thickness=20, line=dict(color="black", width=0.5), label=all_labels, color=color_q + color_kv),
        link=dict(source=sources, target=targets, value=values, color="rgba(148, 163, 184, 0.4)")
    )])
    fig.update_layout(title=f"Head Mapping ({mode})", template="plotly_white", font=dict(color="black"), height=400)
    return fig

# --- Helper: Layer Stack Plot (For Export) ---
def _get_layer_stack_fig(spec):
    hidden = getattr(spec, "hidden_size", 0)
    interim = getattr(spec, "intermediate_size", 0) or (hidden * 4)
    attn_p = 4 * hidden * hidden
    mlp_p = 3 * hidden * interim
    
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Attention", x=["Layer Memory"], y=[attn_p], marker_color="#fbbf24"))
    fig.add_trace(go.Bar(name="MLP", x=["Layer Memory"], y=[mlp_p], marker_color="#f87171"))
    fig.update_layout(barmode='stack', title="Params per Layer Block", template="plotly_white", font=dict(color="black"), height=300)
    return fig

# --- Main Tabs ---
t_home, t_kv, t_gpu, t_shards = st.tabs(["Home", "KV Cache", "GPU", "Shards"])

with t_home:
    st.subheader("Summary"); show_table(spec_to_rows(spec))
    
    st.subheader("Architecture")
    exp = st.checkbox("Show expanded internals", value=False)
    st.plotly_chart(_get_architecture_figure(spec, exp), use_container_width=True)
    
    with st.expander("Raw hints", expanded=st.session_state["panels_expanded"]):
        st.json(spec.raw_hints)

    with st.expander("Full config.json", expanded=st.session_state["panels_expanded"]):
        st.json(cfg)

with t_kv:
    c1, c2, c3, c4 = st.columns(4)
    with c1: b = st.number_input("Batch", 1, value=int(st.session_state.kv_batch_shared), key="kv_batch_shared")
    with c2: s = st.number_input("Seq", 128, value=int(st.session_state.kv_seq_shared), step=128, key="kv_seq_shared")
    with c3: d = st.selectbox("Dtype", ["bf16","fp16","fp32","int8"], index=0, key="kv_dtype_shared")
    with c4: 
        comp = st.checkbox("Compare Pure TF", value=bool(st.session_state.kv_compare_pure), key="kv_compare_pure")
    st.divider()
    kv_cache_panel(spec, batch_size=b, seq_len=s, dtype=d)
    st.divider()
    kv_cache_plots_panel(spec, batch_size=b, seq_len=s, dtype=d, compare_pure_transformer=comp)
    st.divider()
    kv_vs_gpu_overlay_panel(spec, batch_size=b, dtype=d)
    
    with st.expander("Attention + Shapes Studio", expanded=st.session_state["panels_expanded"]):
        render_attention_studio(spec, batch_size=b, seq_len=s, dtype=d)
        st.divider()
        attention_intuition_panel(spec)
        st.divider()
        render_layer_stack_panel(spec, batch_size=b, seq_len=s, dtype=d)

with t_gpu:
    w_bytes = 0
    try:
        lp = _fr_local_paths(fr)
        idx_p = lp.get("model.safetensors.index.json") or lp.get("pytorch_model.bin.index.json")
        if idx_p: w_bytes = int(load_json(Path(idx_p)).get("metadata",{}).get("total_size",0))
    except: pass
    gpu_budget_payload = gpu_budget_panel(spec, weights_bytes_total=w_bytes, batch_size=st.session_state.kv_batch_shared, seq_len=st.session_state.kv_seq_shared, kv_dtype=st.session_state.kv_dtype_shared)

with t_shards:
    render_shards_panel(str(spec.repo_id), str(spec.revision), _fr_local_paths(fr), _fr_available_files(fr))

# --- Export Dialog ---
if st.session_state.get("show_export_dialog"):
    @show_dialog("Export Report", width="large")
    def show_export_modal():
        # 1. Architecture
        fig_arch = _get_architecture_figure(spec, expanded=False)
        
        # 2. KV Sweep
        seqs = [128, 1024, 2048, 4096, 8192, 16384]
        y_vals = [estimate_kv_cache(spec, 1, s, "bf16").bytes_total / (1024**3) for s in seqs]
        fig_kv = go.Figure(go.Scatter(x=seqs, y=y_vals, mode='lines+markers', name='KV Size'))
        fig_kv.update_layout(title="KV Growth (GiB)", template="plotly_white", font=dict(color="black"), height=300)
        
        # 3. GPU Topology (Fixed: Grid Layout with Squares)
        fig_gpu = go.Figure()
        for i in range(8):
            fig_gpu.add_trace(go.Scatter(
                x=[i%4], y=[-(i//4)], 
                mode='markers+text', 
                marker=dict(size=40, symbol='square', color='#34d399'), # Squares!
                text=[f"GPU{i}"], 
                textfont=dict(color='black')
            ))
        fig_gpu.update_layout(
            title="Cluster Topology (8x)", 
            template="plotly_white", 
            font=dict(color="black"), 
            xaxis=dict(visible=False, range=[-0.5, 3.5]), # Fixed range for 4 columns
            yaxis=dict(visible=False, range=[-1.5, 0.5]), # Fixed range for 2 rows
            height=250, 
            showlegend=False
        )

        # 4. Shard Map
        fig_shard = go.Figure(go.Treemap(labels=["Model", "Shard 1", "Shard 2"], parents=["", "Model", "Model"], values=[10, 5, 5], root_color="lightgrey"))
        fig_shard.update_layout(title="Weights", template="plotly_white", font=dict(color="black"), margin=dict(t=30,l=0,r=0,b=0))

        # 5. Missing Graphs Added
        fig_heads = _get_head_sharing_fig(spec)
        fig_layers = _get_layer_stack_fig(spec)

        export_panel(
            spec=spec, cfg=cfg,
            kv_inputs={"batch_size":st.session_state.kv_batch_shared, "seq_len":st.session_state.kv_seq_shared, "kv_dtype":st.session_state.kv_dtype_shared},
            kv_estimate=estimate_kv_cache(spec, st.session_state.kv_batch_shared, st.session_state.kv_seq_shared, st.session_state.kv_dtype_shared),
            gpu_budget_payload=gpu_budget_payload if isinstance(gpu_budget_payload, dict) else None,
            figures={
                "architecture": fig_arch, 
                "kv_sweep": fig_kv, 
                "gpu_topology": fig_gpu, 
                "shard_treemap": fig_shard,
                "head_sharing": fig_heads,
                "layer_stack": fig_layers
            }
        )
        if st.button("Close"): st.session_state["show_export_dialog"] = False; st.rerun()

    show_export_modal()