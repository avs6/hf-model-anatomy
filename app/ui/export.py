from __future__ import annotations

import io
import json
from datetime import datetime
from typing import Any, Dict, List, Optional

import streamlit as st
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader

from anatomy.analyze.kv_cache import format_bytes

try:
    import plotly.graph_objects as go
except ImportError:
    go = None


def _now() -> str:
    return datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")


def _safe_architecture(spec) -> str:
    if hasattr(spec, "model_type") and spec.model_type:
        return str(spec.model_type)
    if hasattr(spec, "architectures") and spec.architectures:
        if isinstance(spec.architectures, list) and spec.architectures:
            return spec.architectures[0]
        return str(spec.architectures)
    return "unknown"


def build_export_payload(
    *,
    spec,
    cfg: Dict[str, Any],
    kv_inputs: Dict[str, Any],
    kv_estimate,
    gpu_budget: Optional[Dict[str, Any]],
    figures: Optional[Dict[str, go.Figure]] = None,
    sections: Optional[List[str]] = None,
) -> Dict[str, Any]:
    return {
        "generated_at": _now(),
        "selected_sections": sections or [],
        "model": {
            "repo_id": spec.repo_id,
            "revision": spec.revision,
            "architecture": _safe_architecture(spec),
            "n_layers": spec.n_layers,
            "heads_q": spec.heads_q,
            "heads_kv": spec.heads_kv,
            "head_dim": spec.head_dim,
            "hidden_size": spec.hidden_size,
        },
        "kv_inputs": kv_inputs,
        "kv_cache": {
            "bytes_total": kv_estimate.bytes_total,
            "bytes_per_layer": kv_estimate.bytes_per_layer,
            "bytes_per_token": kv_estimate.bytes_per_token,
            "dtype": kv_estimate.dtype,
            "notes": kv_estimate.notes,
        },
        "gpu_budget": gpu_budget,
        "raw_config": cfg,
        "figures": figures or {},
    }


def export_json(payload: Dict[str, Any]) -> bytes:
    # Filter out non-serializable figures for JSON export
    clean_payload = {k: v for k, v in payload.items() if k != "figures"}
    return json.dumps(clean_payload, indent=2).encode("utf-8")


def export_pdf(payload: Dict[str, Any]) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    width, height = A4
    margin = 50
    y = height - margin
    line_height = 14

    def check_page_break(needed=20):
        nonlocal y
        if y < margin + needed:
            c.showPage()
            y = height - margin

    def draw_text(text: str, bold=False):
        nonlocal y
        check_page_break(line_height)
        font = "Helvetica-Bold" if bold else "Helvetica"
        c.setFont(font, 10 if not bold else 12)
        c.drawString(margin, y, text)
        y -= line_height

    def draw_image(fig_key: str):
        nonlocal y
        figures = payload.get("figures", {})
        
        # 1. Check if figure exists in payload
        if fig_key not in figures:
            draw_text(f"[Graph '{fig_key}' not found in export payload]", bold=False)
            return

        fig = figures[fig_key]
        if not fig:
            draw_text(f"[Graph '{fig_key}' is None]", bold=False)
            return

        # 2. Try to render
        try:
            # Explicitly force size to avoid weird scaling issues
            # 'scale' argument improves resolution
            img_bytes = fig.to_image(format="png", width=600, height=350, scale=2)
            img = ImageReader(io.BytesIO(img_bytes))
            
            img_h = 250
            check_page_break(img_h + 20)
            
            # Draw the image
            c.drawImage(img, margin, y - img_h, width=500, height=img_h, mask='auto')
            y -= (img_h + 20)
            
        except Exception as e:
            # 3. Print the EXACT error to the PDF so we can debug
            error_msg = str(e)
            draw_text(f"[Failed to render '{fig_key}': {error_msg}]", bold=False)
            
            # Common hint if kaleido is missing/broken
            if "kaleido" in error_msg.lower():
                draw_text("(Hint: 'pip install -U kaleido' is required)", bold=False)
            y -= 10

    m = payload["model"]
    kv = payload["kv_cache"]
    sections = payload.get("selected_sections", [])

    # Title
    c.setFont("Helvetica-Bold", 16)
    c.drawString(margin, y, "hf-model-anatomy Report")
    y -= 30
    draw_text(f"Generated: {payload['generated_at']}")
    draw_text(f"Model: {m['repo_id']} ({m['revision']})")
    y -= 10

    if "Summary" in sections:
        draw_text("Architecture Summary", bold=True)
        draw_text(f"Type: {m['architecture']}")
        draw_text(f"Layers: {m['n_layers']} | Hidden: {m['hidden_size']}")
        draw_text(f"Heads: Q={m['heads_q']}, KV={m['heads_kv']} | Dim: {m['head_dim']}")
        
        draw_text("Visual Architecture", bold=True)
        # Ensure 'architecture' key matches what is passed in streamlit_app.py
        draw_image("architecture")
        y -= 20

    if "KV Cache" in sections:
        check_page_break(100)
        draw_text("KV Cache Analysis", bold=True)
        draw_text(f"Total Size: {format_bytes(kv['bytes_total'])}")
        draw_text(f"Per Layer: {format_bytes(kv['bytes_per_layer'])}")
        draw_text(f"Settings: Batch={payload['kv_inputs']['batch_size']}, Seq={payload['kv_inputs']['seq_len']}, Dtype={payload['kv_inputs']['kv_dtype']}")
        
        draw_text("KV Growth Sweep", bold=True)
        # Ensure 'kv_sweep' key matches what is passed in streamlit_app.py
        draw_image("kv_sweep")
        y -= 20

    if "GPU" in sections:
        check_page_break(100)
        draw_text("GPU Budget & Topology", bold=True)
        gpu = payload.get("gpu_budget", {})
        if gpu:
            draw_text(f"Weights: {gpu.get('weights_formatted', 'N/A')}")
            draw_text(f"Total VRAM Required: {gpu.get('total_vram_formatted', 'N/A')}")
        
        # NOTE: If your streamlit_app.py doesn't pass 'gpu_topology', this will show [Graph not found]
        draw_image("gpu_topology")
        y -= 20

    if "Shards" in sections:
        check_page_break()
        draw_text("Shard Topology", bold=True)
        draw_image("shard_treemap")

    c.save()
    buf.seek(0)
    return buf.read()


def export_panel(
    *,
    spec,
    cfg,
    kv_inputs: Dict[str, Any],
    kv_estimate,
    gpu_budget_payload: Optional[Dict[str, Any]],
    figures: Dict[str, Any],
) -> None:
    """
    Renders the export options in the sidebar or a dialog.
    """
    st.markdown("### Export Configuration")
    
    st.caption("Select sections to include in the PDF report:")
    c1, c2 = st.columns(2)
    with c1:
        inc_sum = st.checkbox("Summary & Arch", value=True)
        inc_kv = st.checkbox("KV Cache", value=True)
    with c2:
        inc_gpu = st.checkbox("GPU Layout", value=True)
        inc_shards = st.checkbox("Shards", value=False)

    sections = []
    if inc_sum: sections.append("Summary")
    if inc_kv: sections.append("KV Cache")
    if inc_gpu: sections.append("GPU")
    if inc_shards: sections.append("Shards")

    payload = build_export_payload(
        spec=spec,
        cfg=cfg,
        kv_inputs=kv_inputs,
        kv_estimate=kv_estimate,
        gpu_budget=gpu_budget_payload,
        figures=figures,
        sections=sections
    )

    # Export Buttons
    st.divider()
    st.caption("Download Report")
    
    b1, b2 = st.columns(2)
    with b1:
        st.download_button(
            "📄 PDF Report",
            data=export_pdf(payload),
            file_name=f"report_{spec.repo_id.replace('/', '_')}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    with b2:
        st.download_button(
            "DATA (JSON)",
            data=export_json(payload),
            file_name=f"data_{spec.repo_id.replace('/', '_')}.json",
            mime="application/json",
            use_container_width=True,
        )