from __future__ import annotations

import io
import json
from datetime import datetime
from typing import Any, Dict, Optional

import streamlit as st
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from anatomy.analyze.kv_cache import format_bytes


def _now() -> str:
    return datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")


def _safe_architecture(spec) -> str:
    """
    CanonicalModelSpec does NOT guarantee an `architecture` field.
    Try known stable hints in priority order.
    """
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
) -> Dict[str, Any]:
    return {
        "generated_at": _now(),
        "model": {
            "repo_id": spec.repo_id,
            "revision": spec.revision,
            "architecture": _safe_architecture(spec),
            "n_layers": spec.n_layers,
            "heads_q": spec.heads_q,
            "heads_kv": spec.heads_kv,
            "head_dim": spec.head_dim,
            "hidden_size": spec.hidden_size,
            "warnings": spec.warnings,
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
    }


def export_json(payload: Dict[str, Any]) -> bytes:
    return json.dumps(payload, indent=2).encode("utf-8")


def export_markdown(payload: Dict[str, Any]) -> bytes:
    m = payload["model"]
    kv = payload["kv_cache"]

    md = (
        "# hf-model-anatomy Report\n\n"
        f"Generated: **{payload['generated_at']}**\n\n"
        "## Model\n"
        f"- Repo: `{m['repo_id']}`\n"
        f"- Revision: `{m['revision']}`\n"
        f"- Architecture: **{m['architecture']}**\n"
        f"- Layers: {m['n_layers']}\n"
        f"- Heads (Q / KV): {m['heads_q']} / {m['heads_kv']}\n"
        f"- Head dim: {m['head_dim']}\n"
        f"- Hidden size: {m['hidden_size']}\n\n"
        "## KV Cache\n"
        f"- Total: **{format_bytes(kv['bytes_total'])}**\n"
        f"- Per layer: {format_bytes(kv['bytes_per_layer'])}\n"
        f"- Per token: {format_bytes(kv['bytes_per_token'])}\n"
        f"- Dtype: {kv['dtype']}\n\n"
        "## KV Inputs\n"
        "```json\n"
        f"{json.dumps(payload['kv_inputs'], indent=2)}\n"
        "```\n\n"
        "## GPU Budget\n"
        "```json\n"
        f"{json.dumps(payload.get('gpu_budget', {}), indent=2)}\n"
        "```\n\n"
        "## Notes\n"
        f"{kv['notes']}\n"
    )

    return md.encode("utf-8")


def export_pdf(payload: Dict[str, Any]) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    width, height = A4

    y = height - 40
    line_height = 14

    def draw(text: str):
        nonlocal y
        c.drawString(40, y, text)
        y -= line_height
        if y < 40:
            c.showPage()
            y = height - 40

    m = payload["model"]
    kv = payload["kv_cache"]

    draw("hf-model-anatomy Report")
    draw(f"Generated: {payload['generated_at']}")
    draw("")

    draw("Model")
    draw(f"Repo: {m['repo_id']}")
    draw(f"Revision: {m['revision']}")
    draw(f"Architecture: {m['architecture']}")
    draw(f"Layers: {m['n_layers']}")
    draw(f"Heads Q / KV: {m['heads_q']} / {m['heads_kv']}")
    draw(f"Head dim: {m['head_dim']}")
    draw("")

    draw("KV Cache")
    draw(f"Total: {format_bytes(kv['bytes_total'])}")
    draw(f"Per layer: {format_bytes(kv['bytes_per_layer'])}")
    draw(f"Per token: {format_bytes(kv['bytes_per_token'])}")
    draw(f"Dtype: {kv['dtype']}")
    draw("")
    draw("Notes:")
    draw(kv["notes"])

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
):
    st.subheader("Export report")

    payload = build_export_payload(
        spec=spec,
        cfg=cfg,
        kv_inputs=kv_inputs,
        kv_estimate=kv_estimate,
        gpu_budget=gpu_budget_payload,
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.download_button(
            "Download JSON",
            data=export_json(payload),
            file_name="hf-model-anatomy.json",
            mime="application/json",
        )

    with col2:
        st.download_button(
            "Download Markdown",
            data=export_markdown(payload),
            file_name="hf-model-anatomy.md",
            mime="text/markdown",
        )

    with col3:
        st.download_button(
            "Download PDF",
            data=export_pdf(payload),
            file_name="hf-model-anatomy.pdf",
            mime="application/pdf",
        )
