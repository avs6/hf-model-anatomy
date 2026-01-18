from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Dict, List, Optional
import plotly.io as pio

import streamlit as st
from anatomy.analyze.kv_cache import format_bytes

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
    *, spec, cfg, kv_inputs, kv_estimate, gpu_budget, figures, sections
) -> Dict[str, Any]:
    # Convert figures to HTML divs/JSON for embedding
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
            "bytes_total": format_bytes(kv_estimate.bytes_total),
            "bytes_per_layer": format_bytes(kv_estimate.bytes_per_layer),
            "dtype": kv_estimate.dtype,
        },
        "gpu_budget": gpu_budget,
        "figures": figures or {},
    }

def export_html(payload: Dict[str, Any]) -> str:
    m = payload["model"]
    kv = payload["kv_cache"]
    
    # Generate HTML divs for Plotly figures (interactive)
    # We use include_plotlyjs='cdn' so the file is smaller, but requires internet. 
    # Use include_plotlyjs=True for fully offline file (~3MB larger).
    figs_html = {}
    for key, fig in payload["figures"].items():
        if fig:
            # Force responsive width
            fig.update_layout(width=None, autosize=True)
            figs_html[key] = pio.to_html(fig, full_html=False, include_plotlyjs='cdn')

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Report: {m['repo_id']}</title>
        <meta charset="utf-8">
        <style>
            body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; margin: 40px; line-height: 1.6; color: #333; }}
            h1 {{ border-bottom: 2px solid #eee; padding-bottom: 10px; }}
            h2 {{ margin-top: 40px; color: #444; border-left: 5px solid #6366f1; padding-left: 10px; }}
            .metadata {{ background: #f8fafc; padding: 15px; border-radius: 8px; border: 1px solid #e2e8f0; margin-bottom: 30px; }}
            .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 20px; }}
            .card {{ background: white; padding: 15px; border: 1px solid #ddd; border-radius: 6px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }}
            .stat-label {{ font-size: 0.85em; color: #666; text-transform: uppercase; letter-spacing: 0.5px; }}
            .stat-val {{ font-size: 1.2em; font-weight: 600; color: #111; }}
            .chart-container {{ margin: 20px 0; border: 1px solid #eee; padding: 10px; border-radius: 8px; }}
            @media print {{
                .no-print {{ display: none; }}
                body {{ margin: 0; }}
                .chart-container {{ break-inside: avoid; }}
            }}
            .btn {{ display: inline-block; padding: 10px 20px; background: #2563eb; color: white; text-decoration: none; border-radius: 5px; font-weight: bold; margin-bottom: 20px; cursor: pointer; }}
            .btn:hover {{ background: #1d4ed8; }}
        </style>
    </head>
    <body>
        <div class="no-print" style="text-align: right;">
            <button class="btn" onclick="window.print()">🖨️ Print / Save as PDF</button>
        </div>

        <h1>Model Anatomy Report</h1>
        
        <div class="metadata">
            <div class="grid">
                <div>
                    <div class="stat-label">Model</div>
                    <div class="stat-val">{m['repo_id']}</div>
                    <div style="font-size: 0.9em; color: #666;">{m['revision']}</div>
                </div>
                <div>
                    <div class="stat-label">Architecture</div>
                    <div class="stat-val">{m['architecture']}</div>
                    <div>{m['n_layers']} L | {m['hidden_size']} H | {m['heads_q']} Hds</div>
                </div>
                <div>
                    <div class="stat-label">Generated At</div>
                    <div class="stat-val" style="font-size: 1em;">{payload['generated_at']}</div>
                </div>
            </div>
        </div>

        <h2>1. Architecture</h2>
        <div class="chart-container">
            {figs_html.get('architecture', 'No chart available')}
        </div>

        <h2>2. KV Cache Analysis</h2>
        <div class="grid" style="margin-bottom: 20px;">
            <div class="card">
                <div class="stat-label">Total Cache Size</div>
                <div class="stat-val">{kv['bytes_total']}</div>
            </div>
            <div class="card">
                <div class="stat-label">Size Per Layer</div>
                <div class="stat-val">{kv['bytes_per_layer']}</div>
            </div>
            <div class="card">
                <div class="stat-label">Settings</div>
                <div>Batch: <b>{payload['kv_inputs']['batch_size']}</b></div>
                <div>Seq: <b>{payload['kv_inputs']['seq_len']}</b></div>
                <div>Dtype: <b>{payload['kv_inputs']['kv_dtype']}</b></div>
            </div>
        </div>
        
        <div class="chart-container">
            {figs_html.get('kv_sweep', 'No chart available')}
        </div>

        <h2>3. GPU Topology</h2>
        <div class="chart-container">
            {figs_html.get('gpu_topology', 'No chart available')}
        </div>
        
        <h2>4. Weight Shards</h2>
        <div class="chart-container">
            {figs_html.get('shard_treemap', 'No chart available')}
        </div>

    </body>
    </html>
    """
    return html

def export_panel(
    *, spec, cfg, kv_inputs, kv_estimate, gpu_budget_payload, figures
) -> None:
    
    st.markdown("### Export Report")
    st.info("💡 **Tip:** HTML reports are interactive. To save as PDF, open the HTML file and choose **Print -> Save as PDF**.")

    payload = build_export_payload(
        spec=spec,
        cfg=cfg,
        kv_inputs=kv_inputs,
        kv_estimate=kv_estimate,
        gpu_budget=gpu_budget_payload,
        figures=figures,
        sections=["All"]
    )

    # Convert to HTML string
    html_str = export_html(payload)

    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            "📄 Download Interactive Report (.html)",
            data=html_str,
            file_name=f"report_{spec.repo_id.replace('/', '_')}.html",
            mime="text/html",
            use_container_width=True,
        )
    with col2:
        # Keep JSON raw data option
        st.download_button(
            "💾 Download Raw Data (.json)",
            data=json.dumps(payload, indent=2, default=str),
            file_name=f"data_{spec.repo_id.replace('/', '_')}.json",
            mime="application/json",
            use_container_width=True,
        )