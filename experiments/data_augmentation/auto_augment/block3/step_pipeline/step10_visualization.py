from __future__ import annotations

import html
from typing import Any, Dict, List, Sequence

from auto_augment.block3.step_pipeline.contracts import FilledSample


def build_factory_summary_table(
    factories: Dict[str, Dict[str, Any]],
    tier_assignments: Dict[str, str],
) -> str:
    """Build an HTML table summarizing factories for a skeleton."""
    rows = []
    for name in sorted(factories.keys()):
        fdata = factories[name]
        tier = tier_assignments.get(name, "unknown")
        values_count = fdata.get("values_count", 0)
        sample_vals = fdata.get("values_sample", [])
        model = fdata.get("model_used", "—")
        fallback = "⚠️" if fdata.get("fallback_used", False) else "✓"
        note = html.escape(str(fdata.get("generation_note", "")))

        sample_str = ", ".join(
            html.escape(str(v)[:30]) for v in sample_vals[:5]
        )
        rows.append(
            f"<tr>"
            f"<td><code>{html.escape(name)}</code></td>"
            f"<td>{html.escape(tier)}</td>"
            f"<td>{values_count}</td>"
            f"<td>{fallback}</td>"
            f"<td style='font-size:0.85em'>{sample_str}</td>"
            f"<td style='font-size:0.8em'>{note[:80]}</td>"
            f"</tr>"
        )

    return (
        "<table border='1' cellpadding='4' cellspacing='0' "
        "style='border-collapse:collapse; font-family:monospace; font-size:0.9em'>"
        "<tr style='background:#f0f0f0'>"
        "<th>Placeholder</th><th>Tier</th><th>Values</th>"
        "<th>Status</th><th>Sample Values</th><th>Note</th>"
        "</tr>"
        + "\n".join(rows)
        + "</table>"
    )


def build_sample_preview_html(
    sample: FilledSample,
    *,
    max_text_length: int = 2000,
) -> str:
    """Build an HTML preview of a filled sample."""
    import json

    text_preview = html.escape(sample.filled_text[:max_text_length])
    if len(sample.filled_text) > max_text_length:
        text_preview += "\n... (truncated)"

    gt_json_str = html.escape(
        json.dumps(sample.gt_json, ensure_ascii=False, indent=2)
    )

    return (
        f"<div style='display:flex; gap:20px; font-family:monospace; font-size:0.85em'>"
        f"<div style='flex:1'>"
        f"<h4>Filled Document (sample {sample.sample_id})</h4>"
        f"<pre style='background:#fafafa; padding:10px; "
        f"border:1px solid #ddd; max-height:400px; overflow:auto; "
        f"white-space:pre-wrap'>{text_preview}</pre>"
        f"</div>"
        f"<div style='flex:1'>"
        f"<h4>GT JSON</h4>"
        f"<pre style='background:#f0fff0; padding:10px; "
        f"border:1px solid #afa; max-height:400px; overflow:auto'>"
        f"{gt_json_str}</pre>"
        f"</div>"
        f"</div>"
    )


def build_corpus_summary_table(
    corpus_summaries: Dict[str, Dict[str, Any]],
) -> str:
    """Build an HTML summary table across corpora."""
    rows = []
    for corpus, metrics in sorted(corpus_summaries.items()):
        rows.append(
            f"<tr>"
            f"<td><strong>{html.escape(corpus)}</strong></td>"
            f"<td>{metrics.get('skeletons_processed', 0)}</td>"
            f"<td>{metrics.get('total_samples_generated', 0)}</td>"
            f"<td>{metrics.get('total_factories_built', 0)}</td>"
            f"<td>{metrics.get('avg_samples_per_skeleton', 0)}</td>"
            f"</tr>"
        )

    return (
        "<table border='1' cellpadding='6' cellspacing='0' "
        "style='border-collapse:collapse; font-family:sans-serif'>"
        "<tr style='background:#e8e8e8'>"
        "<th>Corpus</th><th>Skeletons</th><th>Samples</th>"
        "<th>Factories</th><th>Avg Samples/Skeleton</th>"
        "</tr>"
        + "\n".join(rows)
        + "</table>"
    )
