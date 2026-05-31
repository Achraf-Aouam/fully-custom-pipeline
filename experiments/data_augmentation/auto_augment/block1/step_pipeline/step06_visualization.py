from __future__ import annotations

import html
from difflib import HtmlDiff
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import HTML, Markdown, display

from step_pipeline.step02_normalization import compact_preview
from step_pipeline.step04_fuzzy_matching import search_fuzzy_candidates


MATCH_COLORS = {
    "strict": "#dbeafe",
    "fuzzy": "#fee2e2",
    "unmatched": "#fef3c7",
}


def text_panel(title: str, body: str, max_chars: int = 1600) -> str:
    clipped = (
        body if len(body) <= max_chars else body[:max_chars] + "\n\n... [truncated] ..."
    )
    return (
        '<div style="flex:1;min-width:280px;border:1px solid #d1d5db;border-radius:10px;overflow:hidden;background:#000000;">'
        f'<div style="padding:10px 12px;background:#f8fafc;font-weight:700;border-bottom:1px solid #e5e7eb;">{html.escape(title)}</div>'
        f'<pre style="margin:0;padding:12px;white-space:pre-wrap;font-size:12px;line-height:1.45;">{html.escape(clipped)}</pre>'
        "</div>"
    )


def highlight_spans(
    text: str, span_records: List[Dict[str, Any]], limit_chars: Optional[int] = None
) -> HTML:
    annotations: List[Tuple[int, int, str, str]] = []
    for record in span_records:
        match_family = record.get("match_family", "strict")
        label = record.get("label") or record.get("strategy", match_family)
        for position in record.get("positions", []):
            annotations.append(
                (position["start"], position["end"], label, match_family)
            )

    annotations.sort(key=lambda item: (item[0], item[1]))
    pieces: List[str] = []
    cursor = 0
    clipped_limit = limit_chars if limit_chars is not None else len(text)

    for start, end, label, match_family in annotations:
        if start >= clipped_limit:
            break
        safe_start = max(start, cursor)
        safe_end = min(end, clipped_limit)
        if safe_start > cursor:
            pieces.append(html.escape(text[cursor:safe_start]))
        if safe_end > safe_start:
            color = (
                MATCH_COLORS["fuzzy"]
                if match_family == "fuzzy"
                else MATCH_COLORS["strict"]
            )
            segment = html.escape(text[safe_start:safe_end])
            pieces.append(
                f'<mark title="{html.escape(label)}" style="background:{color};padding:0 2px;border-radius:3px;">{segment}</mark>'
            )
        cursor = max(cursor, safe_end)

    if cursor < clipped_limit:
        pieces.append(html.escape(text[cursor:clipped_limit]))
    if clipped_limit < len(text):
        pieces.append("\n\n... [truncated] ...")

    legend = (
        '<div style="margin-bottom:8px;font-size:12px;">'
        '<span style="background:#dbeafe;padding:2px 6px;border-radius:999px;margin-right:6px;">strict</span>'
        '<span style="background:#fee2e2;padding:2px 6px;border-radius:999px;">fuzzy</span>'
        "</div>"
    )
    body = (
        '<pre style="white-space:pre-wrap;font-size:12px;line-height:1.45;">'
        + "".join(pieces)
        + "</pre>"
    )
    return HTML(legend + body)


def show_match_table(doc_result: Dict[str, Any]) -> pd.DataFrame:
    rows = []
    for decision in doc_result["decisions"]:
        chosen = decision["chosen_candidate"]
        rows.append(
            {
                "key": decision["key"],
                "matched": decision["matched"],
                "strategy": chosen["strategy"] if chosen else None,
                "match_family": chosen["match_family"] if chosen else None,
                "score": chosen["score"] if chosen else None,
                "occurrences": decision["occurrences"],
                "matched_text": (
                    compact_preview(chosen["matched_text"]) if chosen else None
                ),
                "unmatched_reason": decision["unmatched_reason"],
            }
        )
    df = pd.DataFrame(rows).sort_values(
        ["matched", "score", "key"], ascending=[False, False, True]
    )
    display(df)
    return df


def explain_key_match(
    doc_result: Dict[str, Any], key: str, context_chars: int = 160
) -> None:
    decision = next(item for item in doc_result["decisions"] if item["key"] == key)
    display(Markdown(f"### Explain key: '{key}'"))
    display(
        pd.DataFrame(
            [
                {
                    "key": decision["key"],
                    "matched": decision["matched"],
                    "occurrences": decision["occurrences"],
                    "unmatched_reason": decision["unmatched_reason"],
                }
            ]
        )
    )

    candidates = pd.DataFrame(decision["all_candidates"])
    if not candidates.empty:
        display(Markdown("Candidate ranking"))
        display(
            candidates[
                [
                    "strategy",
                    "match_family",
                    "score",
                    "accepted",
                    "matched_text",
                    "reason",
                ]
            ]
        )
    else:
        display(Markdown("No candidates were generated for this key."))

    chosen = decision["chosen_candidate"]
    if chosen:
        start = max(0, chosen["start"] - context_chars)
        end = min(len(doc_result["raw_text"]), chosen["end"] + context_chars)
        excerpt_text = doc_result["raw_text"][start:end]
        localized_record = {
            **chosen,
            "positions": [
                {"start": pos["start"] - start, "end": pos["end"] - start}
                for pos in chosen["positions"]
                if start <= pos["start"] and pos["end"] <= end
            ],
            "label": key,
        }
        display(Markdown("Context around the chosen match"))
        display(highlight_spans(excerpt_text, [localized_record]))


def compare_reconstruction(
    doc_result: Dict[str, Any], context_lines: int = 120
) -> None:
    validation = doc_result["validation"]
    display(Markdown("### Reconstruction vs expected template"))
    validation_view = pd.DataFrame(
        [
            {
                "status": validation["status"],
                "ratio": round(validation["ratio"], 3),
                "our_count": validation["our_count"],
                "expected_count": validation["expected_count"],
                "deleted_our_count": validation["deleted_our_count"],
                "inserted_expected_count": validation["inserted_expected_count"],
            }
        ]
    )
    display(validation_view)

    diff = HtmlDiff(tabsize=2, wrapcolumn=90)
    rendered = diff.make_table(
        doc_result["reconstructed_text"].splitlines()[:context_lines],
        doc_result["template_text"].splitlines()[:context_lines],
        fromdesc="reconstructed",
        todesc="expected",
        context=True,
        numlines=2,
    )
    display(HTML(rendered))


def show_fuzzy_probe(label: str, raw_text: str, canonical_value: str) -> None:
    display(Markdown(f"### Fuzzy probe: {label}"))
    candidates = search_fuzzy_candidates(raw_text, canonical_value, [], top_k=5)
    display(pd.DataFrame([candidate.to_record() for candidate in candidates]))
    accepted_records = [
        {
            **candidate.to_record(),
            "label": candidate.strategy,
        }
        for candidate in candidates
        if candidate.accepted
    ]
    if accepted_records:
        display(highlight_spans(raw_text, accepted_records))


def plot_corpus_summary(results: List[Dict[str, Any]], summary: Dict[str, Any]) -> None:
    summary_df = pd.DataFrame(
        [
            {"metric": "docs_processed", "value": summary["docs_processed"]},
            {"metric": "gt_keys_total", "value": summary["gt_keys_total"]},
            {"metric": "gt_keys_matched", "value": summary["gt_keys_matched"]},
            {"metric": "strict_match_count", "value": summary["strict_match_count"]},
            {"metric": "fuzzy_match_count", "value": summary["fuzzy_match_count"]},
        ]
    )
    display(summary_df)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    strategy_counts = pd.Series(summary["strategy_group_counts"]).sort_values(
        ascending=False
    )
    if not strategy_counts.empty:
        strategy_counts.plot(
            kind="bar",
            ax=axes[0],
            color=["#2563eb", "#dc2626", "#7c3aed", "#059669"][: len(strategy_counts)],
        )
        axes[0].set_title("Chosen strategies")
        axes[0].set_ylabel("matched keys")
    else:
        axes[0].text(0.5, 0.5, "No strategy data", ha="center", va="center")
        axes[0].set_axis_off()

    scores = summary["all_confidence_scores"]
    if scores:
        axes[1].hist(
            scores,
            bins=min(10, max(3, len(scores))),
            color="#0f766e",
            edgecolor="white",
        )
        axes[1].set_title("Confidence score distribution")
        axes[1].set_xlabel("score")
        axes[1].set_ylabel("count")
    else:
        axes[1].text(0.5, 0.5, "No confidence scores", ha="center", va="center")
        axes[1].set_axis_off()

    fig.tight_layout()
    display(fig)
    plt.close(fig)
