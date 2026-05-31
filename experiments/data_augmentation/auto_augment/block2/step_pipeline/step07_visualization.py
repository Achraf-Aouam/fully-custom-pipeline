from __future__ import annotations

from difflib import HtmlDiff
from typing import Any, Dict, List, Sequence


def _to_dataframe(rows: Sequence[Dict[str, Any]]):
    try:
        import pandas as pd

        return pd.DataFrame(list(rows))
    except Exception:
        return list(rows)


def build_doc_metrics_table(evaluations: Sequence[Dict[str, Any]]):
    return _to_dataframe(evaluations)


def build_corpus_summary_table(summary: Dict[str, Dict[str, Any]]):
    rows = []
    for corpus, metrics in sorted(summary.items()):
        row = {"corpus": corpus}
        row.update(metrics)
        rows.append(row)
    return _to_dataframe(rows)


def make_template_diff_html(before: str, after: str) -> str:
    diff = HtmlDiff(wrapcolumn=100)
    return diff.make_table(
        before.splitlines(),
        after.splitlines(),
        fromdesc="Before",
        todesc="After",
        context=True,
        numlines=2,
    )
