"""Few-shot example loading for LLM-based document generation."""
from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Dict, List

from .contracts import READY_MODES


def _numeric_sort_key(p: Path) -> int:
    """Sort helper: extract leading integer from stem (e.g. '3_og' -> 3)."""
    m = re.match(r"(\d+)", p.stem)
    return int(m.group(1)) if m else 0


def _select_paths(
    paths: List[Path],
    *,
    max_docs: int,
    seed: int | None,
    key: str,
) -> List[Path]:
    ordered = sorted(paths, key=_numeric_sort_key)
    if max_docs <= 0 or len(ordered) <= max_docs:
        return ordered[:max_docs] if max_docs > 0 else []
    if seed is None:
        return ordered[:max_docs]

    rng = random.Random(f"{seed}:{key}")
    shuffled = list(ordered)
    rng.shuffle(shuffled)
    return shuffled[:max_docs]


def load_few_shot_examples(
    source_data_dir: Path,
    corpus: str,
    mode: str,
    strategy: str = "A",
    max_docs: int = 3,
    seed: int | None = None,
) -> List[Dict[str, str]]:
    """Load markdown + GT JSON pairs for few-shot prompting.

    For skeleton modes: loads placeholder templates (N.md).
    For ready modes, Strategy A: loads originals (N_og.md).
    For ready modes, Strategy B: loads both N.md + N_og.md.

    Parameters
    ----------
    source_data_dir:
        Root directory containing per-corpus subdirectories with .md and .json files.
    corpus:
        Corpus name (subdirectory under *source_data_dir*).
    mode:
        One of the LlmGenMode values (e.g. ``"mode1_similar_ready"``).
    strategy:
        ``"A"`` (originals only) or ``"B"`` (template + original pair).
        Only applies to ready modes; skeleton modes ignore this.
    max_docs:
        Maximum number of few-shot examples to return.
    seed:
        Optional deterministic seed controlling which few-shot examples are used.
    """
    corpus_dir = source_data_dir / corpus
    if not corpus_dir.exists():
        return []

    is_ready = mode in {m.value if hasattr(m, "value") else m for m in READY_MODES}

    if is_ready:
        og_files = _select_paths(
            list(corpus_dir.glob("*_og.md")),
            max_docs=max_docs,
            seed=seed,
            key=f"{corpus}:{mode}:{strategy}:ready",
        )
        examples: List[Dict[str, str]] = []
        for og_path in og_files:
            base_number = og_path.stem.replace("_og", "")
            gt_path = corpus_dir / f"{base_number}.json"
            if not gt_path.exists():
                continue
            entry: Dict[str, str] = {
                "doc_id": base_number,
                "markdown": og_path.read_text(encoding="utf-8"),
                "gt_json": gt_path.read_text(encoding="utf-8"),
            }
            if strategy == "B":
                template_path = corpus_dir / f"{base_number}.md"
                if template_path.exists():
                    entry["markdown_template"] = template_path.read_text(encoding="utf-8")
            examples.append(entry)
        return examples
    else:
        # Skeleton modes: load placeholder templates, exclude _og files
        md_files = _select_paths(
            [p for p in corpus_dir.glob("*.md") if "_og" not in p.stem],
            max_docs=max_docs,
            seed=seed,
            key=f"{corpus}:{mode}:{strategy}:skeleton",
        )[:max_docs]
        examples = []
        for md_path in md_files:
            gt_path = md_path.with_suffix(".json")
            if not gt_path.exists():
                continue
            examples.append({
                "doc_id": md_path.stem,
                "markdown": md_path.read_text(encoding="utf-8"),
                "gt_json": gt_path.read_text(encoding="utf-8"),
            })
        return examples
