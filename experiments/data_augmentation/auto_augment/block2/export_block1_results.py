from __future__ import annotations

import argparse
import importlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List


def _find_project_root(start: Path) -> Path:
    start = start.resolve()
    for candidate in [start, *start.parents]:
        if (candidate / "datasets" / "source").exists() and (
            candidate / "docs" / "specs" / "pipeline_spec.md"
        ).exists():
            return candidate
    raise RuntimeError("Could not locate project root")


def _parse_corpora(value: str) -> List[str]:
    parts = [item.strip().casefold() for item in value.split(",") if item.strip()]
    allowed = {"order", "invoice", "vehicle"}
    unknown = [item for item in parts if item not in allowed]
    if unknown:
        raise ValueError(
            f"Unsupported corpora: {unknown}. Allowed values: order, invoice, vehicle"
        )
    return parts


def _build_default_output(project_root: Path) -> Path:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = (
        project_root / "auto_augment" / "block1" / "artifacts" / "runs" / f"block1_{ts}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir / "block1_results.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export Block1 process_corpus results for template comparison"
    )
    parser.add_argument(
        "--corpora",
        type=str,
        default="order,invoice,vehicle",
        help="Comma-separated corpora list (order,invoice,vehicle)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-docs-per-corpus", type=int, default=None)
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional explicit output json path",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    project_root = _find_project_root(Path.cwd())
    block1_root = project_root / "auto_augment" / "block1"
    sys.path.insert(0, str(block1_root))

    step01_io = importlib.import_module("step_pipeline.step01_io")
    step05_pipeline = importlib.import_module("step_pipeline.step05_pipeline")
    discover_all_samples = getattr(step01_io, "discover_all_samples")
    process_corpus = getattr(step05_pipeline, "process_corpus")

    corpora = _parse_corpora(args.corpora)
    try:
        discovered = discover_all_samples(project_root)
    except TypeError:
        discovered = discover_all_samples(project_root, corpora=corpora)

    all_results: List[Dict[str, Any]] = []
    corpus_summaries: Dict[str, Dict[str, Any]] = {}

    for corpus in corpora:
        samples = list(discovered.get(corpus, []))
        if args.max_docs_per_corpus is not None:
            samples = samples[: args.max_docs_per_corpus]
        results, summary = process_corpus(
            samples,
            write_artifacts=False,
        )
        for item in results:
            item["corpus_name"] = corpus
        all_results.extend(results)
        corpus_summaries[corpus] = summary

    output_path = (
        Path(args.output) if args.output else _build_default_output(project_root)
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "project_root": str(project_root),
        "seed": args.seed,
        "corpora": corpora,
        "max_docs_per_corpus": args.max_docs_per_corpus,
        "docs_total": len(all_results),
        "corpus_summaries": corpus_summaries,
        "results": all_results,
    }

    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Block1 export: {output_path}")


if __name__ == "__main__":
    main()
