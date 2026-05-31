"""CLI entry point for Block 2: Template hardening and semantic review.

Usage:
    python -m pipeline.data_augmentation.block2 --block1-results <path> [options]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pipeline.data_augmentation.block2.contracts import Block1Record, Block2Config
from pipeline.data_augmentation.block2.pipeline import run_block2


def load_block1_records(
    results_path: Path,
    *,
    corpora: list[str] | None = None,
    max_docs_per_corpus: int | None = None,
) -> dict[str, list[Block1Record]]:
    data = json.loads(results_path.read_text(encoding="utf-8"))

    raw_results = data.get("results", [])
    if isinstance(raw_results, dict):
        all_records = []
        for corpus_results in raw_results.values():
            all_records.extend(corpus_results)
    else:
        all_records = raw_results

    by_corpus: dict[str, list[Block1Record]] = {}
    for r in all_records:
        corpus = r.get("corpus_name", data.get("corpus", "default"))
        if corpora and corpus not in corpora:
            continue
        records_list = by_corpus.setdefault(corpus, [])
        if max_docs_per_corpus and len(records_list) >= max_docs_per_corpus:
            continue
        records_list.append(
            Block1Record(
                doc_id=r.get("doc_id", "unknown"),
                corpus_name=corpus,
                raw_text=r.get("raw_text", ""),
                gt=r.get("gt", {}),
                block1_template_text=r.get("reconstructed_text", ""),
                manual_template_text=r.get("template_text", ""),
                block1_unmatched_keys=r.get("unmatched_keys", []),
                block1_unmatched_reasons=r.get("unmatched_reasons", {}),
                block1_validation=r.get("validation", {}),
                source_record=r,
            )
        )
    return by_corpus


def main() -> None:
    parser = argparse.ArgumentParser(description="Block 2: Template Hardening")
    parser.add_argument("--block1-results", required=True, help="Path to block1_results.json")
    parser.add_argument("--corpora", default=None, help="Comma-separated corpora")
    parser.add_argument("--max-docs-per-corpus", type=int, default=None)
    parser.add_argument("--output-dir", default="output/augmentation/block2")
    parser.add_argument("--chunk-chars", type=int, default=2600)
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--disable-cloud-review", action="store_true")
    parser.add_argument("--disable-structured-extra-sweep", action="store_true")
    parser.add_argument("--allow-review-extras", action="store_true")
    parser.add_argument("--semantic-review-prompt-path", default=None)
    parser.add_argument("--llm-max-workers", type=int, default=1,
                        help="Max parallel LLM calls (default: 1 = sequential)")
    args = parser.parse_args()

    results_path = Path(args.block1_results)
    if not results_path.is_file():
        print(f"Error: block1-results '{results_path}' not found", file=sys.stderr)
        sys.exit(1)

    corpora = args.corpora.split(",") if args.corpora else None

    records_by_corpus = load_block1_records(
        results_path, corpora=corpora, max_docs_per_corpus=args.max_docs_per_corpus,
    )
    if not records_by_corpus:
        print("No records loaded from block1 results.", file=sys.stderr)
        sys.exit(1)

    config = Block2Config(
        corpora=corpora or list(records_by_corpus.keys()),
        block1_results_path=str(results_path),
        no_llm=args.no_llm,
        use_cloud_review=not args.disable_cloud_review,
        use_structured_extra_sweep=not args.disable_structured_extra_sweep,
        allow_review_extra_placeholders=args.allow_review_extras,
        max_docs_per_corpus=args.max_docs_per_corpus,
        chunk_chars=args.chunk_chars,
        semantic_review_prompt_path=args.semantic_review_prompt_path,
        llm_max_workers=args.llm_max_workers,
        output_dir=args.output_dir,
    )

    total_docs = sum(len(v) for v in records_by_corpus.values())
    print(f"Loaded {total_docs} documents across {list(records_by_corpus.keys())}")

    result = run_block2(config, records_by_corpus)

    print(f"Done. Run saved to {result['run_dir']}")
    for corpus, summary in result["summary"].items():
        print(f"  {corpus}: GT recall {summary['gt_recall_pct']}%")


if __name__ == "__main__":
    main()
