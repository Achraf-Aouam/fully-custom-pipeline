"""CLI entry point for Block 1: GT reverse matching.

Usage:
    python -m pipeline.data_augmentation.block1 --raw-dir <path> --gt-dir <path> [options]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pipeline.data_augmentation.block1.contracts import SamplePaths
from pipeline.data_augmentation.block1.pipeline import (
    dump_json,
    process_corpus,
)


def discover_samples(
    raw_dir: Path,
    gt_dir: Path,
    template_dir: Path | None = None,
    corpus_name: str = "default",
) -> list[SamplePaths]:
    """Discover paired raw/GT files by matching filename stems."""
    samples: list[SamplePaths] = []
    gt_stems = {p.stem: p for p in gt_dir.glob("*.json")}
    for raw_path in sorted(raw_dir.glob("*.md")):
        doc_id = raw_path.stem
        gt_path = gt_stems.get(doc_id)
        if gt_path is None:
            continue
        template_path = None
        if template_dir:
            candidate = template_dir / f"{doc_id}.md"
            if candidate.is_file():
                template_path = candidate
        samples.append(
            SamplePaths(
                doc_id=doc_id,
                raw_path=raw_path,
                gt_path=gt_path,
                template_path=template_path,
                corpus_name=corpus_name,
            )
        )
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Block 1: GT Reverse Matching")
    parser.add_argument("--raw-dir", required=True, help="Directory with raw OCR .md files")
    parser.add_argument("--gt-dir", required=True, help="Directory with GT .json files")
    parser.add_argument("--template-dir", default=None, help="Directory with template .md files")
    parser.add_argument("--output-dir", default="output/augmentation/block1", help="Output directory")
    parser.add_argument("--corpus", default="default", help="Corpus name")
    parser.add_argument("--fuzzy-threshold", type=float, default=84.0, help="Fuzzy acceptance threshold")
    parser.add_argument("--top-k", type=int, default=6, help="Top-k fuzzy candidates")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    gt_dir = Path(args.gt_dir)
    template_dir = Path(args.template_dir) if args.template_dir else None
    output_dir = Path(args.output_dir)

    if not raw_dir.is_dir():
        print(f"Error: raw-dir '{raw_dir}' does not exist", file=sys.stderr)
        sys.exit(1)
    if not gt_dir.is_dir():
        print(f"Error: gt-dir '{gt_dir}' does not exist", file=sys.stderr)
        sys.exit(1)

    samples = discover_samples(raw_dir, gt_dir, template_dir, args.corpus)
    if not samples:
        print("No paired raw/GT samples found.", file=sys.stderr)
        sys.exit(1)

    print(f"Discovered {len(samples)} samples in corpus '{args.corpus}'")

    results, summary = process_corpus(
        samples,
        output_dir=output_dir,
        top_k=args.top_k,
        fuzzy_acceptance_threshold=args.fuzzy_threshold,
    )

    dump_json(output_dir / "block1_results.json", {
        "corpus": args.corpus,
        "results": results,
        "summary": summary,
    })

    matched = summary["gt_keys_matched"]
    total = summary["gt_keys_total"]
    pct = round(matched / total * 100, 1) if total else 0.0
    print(f"Done. {matched}/{total} GT keys matched ({pct}%)")
    print(f"Results saved to {output_dir}")


if __name__ == "__main__":
    main()
