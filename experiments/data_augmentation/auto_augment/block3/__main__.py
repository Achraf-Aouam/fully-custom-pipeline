from __future__ import annotations

import argparse
import json

from auto_augment.block3.step_pipeline.contracts import Block3Config
from auto_augment.block3.step_pipeline.step01_io import parse_corpora_arg
from auto_augment.block3.step_pipeline.step08_pipeline import run_block3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Block 3 — Factory Generation & Template Filling"
    )
    parser.add_argument(
        "--corpora",
        type=str,
        default="order,invoice,vehicle",
        help="Comma-separated corpora list (order,invoice,vehicle)",
    )
    parser.add_argument(
        "--block2-run-dir",
        type=str,
        default=None,
        help="Path to a Block 2 run directory. Defaults to the latest available run.",
    )
    parser.add_argument(
        "--block1-run-dir",
        type=str,
        default=None,
        help="Optional Block 1 run directory for block1 skeletons.",
    )
    parser.add_argument(
        "--include-block1-skeletons",
        action="store_true",
        help="Also consume simpler block1 skeletons (GT-only placeholders).",
    )
    parser.add_argument(
        "--samples-per-skeleton",
        type=int,
        default=10,
        help="Number of filled samples to generate per skeleton template.",
    )
    parser.add_argument(
        "--max-docs-per-corpus",
        type=int,
        default=None,
        help="Optional cap per corpus for fast experiments.",
    )
    parser.add_argument(
        "--bow-model",
        type=str,
        default="lightning-ai/gpt-oss-20b",
        help="Model for bag-of-words generation.",
    )
    parser.add_argument(
        "--codegen-model",
        type=str,
        default="google/gemini-3.1-pro-preview",
        help="Model for Python code generation.",
    )
    parser.add_argument(
        "--sandbox-policy",
        type=str,
        default="mostly_open",
        choices=("mostly_open", "strict"),
        help="Sandbox policy for executing LLM-generated Python factories.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--no-write-artifacts", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    corpora = parse_corpora_arg(args.corpora)

    config = Block3Config(
        corpora=corpora,
        block2_run_dir=args.block2_run_dir,
        block1_run_dir=args.block1_run_dir,
        include_block1_skeletons=bool(args.include_block1_skeletons),
        samples_per_skeleton=args.samples_per_skeleton,
        max_docs_per_corpus=args.max_docs_per_corpus,
        bow_model=args.bow_model,
        codegen_model=args.codegen_model,
        sandbox_policy=args.sandbox_policy,
        seed=args.seed,
        no_llm=bool(args.no_llm),
        cache_enabled=not bool(args.no_cache),
        write_artifacts=not bool(args.no_write_artifacts),
        verbose=not bool(args.quiet),
    )

    output = run_block3(config)
    print(json.dumps(output["summary"], ensure_ascii=False, indent=2))
    print(f"Run dir: {output['run_dir']}")


if __name__ == "__main__":
    main()
