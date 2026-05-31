"""CLI entry point for LLM-based document generation.

Usage:
    python -m pipeline.data_augmentation llm-gen [options]
"""
from __future__ import annotations

import argparse
import sys

from .contracts import LlmGenConfig
from .pipeline import run_llm_gen


def main() -> None:
    parser = argparse.ArgumentParser(
        description="LLM-based document and skeleton generation",
    )
    parser.add_argument(
        "--corpus",
        default="order,invoice",
        help="Comma-separated corpus names (default: order,invoice)",
    )
    parser.add_argument(
        "--model",
        default="google/gemini-3-flash-preview",
        help="LLM model identifier (default: google/gemini-3-flash-preview)",
    )
    parser.add_argument(
        "--strategy",
        choices=["A", "B"],
        default="A",
        help=(
            "Prompt strategy for ready-to-use modes: "
            "A = originals only, B = template+original pair (default: A)"
        ),
    )

    # Per-mode document counts
    mode_group = parser.add_argument_group(
        "per-mode document counts",
        "Number of documents to generate per corpus for each mode. Set to 0 to disable a mode.",
    )
    mode_group.add_argument(
        "--ready-similar",
        type=int,
        default=2,
        metavar="N",
        help="Mode 1 — similar ready-to-use docs (default: 2)",
    )
    mode_group.add_argument(
        "--skeleton-similar",
        type=int,
        default=3,
        metavar="N",
        help="Mode 2 — similar skeleton templates (default: 3)",
    )
    mode_group.add_argument(
        "--ready-novel",
        type=int,
        default=1,
        metavar="N",
        help="Mode 3 — novel ready-to-use docs (default: 1)",
    )
    mode_group.add_argument(
        "--skeleton-novel",
        type=int,
        default=2,
        metavar="N",
        help="Mode 4 — novel skeleton templates (default: 2)",
    )

    parser.add_argument(
        "--max-few-shot",
        type=int,
        default=3,
        help="Maximum few-shot examples to include in prompt (default: 3)",
    )
    parser.add_argument(
        "--source-data-dir",
        default=None,
        help="Directory with per-corpus few-shot source data (auto-detected if omitted)",
    )
    parser.add_argument(
        "--output-dir",
        default="output/augmentation/llm_gen",
        help="Output directory (default: output/augmentation/llm_gen)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    args = parser.parse_args()

    mode_counts = _build_mode_counts(
        args.ready_similar,
        args.skeleton_similar,
        args.ready_novel,
        args.skeleton_novel,
    )
    if not mode_counts:
        parser.error("All mode counts are 0 — nothing to generate")

    config = LlmGenConfig(
        corpora=tuple(c.strip() for c in args.corpus.split(",")),
        mode_counts=mode_counts,
        model=args.model,
        ready_strategy=args.strategy,
        max_few_shot=args.max_few_shot,
        source_data_dir=args.source_data_dir,
        output_dir=args.output_dir,
        seed=args.seed,
    )

    run_llm_gen(config)


def _build_mode_counts(
    ready_similar: int,
    skeleton_similar: int,
    ready_novel: int,
    skeleton_novel: int,
) -> tuple[tuple[str, int], ...]:
    """Build mode_counts tuple from individual per-mode counts, dropping zeros."""
    pairs = [
        ("mode1_similar_ready", ready_similar),
        ("mode2_similar_skeleton", skeleton_similar),
        ("mode3_novel_ready", ready_novel),
        ("mode4_novel_skeleton", skeleton_novel),
    ]
    return tuple((m, c) for m, c in pairs if c > 0)


if __name__ == "__main__":
    main()
