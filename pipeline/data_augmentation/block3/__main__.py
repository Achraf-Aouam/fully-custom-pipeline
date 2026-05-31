"""CLI entry point for Block 3: Factory generation, filling, and validation.

Usage:
    python -m pipeline.data_augmentation.block3 --block2-run-dir <path> [options]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pipeline.data_augmentation.block3.contracts import Block3Config
from pipeline.data_augmentation.block3.pipeline import run_block3


def _bool_or_default(value: bool | None, default: bool) -> bool:
    return default if value is None else value


def build_parser() -> argparse.ArgumentParser:
    defaults = Block3Config()
    parser = argparse.ArgumentParser(description="Block 3: Factory Generation & Filling")
    parser.add_argument("--block2-run-dir", required=True, help="Path to Block 2 run directory")
    parser.add_argument("--corpora", default="order,invoice,vehicle", help="Comma-separated corpora")
    parser.add_argument("--samples-per-skeleton", type=int, default=defaults.samples_per_skeleton)
    parser.add_argument("--max-docs-per-corpus", type=int, default=None)
    parser.add_argument("--bow-model", default=defaults.bow_model)
    parser.add_argument("--codegen-model", default=defaults.codegen_model)
    parser.add_argument("--sandbox-policy", default=defaults.sandbox_policy, choices=["strict", "mostly_open"])
    parser.add_argument("--output-dir", default=defaults.output_dir)
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--resume-run-dir", default=None)
    parser.add_argument("--bow-max-retries", type=int, default=defaults.bow_max_retries)
    parser.add_argument("--bow-retry-backoff-s", type=float, default=defaults.bow_retry_backoff_s)
    parser.add_argument(
        "--render-surface-forms",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--apply-ocr-noise",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--ocr-noise-level", type=float, default=defaults.ocr_noise_level)
    parser.add_argument(
        "--per-occurrence-variation",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--apply-layout-perturbation",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--layout-perturbation-intensity",
        type=float,
        default=defaults.layout_perturbation_intensity,
    )
    parser.add_argument(
        "--field-aware-ocr-noise",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--batch-bow-calls",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--bow-prompt-path", default=None)
    parser.add_argument("--codegen-prompt-path", default=None)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--llm-max-workers", type=int, default=defaults.llm_max_workers,
                        help="Max parallel LLM calls (default: 1 = sequential)")
    return parser


def build_config_from_args(args: argparse.Namespace) -> Block3Config:
    defaults = Block3Config()
    corpora = tuple(corpus.strip() for corpus in args.corpora.split(",") if corpus.strip())
    return Block3Config(
        corpora=corpora,
        block2_run_dir=str(args.block2_run_dir),
        samples_per_skeleton=args.samples_per_skeleton,
        max_docs_per_corpus=args.max_docs_per_corpus,
        bow_model=args.bow_model,
        codegen_model=args.codegen_model,
        sandbox_policy=args.sandbox_policy,
        bow_max_retries=args.bow_max_retries,
        bow_retry_backoff_s=args.bow_retry_backoff_s,
        cache_enabled=not args.no_cache,
        render_surface_forms=_bool_or_default(
            args.render_surface_forms, defaults.render_surface_forms
        ),
        apply_ocr_noise=_bool_or_default(args.apply_ocr_noise, defaults.apply_ocr_noise),
        ocr_noise_level=args.ocr_noise_level,
        per_occurrence_variation=_bool_or_default(
            args.per_occurrence_variation, defaults.per_occurrence_variation
        ),
        apply_layout_perturbation=_bool_or_default(
            args.apply_layout_perturbation, defaults.apply_layout_perturbation
        ),
        layout_perturbation_intensity=args.layout_perturbation_intensity,
        field_aware_ocr_noise=_bool_or_default(
            args.field_aware_ocr_noise, defaults.field_aware_ocr_noise
        ),
        batch_bow_calls=_bool_or_default(
            args.batch_bow_calls, defaults.batch_bow_calls
        ),
        bow_prompt_path=args.bow_prompt_path,
        codegen_prompt_path=args.codegen_prompt_path,
        resume_run_dir=args.resume_run_dir,
        seed=args.seed,
        output_dir=args.output_dir,
        no_llm=args.no_llm,
        llm_max_workers=args.llm_max_workers,
    )


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    block2_dir = Path(args.block2_run_dir)
    if not block2_dir.is_dir():
        print(f"Error: block2-run-dir '{block2_dir}' not found", file=sys.stderr)
        sys.exit(1)

    args.block2_run_dir = str(block2_dir)
    config = build_config_from_args(args)

    corpora_str = ", ".join(config.corpora)
    print(f"Running Block 3 on corpora: {corpora_str}")
    print(f"Samples per skeleton: {config.samples_per_skeleton}")
    print(f"Run mode: {'validation' if config.no_llm else 'diversified'}")

    result = run_block3(config)

    summary = result["summary"]
    print(f"\nDone. Run saved to {result['run_dir']}")
    print(f"  Skeletons: {summary['total_skeletons']}")
    print(f"  Valid samples: {summary['total_valid']}")
    print(f"  Quarantined: {summary['total_quarantined']}")
    print(f"  Dataset rows: {summary['dataset_rows']}")


if __name__ == "__main__":
    main()
