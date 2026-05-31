from __future__ import annotations

import argparse
import json

from auto_augment.block2.step_pipeline.contracts import Block2Config
from auto_augment.block2.step_pipeline.step01_io import parse_corpora_arg
from auto_augment.block2.step_pipeline.step08_pipeline import run_block2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Block 2 LLM-only placeholder inference pipeline"
    )
    parser.add_argument(
        "--corpora",
        type=str,
        default="order,invoice,vehicle",
        help="Comma-separated corpora list (order,invoice,vehicle)",
    )
    parser.add_argument(
        "--block1-results-path",
        type=str,
        default=None,
        help="Path to a Block 1 export json. Defaults to the latest available export.",
    )
    parser.add_argument(
        "--block1-run-dir",
        type=str,
        default=None,
        help="Optional Block 1 run dir containing block1_results.json.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-docs-per-corpus",
        type=int,
        default=None,
        help="Optional cap per corpus for fast experiments.",
    )
    parser.add_argument("--chunk-chars", type=int, default=2600)
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--disable-cloud-review", action="store_true")
    parser.add_argument("--disable-structured-extra-sweep", action="store_true")
    parser.add_argument("--use-local-extra-inference", action="store_true")
    parser.add_argument("--allow-review-extras", action="store_true")
    parser.add_argument("--no-write-artifacts", action="store_true")
    parser.add_argument("--disable-quality-report", action="store_true")
    parser.add_argument("--disable-failure-analysis", action="store_true")
    parser.add_argument("--disable-template-comparison", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--failure-low-confidence-threshold",
        type=float,
        default=0.6,
        help="Confidence threshold below which extras are emitted as failure slices.",
    )
    parser.add_argument(
        "--failure-vehicle-coverage-threshold",
        type=float,
        default=45.0,
        help="VEHICLE manual baseline coverage threshold for gap slices.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    corpora = parse_corpora_arg(args.corpora)

    config = Block2Config(
        corpora=corpora,
        block1_results_path=args.block1_results_path,
        block1_run_dir=args.block1_run_dir,
        no_llm=bool(args.no_llm),
        use_cloud_review=not bool(args.disable_cloud_review),
        use_structured_extra_sweep=not bool(args.disable_structured_extra_sweep),
        use_local_extra_inference=bool(args.use_local_extra_inference),
        allow_review_extra_placeholders=bool(args.allow_review_extras),
        max_docs_per_corpus=args.max_docs_per_corpus,
        chunk_chars=args.chunk_chars,
        seed=args.seed,
        write_artifacts=not bool(args.no_write_artifacts),
        quality_report_mode=not bool(args.disable_quality_report),
        failure_analysis_mode=not bool(args.disable_failure_analysis),
        compare_templates_mode=not bool(args.disable_template_comparison),
        failure_low_confidence_threshold=args.failure_low_confidence_threshold,
        failure_vehicle_coverage_threshold=args.failure_vehicle_coverage_threshold,
        verbose=not bool(args.quiet),
    )

    output = run_block2(config)
    print(json.dumps(output["summary"], ensure_ascii=False, indent=2))
    print(f"Run dir: {output['run_dir']}")


if __name__ == "__main__":
    main()
