"""Top-level CLI entry point for the data augmentation pipeline.

Usage:
    python -m pipeline.data_augmentation prepare-seeds --bundle-path <path> --output-dir <path>
    python -m pipeline.data_augmentation block1 --raw-dir <path> --gt-dir <path>
    python -m pipeline.data_augmentation block2 --block1-results <path>
    python -m pipeline.data_augmentation block3 --block2-run-dir <path>
    python -m pipeline.data_augmentation llm-gen [options]
    python -m pipeline.data_augmentation run-all [--raw-dir <path> --gt-dir <path> | --bundle-path <path> | --db-path <path>]
"""
from __future__ import annotations

import sys


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(
            "Data Augmentation Pipeline\n"
            "\n"
            "Usage:\n"
            "  python -m pipeline.data_augmentation <block> [options]\n"
            "\n"
            "Blocks:\n"
            "  prepare-seeds  Convert a reviewed raw export bundle into Block 1 raw/gt seed folders\n"
            "  block1   GT reverse matching (OCR text -> template with placeholders)\n"
            "  block2   Template hardening and semantic review\n"
            "  block3   Factory generation, filling, and validation\n"
            "  llm-gen  LLM-based document/skeleton generation (4 modes, A/B strategies)\n"
            "  run-all  Unified pipeline with raw/gt, bundle, or DB input\n"
            "\n"
            "Run `python -m pipeline.data_augmentation <block> --help` for block-specific options."
        )
        sys.exit(0)

    block = sys.argv[1]
    sys.argv = [sys.argv[0]] + sys.argv[2:]  # strip the block argument

    if block in ("prepare-seeds", "prepare_seeds"):
        from pipeline.data_augmentation.prepare_seeds import main as prepare_seeds_main
        prepare_seeds_main()
    elif block == "block1":
        from pipeline.data_augmentation.block1.__main__ import main as block1_main
        block1_main()
    elif block == "block2":
        from pipeline.data_augmentation.block2.__main__ import main as block2_main
        block2_main()
    elif block == "block3":
        from pipeline.data_augmentation.block3.__main__ import main as block3_main
        block3_main()
    elif block in ("llm-gen", "llm_gen"):
        from pipeline.data_augmentation.llm_gen.__main__ import main as llm_gen_main
        llm_gen_main()
    elif block in ("run-all", "run_all"):
        from pipeline.data_augmentation.orchestrator import main as orchestrator_main
        orchestrator_main()
    else:
        print(
            f"Unknown block: {block}. "
            "Use prepare-seeds, block1, block2, block3, llm-gen, or run-all.",
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
