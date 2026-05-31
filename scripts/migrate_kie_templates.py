"""
Migration script: extract KIE templates from preset configs and store them
in the SQLite JobStore.
"""

from __future__ import annotations

import argparse
import json
from typing import Callable, Iterable

from configs.config_loader import ConfigLoader
from pipeline.core.job_store import JobStore


DEFAULT_DB_PATH = "output/pipeline_jobs.db"


def _sanitize_force_prompt(force_prompt):
    if not isinstance(force_prompt, dict):
        return None

    sanitized = {
        k: v
        for k, v in force_prompt.items()
        if not callable(v) and k != "user_prompt_builder"
    }

    user_prompt_template = sanitized.get("user_prompt_template")
    if not user_prompt_template:
        builder = force_prompt.get("user_prompt_builder")
        if callable(builder):
            try:
                user_prompt_template = builder("{document_content}")
            except Exception:
                user_prompt_template = None
        if user_prompt_template:
            sanitized["user_prompt_template"] = user_prompt_template

    if not sanitized:
        return None
    try:
        json.dumps(sanitized)
    except TypeError:
        return None
    return sanitized


def extract_kie_template(config):
    key_info = config["key_info"]
    return {
        "system_prompt": key_info.system_prompt,
        "extraction_keys": key_info.extraction_keys,
        "validation_rules": key_info.validation_rules,
        "regex_patterns": key_info.regex_patterns,
        "regex_descriptions": key_info.regex_descriptions,
        "force_prompt": _sanitize_force_prompt(key_info.force_prompt),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Migrate built-in KIE presets into the SQLite template store.",
    )
    parser.add_argument(
        "--db-path",
        default=DEFAULT_DB_PATH,
        help=f"Target SQLite DB path (default: {DEFAULT_DB_PATH})",
    )
    return parser


def migrate_templates(
    db_path: str,
    presets: Iterable[tuple[str, Callable[[], dict]]] | None = None,
) -> tuple[list[str], list[tuple[str, str]]]:
    store = JobStore(db_path)
    saved = []
    failed = []
    preset_items = presets if presets is not None else ConfigLoader.PRESET_MAP.items()

    for name, preset in preset_items:
        try:
            config = preset()
            template = extract_kie_template(config)
            store.save_kie_template(
                name=name,
                description=f"Migrated from preset: {name}",
                **template,
            )
            saved.append(name)
        except Exception as exc:
            failed.append((name, str(exc)))

    return saved, failed


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    saved, failed = migrate_templates(args.db_path)
    print(f"Saved {len(saved)} KIE templates: {', '.join(saved)}")
    if failed:
        names = ", ".join(name for name, _ in failed)
        print(f"Skipped {len(failed)} presets due to errors: {names}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
