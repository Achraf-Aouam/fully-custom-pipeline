from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Sequence

from auto_augment.block3.step_pipeline.contracts import PromptVersion


def load_prompt(path: Path) -> str:
    """Read a prompt template file and return its text."""
    return path.read_text(encoding="utf-8")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def collect_prompt_versions(
    prompt_files: Dict[str, Path],
) -> list[PromptVersion]:
    """Build a list of PromptVersion records from a step→path mapping."""
    versions: list[PromptVersion] = []
    for step, path in sorted(prompt_files.items()):
        if path.is_file():
            content = path.read_text(encoding="utf-8")
            versions.append(
                PromptVersion(step=step, file_path=path, sha256=_sha256(content))
            )
    return versions


def prompt_version_map(prompt_files: Dict[str, Path]) -> Dict[str, str]:
    """Build a step -> prompt sha map for cache/provenance tracking."""
    return {item.step: item.sha256 for item in collect_prompt_versions(prompt_files)}
