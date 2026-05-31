from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Iterable, List

from auto_augment.block2.step_pipeline.contracts import PromptVersion


def load_prompt(path: Path, default_text: str) -> str:
    if path.exists():
        return path.read_text(encoding="utf-8")
    return default_text


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def collect_prompt_versions(prompt_files: Dict[str, Path]) -> List[PromptVersion]:
    versions: List[PromptVersion] = []
    for step, path in sorted(prompt_files.items()):
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        versions.append(
            PromptVersion(step=step, file_path=path, sha256=sha256_text(text))
        )
    return versions
