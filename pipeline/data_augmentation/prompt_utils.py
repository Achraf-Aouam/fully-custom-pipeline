from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class PromptVersion:
    step: str
    file_path: Path
    sha256: str

    def to_record(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "file": str(self.file_path),
            "sha256": self.sha256,
        }


def load_prompt(path: Path, default: str = "") -> str:
    if path.is_file():
        return path.read_text(encoding="utf-8")
    return default


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def collect_prompt_versions(prompt_files: Dict[str, Path]) -> List[PromptVersion]:
    versions: List[PromptVersion] = []
    for step, path in prompt_files.items():
        content = load_prompt(path)
        versions.append(
            PromptVersion(step=step, file_path=path, sha256=sha256_text(content))
        )
    return versions
