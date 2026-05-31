from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from pipeline.data_augmentation.block3.contracts import FactorySpec, GenerationTier


@dataclass(frozen=True)
class CacheContext:
    model: str
    tier: str
    sandbox_policy: str
    prompt_sha256: str


def build_cache_key(
    placeholder_name: str,
    value_type: str,
    canonical_value: Optional[str],
    context: CacheContext,
    *,
    description: str = "",
    rules_text: str = "",
    corpus_name: str = "",
) -> str:
    parts = [
        placeholder_name, value_type, canonical_value or "",
        context.model, context.tier, context.sandbox_policy, context.prompt_sha256,
        description, rules_text, corpus_name,
    ]
    raw = "|".join(parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


class FactoryCache:
    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _path_for(self, cache_key: str) -> Path:
        return self.cache_dir / f"{cache_key}.json"

    def get(self, cache_key: str) -> Optional[FactorySpec]:
        path = self._path_for(cache_key)
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return FactorySpec(
                placeholder_name=data["placeholder_name"],
                tier=GenerationTier(data["tier"]),
                value_type=data["value_type"],
                values=data.get("values", []),
                code=data.get("code"),
                linked_placeholders=data.get("linked_placeholders", []),
                linked_group_name=data.get("linked_group_name"),
                model_used=data.get("model_used"),
                generation_note=data.get("generation_note", ""),
                fallback_used=data.get("fallback_used", False),
                provenance={"cache_hit": True, "cache_key": cache_key},
            )
        except (json.JSONDecodeError, KeyError, ValueError):
            return None

    def put(self, cache_key: str, factory: FactorySpec) -> None:
        data = {
            "placeholder_name": factory.placeholder_name,
            "tier": factory.tier.value,
            "value_type": factory.value_type,
            "values": factory.values,
            "code": factory.code,
            "linked_placeholders": factory.linked_placeholders,
            "linked_group_name": factory.linked_group_name,
            "model_used": factory.model_used,
            "generation_note": factory.generation_note,
            "fallback_used": factory.fallback_used,
        }
        path = self._path_for(cache_key)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def clear(self) -> int:
        count = 0
        for path in self.cache_dir.glob("*.json"):
            path.unlink()
            count += 1
        return count
