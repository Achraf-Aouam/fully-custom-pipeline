from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from auto_augment.block3.step_pipeline.contracts import FactorySpec, GenerationTier


CACHE_SCHEMA_VERSION = "block3_factory_cache_v2"


@dataclass(frozen=True)
class CacheContext:
    requested_model: str
    no_llm: bool
    generation_tier: str
    group_signature: str
    prompt_version: str
    sandbox_policy: str
    cache_schema_version: str = CACHE_SCHEMA_VERSION

    def to_payload(self) -> dict[str, object]:
        return {
            "requested_model": self.requested_model,
            "no_llm": self.no_llm,
            "generation_tier": self.generation_tier,
            "group_signature": self.group_signature,
            "prompt_version": self.prompt_version,
            "sandbox_policy": self.sandbox_policy,
            "cache_schema_version": self.cache_schema_version,
        }


def build_cache_key(
    placeholder_name: str,
    value_type: str,
    rules: list[str],
    description: str,
    context: CacheContext,
) -> str:
    """Build a deterministic cache key from placeholder and execution context."""
    payload = json.dumps(
        {
            "name": placeholder_name,
            "type": value_type,
            "rules": sorted(rules),
            "description_hash": hashlib.md5(
                description.encode("utf-8")
            ).hexdigest()[:8],
            "context": context.to_payload(),
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class FactoryCache:
    """Simple JSON-file cache for generated factories."""

    def __init__(self, cache_dir: Path, *, enabled: bool = True) -> None:
        self.cache_dir = cache_dir
        self.enabled = enabled
        if enabled:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _path_for(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def get(
        self,
        placeholder_name: str,
        value_type: str,
        rules: list[str],
        description: str,
        context: CacheContext,
    ) -> Optional[FactorySpec]:
        """Look up a cached factory. Returns None on miss."""
        if not self.enabled:
            return None
        key = build_cache_key(
            placeholder_name, value_type, rules, description, context
        )
        path = self._path_for(key)
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            factory = FactorySpec(
                placeholder_name=data.get("placeholder_name", placeholder_name),
                tier=GenerationTier(data.get("tier", "bag_of_words")),
                value_type=data.get("value_type", value_type),
                values=list(data.get("values", [])),
                code=data.get("code"),
                linked_placeholders=list(data.get("linked_placeholders", [])),
                linked_group_name=data.get("linked_group_name"),
                model_used=data.get("model_used"),
                generation_note=data.get("generation_note", "from cache"),
                fallback_used=bool(data.get("fallback_used", False)),
                provenance=dict(data.get("provenance", {})),
            )
            cache_meta = dict(factory.provenance.get("cache", {}))
            cache_meta.update(
                {
                    "status": "hit",
                    "key": key,
                    "context": context.to_payload(),
                }
            )
            factory.provenance["source"] = "cache"
            factory.provenance["cache"] = cache_meta
            return factory
        except (json.JSONDecodeError, KeyError, ValueError):
            return None

    def put(
        self,
        factory: FactorySpec,
        *,
        value_type: str,
        rules: list[str],
        description: str,
        context: CacheContext,
    ) -> str:
        """Store a factory in the cache and return the cache key used."""
        key = build_cache_key(
            factory.placeholder_name, value_type, rules, description, context
        )
        if not self.enabled:
            return key
        path = self._path_for(key)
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
            "provenance": factory.provenance,
        }
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return key

    def clear(self) -> int:
        """Remove all cached factories. Returns count deleted."""
        if not self.cache_dir.is_dir():
            return 0
        count = 0
        for cache_file in self.cache_dir.glob("*.json"):
            cache_file.unlink()
            count += 1
        return count
