from __future__ import annotations

import enum
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class GenerationTier(str, enum.Enum):
    """Factory generation strategy for a placeholder."""

    HARDCODED = "hardcoded"
    BAG_OF_WORDS = "bag_of_words"
    CODE_GEN = "code_gen"
    PASSTHROUGH = "passthrough"


class ModelRole(str, enum.Enum):
    """Which LLM model to use for a given task."""

    GPT_OSS_20B = "lightning-ai/gpt-oss-20b"
    GEMINI_FLASH = "google/gemini-3-flash-preview"
    GEMINI_PRO = "google/gemini-3.1-pro-preview"


class SandboxPolicy(str, enum.Enum):
    """Sandbox policy for executing LLM-generated code."""

    STRICT = "strict"
    MOSTLY_OPEN = "mostly_open"


# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProjectPaths:
    project_root: Path
    block3_root: Path
    prompts_dir: Path
    artifact_dir: Path
    runs_dir: Path
    cache_dir: Path


# ---------------------------------------------------------------------------
# Skeleton loading
# ---------------------------------------------------------------------------


@dataclass
class PlaceholderEntry:
    """One placeholder from a placeholder_map.json."""

    name: str
    source: str  # "gt", "step03_local_llm", "step04_semantic_review", etc.
    value_type: str  # "date", "numeric", "organization", "code", etc.
    description: str
    consistent: bool
    confidence: float
    occurrences: int
    canonical_value: Optional[str] = None
    surface_examples: List[str] = field(default_factory=list)
    nullable: bool = False
    rules: List[str] = field(default_factory=list)
    provenance: Dict[str, Any] = field(default_factory=dict)
    is_gt: bool = False

    @classmethod
    def from_dict(cls, data: Dict[str, Any], *, is_gt: bool = False) -> "PlaceholderEntry":
        return cls(
            name=str(data.get("name", "")),
            source=str(data.get("source", "")),
            value_type=str(data.get("type", "other")),
            description=str(data.get("description", "")),
            consistent=bool(data.get("consistent", False)),
            confidence=float(data.get("confidence", 0.5)),
            occurrences=int(data.get("occurrences", 1)),
            canonical_value=data.get("canonical_value"),
            surface_examples=list(data.get("surface_examples", [])),
            nullable=bool(data.get("nullable", False)),
            rules=list(data.get("rules", [])),
            provenance=dict(data.get("provenance", {})),
            is_gt=is_gt,
        )


@dataclass
class SkeletonRecord:
    """A loaded skeleton: template text plus full placeholder metadata."""

    doc_id: str
    corpus_name: str
    skeleton_source: str  # "block1" or "block2"
    template_text: str
    placeholder_map: Dict[str, Any]  # raw JSON
    gt_placeholders: Dict[str, PlaceholderEntry] = field(default_factory=dict)
    non_gt_placeholders: Dict[str, PlaceholderEntry] = field(default_factory=dict)
    missing_target_keys: Dict[str, Any] = field(default_factory=dict)
    global_rules: List[str] = field(default_factory=list)

    @property
    def all_placeholders(self) -> Dict[str, PlaceholderEntry]:
        merged = dict(self.gt_placeholders)
        merged.update(self.non_gt_placeholders)
        return merged


# ---------------------------------------------------------------------------
# Factory specs
# ---------------------------------------------------------------------------


@dataclass
class FactorySpec:
    """Describes how to generate values for one placeholder (or a linked group)."""

    placeholder_name: str
    tier: GenerationTier
    value_type: str
    values: List[Any] = field(default_factory=list)  # for bag_of_words / hardcoded
    code: Optional[str] = None  # for code_gen
    linked_placeholders: List[str] = field(default_factory=list)
    linked_group_name: Optional[str] = None
    model_used: Optional[str] = None
    generation_note: str = ""
    fallback_used: bool = False
    provenance: Dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> Dict[str, Any]:
        return {
            "placeholder_name": self.placeholder_name,
            "tier": self.tier.value,
            "value_type": self.value_type,
            "values_count": len(self.values),
            "values_sample": self.values[:10] if self.values else [],
            "code": self.code,
            "linked_placeholders": self.linked_placeholders,
            "linked_group_name": self.linked_group_name,
            "model_used": self.model_used,
            "generation_note": self.generation_note,
            "fallback_used": self.fallback_used,
            "provenance": self.provenance,
        }


# ---------------------------------------------------------------------------
# Filled samples
# ---------------------------------------------------------------------------


@dataclass
class FilledSample:
    """One generated document — filled template + GT JSON."""

    sample_id: int
    skeleton_doc_id: str
    skeleton_source: str
    corpus_name: str
    filled_text: str
    gt_json: Dict[str, Any]
    non_gt_values: Dict[str, Any]  # for inspection
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_jsonl_record(self) -> Dict[str, Any]:
        import json

        return {
            "input": self.filled_text,
            "output": json.dumps(self.gt_json, ensure_ascii=False),
            "_meta": {
                "template": f"{self.corpus_name}/{self.skeleton_doc_id}",
                "skeleton_source": self.skeleton_source,
                "sample_id": self.sample_id,
                **self.meta,
            },
        }


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Block3Config:
    corpora: Sequence[str] = ("order", "invoice", "vehicle")
    block2_run_dir: Optional[str] = None
    block1_run_dir: Optional[str] = None
    include_block1_skeletons: bool = False
    samples_per_skeleton: int = 10
    max_docs_per_corpus: Optional[int] = None
    router_model: str = ModelRole.GPT_OSS_20B.value
    bow_model: str = ModelRole.GPT_OSS_20B.value
    codegen_model: str = ModelRole.GEMINI_PRO.value
    sandbox_policy: str = SandboxPolicy.MOSTLY_OPEN.value
    sandbox_timeout_s: int = 5
    sandbox_max_retries: int = 2
    cache_enabled: bool = True
    seed: int = 42
    write_artifacts: bool = True
    verbose: bool = True
    no_llm: bool = False


# ---------------------------------------------------------------------------
# Prompt version tracking
# ---------------------------------------------------------------------------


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
