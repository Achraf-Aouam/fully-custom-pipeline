from __future__ import annotations

import enum
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


class GenerationTier(str, enum.Enum):
    HARDCODED = "hardcoded"
    BAG_OF_WORDS = "bag_of_words"
    CODE_GEN = "code_gen"
    PASSTHROUGH = "passthrough"


class SandboxPolicy(str, enum.Enum):
    STRICT = "strict"
    MOSTLY_OPEN = "mostly_open"


@dataclass
class PlaceholderEntry:
    name: str
    source: str
    value_type: str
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
    def from_dict(cls, data: Dict[str, Any], *, is_gt: bool = False) -> PlaceholderEntry:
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
    doc_id: str
    corpus_name: str
    skeleton_source: str
    template_text: str
    placeholder_map: Dict[str, Any]
    gt_placeholders: Dict[str, PlaceholderEntry] = field(default_factory=dict)
    non_gt_placeholders: Dict[str, PlaceholderEntry] = field(default_factory=dict)
    missing_target_keys: Dict[str, Any] = field(default_factory=dict)
    global_rules: List[str] = field(default_factory=list)

    @property
    def all_placeholders(self) -> Dict[str, PlaceholderEntry]:
        merged = dict(self.gt_placeholders)
        merged.update(self.non_gt_placeholders)
        return merged


@dataclass
class FactorySpec:
    placeholder_name: str
    tier: GenerationTier
    value_type: str
    values: List[Any] = field(default_factory=list)
    code: Optional[str] = None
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


@dataclass
class FilledSample:
    sample_id: int
    skeleton_doc_id: str
    skeleton_source: str
    corpus_name: str
    filled_text: str
    gt_json: Dict[str, Any]
    non_gt_values: Dict[str, Any]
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


@dataclass(frozen=True)
class Block3Config:
    corpora: Sequence[str] = ("order", "invoice", "vehicle")
    block2_run_dir: Optional[str] = None
    block1_run_dir: Optional[str] = None
    include_block1_skeletons: bool = False
    samples_per_skeleton: int = 10
    max_docs_per_corpus: Optional[int] = None
    bow_model: str = "lightning-ai/gpt-oss-20b"
    codegen_model: str = "google/gemini-3.1-pro-preview"
    sandbox_policy: str = SandboxPolicy.MOSTLY_OPEN.value
    sandbox_timeout_s: int = 10
    sandbox_max_retries: int = 2
    bow_max_retries: int = 2
    bow_retry_backoff_s: float = 1.5
    cache_enabled: bool = True
    synthesize_missing_placeholders: bool = True
    use_fallback_factories: bool = True
    render_surface_forms: bool = True
    apply_ocr_noise: bool = False
    ocr_noise_level: float = 0.02
    per_occurrence_variation: bool = True
    apply_layout_perturbation: bool = False
    layout_perturbation_intensity: float = 0.3
    field_aware_ocr_noise: bool = False
    batch_bow_calls: bool = False
    bow_prompt_path: Optional[str] = None
    codegen_prompt_path: Optional[str] = None
    resume_run_dir: Optional[str] = None
    tier_override_rules: Tuple[Dict[str, Any], ...] = ()
    seed: int = 42
    output_dir: str = "output/augmentation/block3"
    verbose: bool = True
    no_llm: bool = False
    llm_max_workers: int = 1
