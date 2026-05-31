from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


Span = Tuple[int, int]


@dataclass(frozen=True)
class Block2Config:
    corpora: Sequence[str] = ("order", "invoice", "vehicle")
    block1_results_path: Optional[str] = None
    no_llm: bool = False
    use_cloud_review: bool = True
    use_structured_extra_sweep: bool = True
    use_local_extra_inference: bool = False
    allow_review_extra_placeholders: bool = False
    sync_placeholder_map_with_final_template: bool = True
    review_consistency_fallback: bool = True
    max_docs_per_corpus: Optional[int] = None
    chunk_chars: int = 2600
    llm_max_workers: int = 1
    semantic_review_prompt_path: Optional[str] = None
    seed: int = 42
    output_dir: str = "output/augmentation/block2"
    verbose: bool = True


@dataclass(frozen=True)
class Block1Record:
    doc_id: str
    corpus_name: str
    raw_text: str
    gt: Dict[str, Any]
    block1_template_text: str
    manual_template_text: str
    block1_unmatched_keys: List[str]
    block1_unmatched_reasons: Dict[str, str]
    block1_validation: Dict[str, Any]
    source_record: Dict[str, Any]


@dataclass
class ReplacementRecord:
    key: str
    placeholder: str
    canonical_value: str
    matched_text: str
    strategy: str
    confidence: float
    positions: List[Span] = field(default_factory=list)
    source_step: str = "step03_local_llm"

    @property
    def occurrences(self) -> int:
        return len(self.positions)

    def to_record(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "placeholder": self.placeholder,
            "canonical_value": self.canonical_value,
            "matched_text": self.matched_text,
            "strategy": self.strategy,
            "confidence": round(float(self.confidence), 3),
            "occurrences": self.occurrences,
            "positions": [
                {"start": start, "end": end} for start, end in self.positions
            ],
            "source_step": self.source_step,
        }


@dataclass
class MissingKeyInference:
    key: str
    proposed_text: Optional[str]
    confidence: float
    provider: str
    reason: str = ""
    source_step: str = "step03_local_llm"

    def matched(self) -> bool:
        return bool(self.proposed_text)

    def to_record(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "proposed_text": self.proposed_text,
            "confidence": round(float(self.confidence), 3),
            "provider": self.provider,
            "reason": self.reason,
            "source_step": self.source_step,
        }


@dataclass
class ExtraPlaceholderInference:
    text: str
    name: str
    value_type: str
    confidence: float
    description: str
    rules: List[str] = field(default_factory=list)
    reason: str = ""
    provider: str = "local_llm"
    source_step: str = "step03_local_llm"

    def to_record(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "name": self.name,
            "type": self.value_type,
            "confidence": round(float(self.confidence), 3),
            "description": self.description,
            "rules": list(self.rules),
            "reason": self.reason,
            "provider": self.provider,
            "source_step": self.source_step,
        }


@dataclass
class PlaceholderDetail:
    name: str
    source: str
    value_type: str
    description: str
    consistent: bool
    confidence: float
    occurrences: int
    spans: List[Span] = field(default_factory=list)
    canonical_value: Optional[str] = None
    surface_examples: List[str] = field(default_factory=list)
    nullable: bool = False
    rules: List[str] = field(default_factory=list)
    provenance: Dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "source": self.source,
            "type": self.value_type,
            "description": self.description,
            "consistent": self.consistent,
            "confidence": round(float(self.confidence), 3),
            "occurrences": int(self.occurrences),
            "spans": [{"start": s, "end": e} for s, e in self.spans],
            "canonical_value": self.canonical_value,
            "surface_examples": list(self.surface_examples),
            "nullable": bool(self.nullable),
            "rules": list(self.rules),
            "provenance": dict(self.provenance),
        }


@dataclass
class SemanticReviewOutput:
    renames: Dict[str, str] = field(default_factory=dict)
    extra_placeholders: List[Dict[str, Any]] = field(default_factory=list)
    global_rules: List[str] = field(default_factory=list)
    chunk_reports: List[Dict[str, Any]] = field(default_factory=list)

    def to_record(self) -> Dict[str, Any]:
        return {
            "renames": dict(self.renames),
            "extra_placeholders": list(self.extra_placeholders),
            "global_rules": list(self.global_rules),
            "chunk_reports": list(self.chunk_reports),
        }
