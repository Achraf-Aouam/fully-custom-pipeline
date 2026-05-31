from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


Span = Tuple[int, int]


@dataclass(frozen=True)
class ProjectPaths:
    project_root: Path
    spec_path: Path
    order_dir: Path
    artifact_dir: Path
    v1_dir: Path
    log_dir: Path
    validation_dir: Path


@dataclass(frozen=True)
class SamplePaths:
    doc_id: str
    raw_path: Path
    gt_path: Path
    template_path: Optional[Path] = None
    corpus_name: str = "unknown"


@dataclass(frozen=True)
class LoadedSample:
    doc_id: str
    raw_path: Path
    gt_path: Path
    template_path: Path
    raw_text: str
    gt: Dict[str, Any]
    template_text: str


@dataclass
class MatchCandidate:
    strategy: str
    match_family: str
    score: float
    start: int
    end: int
    matched_text: str
    normalized_text: str
    reason: str
    accepted: bool = True
    occurrences: int = 1
    positions: List[Span] = field(default_factory=list)
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.positions:
            self.positions = [(self.start, self.end)]
        self.occurrences = len(self.positions)

    def to_record(self) -> Dict[str, Any]:
        return {
            "strategy": self.strategy,
            "match_family": self.match_family,
            "score": round(self.score, 2),
            "start": self.start,
            "end": self.end,
            "matched_text": self.matched_text,
            "normalized_text": self.normalized_text,
            "reason": self.reason,
            "accepted": self.accepted,
            "occurrences": self.occurrences,
            "positions": [
                {"start": start, "end": end} for start, end in self.positions
            ],
            "diagnostics": dict(self.diagnostics),
        }


@dataclass
class MatchDecision:
    key: str
    canonical_value: str
    chosen_candidate: Optional[MatchCandidate]
    all_candidates: List[MatchCandidate]
    positions: List[Span]
    occurrences: int
    unmatched_reason: Optional[str] = None

    @property
    def matched(self) -> bool:
        return self.chosen_candidate is not None

    def to_record(self) -> Dict[str, Any]:
        chosen_record = (
            self.chosen_candidate.to_record() if self.chosen_candidate else None
        )
        return {
            "key": self.key,
            "canonical_value": self.canonical_value,
            "matched": self.matched,
            "occurrences": self.occurrences,
            "positions": [
                {"start": start, "end": end} for start, end in self.positions
            ],
            "chosen_candidate": chosen_record,
            "all_candidates": [
                candidate.to_record() for candidate in self.all_candidates
            ],
            "unmatched_reason": self.unmatched_reason,
        }
