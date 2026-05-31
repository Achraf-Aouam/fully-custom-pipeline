"""Data contracts for LLM-based document generation."""
from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


class LlmGenMode(str, enum.Enum):
    SIMILAR_READY = "mode1_similar_ready"
    SIMILAR_SKELETON = "mode2_similar_skeleton"
    NOVEL_READY = "mode3_novel_ready"
    NOVEL_SKELETON = "mode4_novel_skeleton"


READY_MODES = {LlmGenMode.SIMILAR_READY, LlmGenMode.NOVEL_READY}
SKELETON_MODES = {LlmGenMode.SIMILAR_SKELETON, LlmGenMode.NOVEL_SKELETON}


@dataclass(frozen=True)
class LlmGenConfig:
    """Configuration for LLM-based document generation.

    ``mode_counts`` maps each mode string to the number of documents to
    generate per corpus.  Modes with count 0 are skipped.
    """

    corpora: Sequence[str] = ("order", "invoice")
    # Per-mode doc counts — tuple of (mode, count) pairs.
    # Only modes with count > 0 are executed.
    mode_counts: Tuple[Tuple[str, int], ...] = (
        ("mode1_similar_ready", 2),
        ("mode2_similar_skeleton", 3),
        ("mode3_novel_ready", 1),
        ("mode4_novel_skeleton", 2),
    )
    model: str = "google/gemini-3-flash-preview"
    ready_strategy: str = "A"
    max_few_shot: int = 3
    source_data_dir: Optional[str] = None
    output_dir: str = "output/augmentation/llm_gen"
    seed: int = 42


@dataclass
class GeneratedDoc:
    """Intermediate representation of a single LLM-generated document."""

    mode: str
    model: str
    corpus: str
    doc_index: int
    strategy: str
    raw_response: str
    elapsed_s: float
    prompt_chars: int
    response_chars: int
    # Filled after parsing
    document_text: Optional[str] = None
    gt_json: Optional[Dict[str, Any]] = None
    skeleton_text: Optional[str] = None
    placeholder_meta: Optional[Dict[str, Any]] = None
    bow_values: Optional[Dict[str, List[str]]] = None
    parse_ok: bool = False
    placeholder_contamination: bool = False
    contaminated_placeholders: List[str] = field(default_factory=list)
    notes: str = ""
