"""Bridge between LLM-generated documents and Block 3 data structures.

Converts GeneratedDoc outputs into SkeletonRecord objects that Block 3's
``load_block2_skeletons()`` can consume, and ready-to-use outputs into
JSONL rows matching ``FilledSample.to_jsonl_record()`` format.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from pipeline.data_augmentation.block3.contracts import (
    PlaceholderEntry,
    SkeletonRecord,
)

from .contracts import GeneratedDoc


def skeleton_to_record(
    doc: GeneratedDoc,
    *,
    doc_id: str,
    corpus_name: str,
) -> SkeletonRecord:
    """Convert a parsed skeleton GeneratedDoc into a SkeletonRecord for Block 3.

    Mapping:
    - ``doc.skeleton_text``     -> ``SkeletonRecord.template_text``
    - ``doc.placeholder_meta``  -> ``SkeletonRecord.gt_placeholders``
    - ``skeleton_source``       = ``"llm_gen"``

    Placeholder occurrences are counted from the skeleton text.  Defaults are
    applied for fields the LLM META section doesn't provide (confidence=0.7,
    consistent=True, source="llm_gen").
    """
    template_text = doc.skeleton_text or ""

    # Count occurrences of each placeholder in the template
    occurrence_counts: Dict[str, int] = {}
    for name in re.findall(r"\{\{(\w+)\}\}", template_text):
        occurrence_counts[name] = occurrence_counts.get(name, 0) + 1

    gt_placeholders: Dict[str, PlaceholderEntry] = {}
    meta = doc.placeholder_meta or {}

    for name, info in meta.items():
        if not isinstance(info, dict):
            continue
        gt_placeholders[name] = PlaceholderEntry(
            name=name,
            source="llm_gen",
            value_type=str(info.get("value_type", "text")),
            description=str(info.get("description", "")),
            consistent=True,
            confidence=0.7,
            occurrences=occurrence_counts.get(name, 1),
            canonical_value=None,
            surface_examples=[],
            nullable=False,
            rules=[],
            provenance={"generator": "llm_gen", "mode": doc.mode, "model": doc.model},
            is_gt=True,
        )

    # Any placeholders found in skeleton but not in META get minimal entries
    for name, count in occurrence_counts.items():
        if name not in gt_placeholders:
            gt_placeholders[name] = PlaceholderEntry(
                name=name,
                source="llm_gen",
                value_type="text",
                description="",
                consistent=True,
                confidence=0.5,
                occurrences=count,
                is_gt=True,
                provenance={"generator": "llm_gen", "mode": doc.mode, "inferred": True},
            )

    # Build placeholder_map dict in the same format Block 2 writes to disk.
    # Block 2 serialises ``value_type`` under the key ``"type"`` (see
    # ``PlaceholderDetail.to_record()``), and Block 3's ``from_dict`` reads
    # ``data["type"]``.  Using ``__dict__`` would produce ``"value_type"``
    # which ``from_dict`` ignores, silently defaulting to ``"other"``.
    def _serialise_entry(e: PlaceholderEntry) -> Dict[str, Any]:
        d = dict(e.__dict__)
        d["type"] = d.pop("value_type")
        return d

    placeholder_map: Dict[str, Any] = {
        "gt_placeholders": {
            name: _serialise_entry(entry) for name, entry in gt_placeholders.items()
        },
        "non_gt_placeholders": {},
        "global_rules": [],
        "missing_target_keys": {},
        "skeleton_source": "llm_gen",
    }

    # Attach BOW seed values if available
    if doc.bow_values:
        placeholder_map["bow_seed_values"] = doc.bow_values

    return SkeletonRecord(
        doc_id=doc_id,
        corpus_name=corpus_name,
        skeleton_source="llm_gen",
        template_text=template_text,
        placeholder_map=placeholder_map,
        gt_placeholders=gt_placeholders,
        non_gt_placeholders={},
        missing_target_keys={},
        global_rules=[],
    )


def ready_to_jsonl_row(
    doc: GeneratedDoc,
    *,
    sample_id: int,
    corpus_name: str,
) -> Dict[str, Any]:
    """Convert a ready-to-use GeneratedDoc into a JSONL row.

    Format matches ``FilledSample.to_jsonl_record()``::

        {"input": <document text>, "output": <GT JSON string>, "_meta": {...}}
    """
    return {
        "input": doc.document_text or "",
        "output": json.dumps(doc.gt_json or {}, ensure_ascii=False),
        "_meta": {
            "template": f"{corpus_name}/llm_gen_{doc.mode}",
            "skeleton_source": "llm_gen",
            "sample_id": sample_id,
            "mode": doc.mode,
            "model": doc.model,
            "strategy": doc.strategy,
            "elapsed_s": doc.elapsed_s,
        },
    }


def write_skeletons_to_disk(
    skeletons: List[SkeletonRecord],
    output_dir: Path,
) -> Path:
    """Write skeletons as a Block 2-format directory structure.

    Creates the structure ``load_block2_skeletons()`` expects::

        output_dir/{corpus}/{doc_id}/template_v4.md
        output_dir/{corpus}/{doc_id}/placeholder_map.json

    Returns *output_dir* so the caller can pass it as ``block2_run_dir``
    to Block 3.
    """
    for skeleton in skeletons:
        doc_dir = output_dir / skeleton.corpus_name / skeleton.doc_id
        doc_dir.mkdir(parents=True, exist_ok=True)

        (doc_dir / "template_v4.md").write_text(
            skeleton.template_text, encoding="utf-8",
        )
        (doc_dir / "placeholder_map.json").write_text(
            json.dumps(skeleton.placeholder_map, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return output_dir
