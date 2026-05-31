from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

from auto_augment.block2.step_pipeline.contracts import (
    ReplacementRecord,
    ReviewPolicyViolation,
    SemanticReviewOutput,
)
from auto_augment.block2.step_pipeline.json_parsing import parse_json_loose
from auto_augment.block2.step_pipeline.llm_clients import LightningChatClient
from auto_augment.block2.step_pipeline.prompting import load_prompt
from auto_augment.block2.step_pipeline.step02_obfuscation import (
    PLACEHOLDER_PATTERN,
    apply_spans,
    collect_literal_spans,
    placeholder_for,
)


DEFAULT_REVIEW_PROMPT = (
    "Review this obfuscated template chunk and refine non-GT placeholders only. "
    "Return strict JSON."
)


def chunk_text_by_lines(text: str, chunk_chars: int) -> List[str]:
    lines = text.splitlines(keepends=True)
    chunks: List[str] = []
    current: List[str] = []
    current_len = 0

    for line in lines:
        line_len = len(line)
        if current and current_len + line_len > chunk_chars:
            chunks.append("".join(current))
            current = [line]
            current_len = line_len
        else:
            current.append(line)
            current_len += line_len

    if current:
        chunks.append("".join(current))

    return chunks or [text]


def _sanitize_placeholder_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", name.strip().casefold())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned or "entity_extra"


def _existing_placeholder_names(text: str) -> set[str]:
    return {match.group(0)[2:-2] for match in PLACEHOLDER_PATTERN.finditer(text)}


def run_semantic_review(
    text: str,
    *,
    gt_keys: Sequence[str],
    no_llm: bool,
    use_cloud_review: bool,
    client: Optional[LightningChatClient],
    prompt_path,
    chunk_chars: int,
) -> SemanticReviewOutput:
    if no_llm or not use_cloud_review or client is None:
        return SemanticReviewOutput()

    prompt_template = load_prompt(prompt_path, DEFAULT_REVIEW_PROMPT)
    chunks = chunk_text_by_lines(text, chunk_chars)
    gt_keys_set = {key.casefold() for key in gt_keys}

    renames: Dict[str, str] = {}
    extras: List[Dict[str, Any]] = []
    rules: List[str] = []
    chunk_reports: List[Dict[str, Any]] = []
    ignored_gt_mutations: List[ReviewPolicyViolation] = []

    for index, chunk in enumerate(chunks, start=1):
        prompt = (
            prompt_template
            + "\n\nImmutable GT placeholders:\n"
            + ", ".join(sorted(gt_keys))
            + "\n\nTemplate chunk:\n"
            + chunk
        )
        try:
            response_text, meta = client.cloud_chat(prompt)
        except Exception as exc:  # pragma: no cover
            chunk_reports.append(
                {
                    "chunk_index": index,
                    "status": "error",
                    "error": str(exc),
                }
            )
            continue

        parsed = parse_json_loose(response_text, fallback={})
        if not isinstance(parsed, dict):
            chunk_reports.append(
                {
                    "chunk_index": index,
                    "status": "invalid_json",
                    "meta": meta.to_record(),
                }
            )
            continue

        rename_count = 0
        extra_count = 0

        for item in parsed.get("renames", []):
            if not isinstance(item, dict):
                continue
            old = _sanitize_placeholder_name(str(item.get("old", "")))
            new = _sanitize_placeholder_name(str(item.get("new", "")))
            reason = str(item.get("reason", "semantic_review")).strip()
            if not old or not new:
                continue
            if old in gt_keys_set or new in gt_keys_set:
                ignored_gt_mutations.append(
                    ReviewPolicyViolation(
                        violation_type="gt_rename_attempt",
                        placeholder=old,
                        attempted_value=new,
                        reason=reason or "GT placeholders are immutable",
                    )
                )
                continue
            renames[old] = new
            rename_count += 1

        for item in parsed.get("extra_placeholders", []):
            if not isinstance(item, dict):
                continue
            proposed_name = _sanitize_placeholder_name(str(item.get("name", "")))
            if proposed_name in gt_keys_set:
                ignored_gt_mutations.append(
                    ReviewPolicyViolation(
                        violation_type="gt_name_collision_attempt",
                        placeholder=proposed_name,
                        attempted_value=proposed_name,
                        reason="Cloud review proposed an extra placeholder using a GT key",
                    )
                )
                continue
            extras.append(item)
            extra_count += 1

        for item in parsed.get("rules", []):
            if isinstance(item, str) and item.strip():
                rules.append(item.strip())

        chunk_reports.append(
            {
                "chunk_index": index,
                "status": "ok",
                "meta": meta.to_record(),
                "renames": rename_count,
                "extras": extra_count,
            }
        )

    return SemanticReviewOutput(
        renames=renames,
        extra_placeholders=extras,
        global_rules=sorted(set(rules)),
        chunk_reports=chunk_reports,
        ignored_gt_mutations=ignored_gt_mutations,
    )


def _resolve_rename_collisions(
    renames: Dict[str, str],
    *,
    existing_names: set[str],
) -> Dict[str, str]:
    used_targets: Dict[str, int] = defaultdict(int)
    out: Dict[str, str] = {}
    seen = set(existing_names)

    for old, new in renames.items():
        base = new
        candidate = base
        while candidate in seen and candidate != old:
            used_targets[base] += 1
            candidate = f"{base}_{used_targets[base] + 1}"
        seen.add(candidate)
        out[old] = candidate

    return out


def apply_semantic_review(
    text: str,
    review: SemanticReviewOutput,
    *,
    gt_keys: Sequence[str],
    allow_extra_placeholders: bool = False,
) -> Tuple[str, Dict[str, str], List[ReplacementRecord], List[Dict[str, Any]]]:
    gt_keys_set = {key.casefold() for key in gt_keys}
    out = text
    existing_names = _existing_placeholder_names(text)
    effective_renames = _resolve_rename_collisions(
        {
            old: new
            for old, new in review.renames.items()
            if old.casefold() not in gt_keys_set and new.casefold() not in gt_keys_set
        },
        existing_names=existing_names,
    )

    for old_name, new_name in effective_renames.items():
        out = out.replace(placeholder_for(old_name), placeholder_for(new_name))

    new_records: List[ReplacementRecord] = []
    extra_details: List[Dict[str, Any]] = []
    final_names = _existing_placeholder_names(out)

    if not allow_extra_placeholders:
        return out, effective_renames, new_records, extra_details

    for item in review.extra_placeholders:
        text_value = str(item.get("text", "")).strip()
        if not text_value:
            continue

        base_name = _sanitize_placeholder_name(str(item.get("name", "entity_extra")))
        if base_name.casefold() in gt_keys_set:
            continue

        name = base_name
        counter = 2
        while name in final_names:
            name = f"{base_name}_{counter}"
            counter += 1
        final_names.add(name)

        token = placeholder_for(name)
        spans = collect_literal_spans(out, text_value, [])
        if not spans:
            continue

        out = apply_spans(out, spans, token)
        conf = float(item.get("confidence", 0.65))
        new_records.append(
            ReplacementRecord(
                key=name,
                placeholder=token,
                canonical_value=text_value,
                matched_text=text_value,
                strategy="semantic_review",
                confidence=conf,
                positions=list(spans),
                source_step="step04_semantic_review",
            )
        )
        extra_details.append(
            {
                "name": name,
                "type": str(item.get("type", "other")).strip().casefold() or "other",
                "description": str(
                    item.get("description", "review-proposed placeholder")
                ).strip(),
                "rules": [
                    str(rule).strip()
                    for rule in item.get("rules", [])
                    if isinstance(rule, str) and str(rule).strip()
                ],
                "confidence": conf,
                "source": "step04_semantic_review",
            }
        )

    return out, effective_renames, new_records, extra_details
