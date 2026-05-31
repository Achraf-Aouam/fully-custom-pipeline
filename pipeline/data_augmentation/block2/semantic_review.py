from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pipeline.data_augmentation.block2.contracts import SemanticReviewOutput, Span
from pipeline.data_augmentation.block2.obfuscation import PLACEHOLDER_PATTERN
from pipeline.data_augmentation.llm_client import LLMClient
from pipeline.data_augmentation.json_utils import parse_json_loose
from pipeline.data_augmentation.prompt_utils import load_prompt


def chunk_text_by_lines(text: str, chunk_chars: int = 2600) -> List[str]:
    lines = text.splitlines(keepends=True)
    chunks: List[str] = []
    current: List[str] = []
    current_len = 0
    for line in lines:
        if current_len + len(line) > chunk_chars and current:
            chunks.append("".join(current))
            current = []
            current_len = 0
        current.append(line)
        current_len += len(line)
    if current:
        chunks.append("".join(current))
    return chunks


def _existing_placeholder_names(text: str) -> set[str]:
    return {m.group(0).strip("{}") for m in PLACEHOLDER_PATTERN.finditer(text)}


def _sanitize_placeholder_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", name.strip())


def _review_single_chunk(
    chunk: str,
    chunk_index: int,
    total_chunks: int,
    *,
    prompt_template: str,
    gt_keys: Sequence[str],
    existing_names: set,
    client: LLMClient,
) -> Optional[Tuple[int, Dict[str, Any]]]:
    """Process one chunk and return (chunk_index, {parsed, meta}) or None on failure."""
    if total_chunks > 1:
        print(f"           chunk {chunk_index + 1}/{total_chunks}", flush=True)
    prompt = prompt_template.replace("{{CHUNK}}", chunk)
    prompt = prompt.replace("{{GT_KEYS}}", ", ".join(gt_keys))
    prompt = prompt.replace("{{EXISTING_PLACEHOLDERS}}", ", ".join(sorted(existing_names)))
    try:
        response_text, meta = client.cloud_chat(prompt)
    except Exception:
        return None
    parsed = parse_json_loose(response_text, fallback={})
    if not isinstance(parsed, dict):
        return None
    return (chunk_index, {"parsed": parsed, "meta": meta})


def run_semantic_review(
    template_text: str,
    *,
    gt_keys: Sequence[str],
    client: LLMClient,
    prompt_path: Path,
    chunk_chars: int = 2600,
    allow_extras: bool = False,
    max_workers: int = 1,
) -> SemanticReviewOutput:
    prompt_template = load_prompt(prompt_path)
    if not prompt_template:
        return SemanticReviewOutput()

    existing_names = _existing_placeholder_names(template_text)
    gt_key_set = {k.casefold() for k in gt_keys}
    chunks = chunk_text_by_lines(template_text, chunk_chars)

    output = SemanticReviewOutput()
    total_chunks = len(chunks)

    # Dispatch chunk processing
    chunk_results: List[Tuple[int, Dict[str, Any]]] = []
    effective_workers = min(max_workers, total_chunks) if max_workers > 1 else 1

    if effective_workers <= 1:
        for i, chunk in enumerate(chunks):
            result = _review_single_chunk(
                chunk, i, total_chunks,
                prompt_template=prompt_template,
                gt_keys=gt_keys,
                existing_names=existing_names,
                client=client,
            )
            if result is not None:
                chunk_results.append(result)
    else:
        with ThreadPoolExecutor(max_workers=effective_workers) as executor:
            futures = {
                executor.submit(
                    _review_single_chunk,
                    chunk, i, total_chunks,
                    prompt_template=prompt_template,
                    gt_keys=gt_keys,
                    existing_names=existing_names,
                    client=client,
                ): i
                for i, chunk in enumerate(chunks)
            }
            for future in as_completed(futures):
                result = future.result()
                if result is not None:
                    chunk_results.append(result)

    # Merge results in chunk order for determinism
    chunk_results.sort(key=lambda r: r[0])

    for chunk_index, data in chunk_results:
        parsed = data["parsed"]
        meta = data["meta"]
        chunk_report: Dict[str, Any] = {"chunk_index": chunk_index, "meta": meta.to_record()}

        renames = parsed.get("renames", {})
        if isinstance(renames, dict):
            for old_name, new_name in renames.items():
                if old_name.casefold() in gt_key_set:
                    continue
                new_name = _sanitize_placeholder_name(new_name)
                if new_name and old_name in existing_names:
                    output.renames[old_name] = new_name

        if allow_extras:
            extras = parsed.get("extra_placeholders", [])
            if isinstance(extras, list):
                output.extra_placeholders.extend(extras)

        rules = parsed.get("rules", [])
        if isinstance(rules, list):
            output.global_rules.extend(str(r) for r in rules)

        output.chunk_reports.append(chunk_report)

    return output


def apply_semantic_review(
    text: str,
    review: SemanticReviewOutput,
    *,
    gt_keys: Sequence[str],
) -> str:
    gt_key_set = {k.casefold() for k in gt_keys}
    out = text
    for old_name, new_name in review.renames.items():
        if old_name.casefold() in gt_key_set:
            continue
        out = out.replace(f"{{{{{old_name}}}}}", f"{{{{{new_name}}}}}")
    return out
