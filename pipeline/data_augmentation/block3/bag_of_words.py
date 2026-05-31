from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

from pipeline.data_augmentation.block3.contracts import (
    FactorySpec,
    GenerationTier,
    PlaceholderEntry,
)
from pipeline.data_augmentation.llm_client import LLMClient
from pipeline.data_augmentation.json_utils import parse_json_loose
from pipeline.data_augmentation.prompt_utils import load_prompt


def build_bag_of_words_prompt(
    entry: PlaceholderEntry,
    *,
    prompt_template: str,
    n_values: int = 50,
    corpus_name: str = "",
) -> str:
    prompt = prompt_template.replace("{{NAME}}", entry.name)
    prompt = prompt.replace("{{TYPE}}", entry.value_type)
    prompt = prompt.replace("{{DESCRIPTION}}", entry.description)
    prompt = prompt.replace("{{N_VALUES}}", str(n_values))
    prompt = prompt.replace("{{CORPUS_NAME}}", corpus_name or "business")
    canonical = entry.canonical_value or ""
    prompt = prompt.replace("{{CANONICAL}}", canonical)
    examples = ", ".join(entry.surface_examples[:3]) if entry.surface_examples else canonical
    prompt = prompt.replace("{{EXAMPLES}}", examples)
    rules_text = "; ".join(entry.rules) if entry.rules else "None"
    prompt = prompt.replace("{{RULES}}", rules_text)
    return prompt


def generate_bag_of_words(
    entry: PlaceholderEntry,
    *,
    client: LLMClient,
    model: str,
    prompt_template: str,
    n_values: int = 50,
    max_retries: int = 0,
    retry_backoff_s: float = 0.0,
    corpus_name: str = "",
) -> Tuple[FactorySpec, Dict[str, Any]]:
    prompt = build_bag_of_words_prompt(
        entry, prompt_template=prompt_template, n_values=n_values,
        corpus_name=corpus_name,
    )
    values: List[str] = []
    attempts: List[Dict[str, Any]] = []
    last_error = ""

    canonical_str = repr(str(entry.canonical_value)[:50]) if entry.canonical_value else "(none)"
    print(
        f"           BOW [{entry.name}]  type={entry.value_type}"
        f"  canonical={canonical_str}",
        flush=True,
    )

    for attempt in range(max_retries + 1):
        attempt_record: Dict[str, Any] = {"attempt": attempt + 1}
        try:
            response_text, meta = client.chat_with_model(model, prompt)
            parsed = parse_json_loose(response_text, fallback=[])
            if isinstance(parsed, list):
                values = list(dict.fromkeys(str(v) for v in parsed if v))
            elif isinstance(parsed, dict) and "values" in parsed:
                values = list(dict.fromkeys(str(v) for v in parsed["values"] if v))
            else:
                values = []
            attempt_record.update({
                "elapsed_s": round(meta.elapsed_s, 3),
                "prompt_chars": meta.prompt_chars,
                "response_chars": meta.response_chars,
                "parsed_value_count": len(values),
            })
            attempts.append(attempt_record)
            if values:
                preview = values[:6]
                print(
                    f"             -> {len(values)} values: {preview}",
                    flush=True,
                )
                break
            last_error = "empty_or_invalid_values"
        except Exception as exc:
            last_error = str(exc)
            attempt_record["error"] = last_error
            attempts.append(attempt_record)
        if attempt < max_retries and retry_backoff_s > 0:
            time.sleep(retry_backoff_s * (attempt + 1))

    if not values and entry.canonical_value:
        values = [entry.canonical_value]

    factory = FactorySpec(
        placeholder_name=entry.name,
        tier=GenerationTier.BAG_OF_WORDS,
        value_type=entry.value_type,
        values=values,
        model_used=model,
        generation_note=f"Bag-of-words factory ({len(values)} values)",
        fallback_used=len(values) <= 1,
    )
    stats = {
        "attempt_count": len(attempts),
        "attempts": attempts,
        "fallback_reason": last_error if factory.fallback_used else None,
    }
    return factory, stats


def generate_bag_of_words_batch(
    entries: Dict[str, PlaceholderEntry],
    *,
    client: LLMClient,
    model: str,
    prompt_path: Path,
    n_values: int = 50,
    max_retries: int = 0,
    retry_backoff_s: float = 0.0,
    max_workers: int = 1,
    corpus_name: str = "",
    bow_seed_values: Optional[Dict[str, List[str]]] = None,
) -> Tuple[Dict[str, FactorySpec], Dict[str, Dict[str, Any]]]:
    factories: Dict[str, FactorySpec] = {}
    stats: Dict[str, Dict[str, Any]] = {}

    # Use pre-seeded BOW values (e.g. from LLM-generated skeletons) when available
    if bow_seed_values:
        for name in list(entries):
            seed_vals = bow_seed_values.get(name)
            if seed_vals and isinstance(seed_vals, list) and len(seed_vals) >= 3:
                factories[name] = FactorySpec(
                    placeholder_name=name,
                    tier=GenerationTier.BAG_OF_WORDS,
                    value_type=entries[name].value_type,
                    values=seed_vals,
                    model_used="llm_gen_seed",
                    generation_note="Pre-seeded from LLM skeleton BOW values",
                )
                stats[name] = {"source": "bow_seed", "values_count": len(seed_vals)}
                del entries[name]
    if not entries:
        return factories, stats

    prompt_template = load_prompt(prompt_path)

    effective_workers = min(max_workers, len(entries)) if max_workers > 1 else 1

    if effective_workers <= 1:
        for name, entry in entries.items():
            factory, factory_stats = generate_bag_of_words(
                entry, client=client, model=model,
                prompt_template=prompt_template, n_values=n_values,
                max_retries=max_retries, retry_backoff_s=retry_backoff_s,
                corpus_name=corpus_name,
            )
            factories[name] = factory
            stats[name] = factory_stats
    else:
        with ThreadPoolExecutor(max_workers=effective_workers) as executor:
            future_to_name = {
                executor.submit(
                    generate_bag_of_words,
                    entry, client=client, model=model,
                    prompt_template=prompt_template, n_values=n_values,
                    max_retries=max_retries, retry_backoff_s=retry_backoff_s,
                    corpus_name=corpus_name,
                ): name
                for name, entry in entries.items()
            }
            for future in as_completed(future_to_name):
                name = future_to_name[future]
                factory, factory_stats = future.result()
                factories[name] = factory
                stats[name] = factory_stats

    return factories, stats


def _build_batched_bow_prompt(
    entries: Dict[str, PlaceholderEntry],
    *,
    n_values: int = 50,
    corpus_name: str = "",
) -> str:
    """Build a single prompt requesting values for multiple placeholders."""
    lines = [
        f"You are generating realistic values for a {corpus_name or 'business'} document.",
        f"Generate exactly {n_values} unique, realistic values for EACH of the following fields.",
        "Return a JSON object where each key is the field name and each value is a list of strings.",
        "Do NOT include any explanation, only the JSON object.",
        "",
    ]
    for i, (name, entry) in enumerate(entries.items(), 1):
        canonical = str(entry.canonical_value)[:80] if entry.canonical_value else "N/A"
        examples = ", ".join(entry.surface_examples[:3]) if entry.surface_examples else canonical
        rules = "; ".join(entry.rules) if entry.rules else "None"
        lines.append(
            f"{i}. **{name}** (type={entry.value_type}): "
            f"{entry.description}. "
            f"Example: {examples}. Rules: {rules}"
        )
    lines.append("")
    lines.append("JSON output:")
    return "\n".join(lines)


def generate_bag_of_words_batched(
    entries: Dict[str, PlaceholderEntry],
    *,
    client: LLMClient,
    model: str,
    prompt_path: Path,
    n_values: int = 50,
    max_retries: int = 0,
    retry_backoff_s: float = 0.0,
    max_workers: int = 1,
    corpus_name: str = "",
    max_batch_size: int = 8,
    bow_seed_values: Optional[Dict[str, List[str]]] = None,
) -> Tuple[Dict[str, FactorySpec], Dict[str, Dict[str, Any]]]:
    """Generate BOW factories by batching multiple placeholders per LLM call.

    Falls back to individual calls for any placeholders that fail in the batch.
    """
    factories: Dict[str, FactorySpec] = {}
    stats: Dict[str, Dict[str, Any]] = {}

    # Use pre-seeded BOW values when available
    if bow_seed_values:
        for name in list(entries):
            seed_vals = bow_seed_values.get(name)
            if seed_vals and isinstance(seed_vals, list) and len(seed_vals) >= 3:
                factories[name] = FactorySpec(
                    placeholder_name=name,
                    tier=GenerationTier.BAG_OF_WORDS,
                    value_type=entries[name].value_type,
                    values=seed_vals,
                    model_used="llm_gen_seed",
                    generation_note="Pre-seeded from LLM skeleton BOW values",
                )
                stats[name] = {"source": "bow_seed", "values_count": len(seed_vals)}
                del entries[name]
    if not entries:
        return factories, stats

    prompt_template = load_prompt(prompt_path)

    # Split into batches
    entry_list = list(entries.items())
    batches = [
        dict(entry_list[i:i + max_batch_size])
        for i in range(0, len(entry_list), max_batch_size)
    ]

    for batch_idx, batch in enumerate(batches):
        batch_names = list(batch.keys())
        print(
            f"           BOW batch {batch_idx + 1}/{len(batches)}: "
            f"{batch_names}",
            flush=True,
        )

        prompt = _build_batched_bow_prompt(
            batch, n_values=n_values, corpus_name=corpus_name,
        )
        batch_succeeded = False

        for attempt in range(max_retries + 1):
            try:
                response_text, meta = client.chat_with_model(model, prompt)
                parsed = parse_json_loose(response_text, fallback={})

                if isinstance(parsed, dict):
                    for name in batch_names:
                        vals_raw = parsed.get(name, [])
                        if isinstance(vals_raw, list):
                            values = list(dict.fromkeys(str(v) for v in vals_raw if v))
                        else:
                            values = []

                        if values:
                            factories[name] = FactorySpec(
                                placeholder_name=name,
                                tier=GenerationTier.BAG_OF_WORDS,
                                value_type=batch[name].value_type,
                                values=values,
                                model_used=model,
                                generation_note=f"Batched BOW factory ({len(values)} values)",
                                fallback_used=False,
                            )
                            stats[name] = {
                                "attempt_count": attempt + 1,
                                "batched": True,
                                "parsed_value_count": len(values),
                            }
                            print(
                                f"             -> {name}: {len(values)} values",
                                flush=True,
                            )
                    batch_succeeded = True
                    break
            except Exception as exc:
                if attempt < max_retries and retry_backoff_s > 0:
                    time.sleep(retry_backoff_s * (attempt + 1))

        # Fallback: any missing entries from this batch get individual calls
        missing = [name for name in batch_names if name not in factories]
        if missing:
            print(
                f"           BOW batch fallback for: {missing}",
                flush=True,
            )
            for name in missing:
                factory, factory_stats = generate_bag_of_words(
                    batch[name], client=client, model=model,
                    prompt_template=prompt_template, n_values=n_values,
                    max_retries=max_retries, retry_backoff_s=retry_backoff_s,
                    corpus_name=corpus_name,
                )
                factories[name] = factory
                stats[name] = factory_stats

    return factories, stats
