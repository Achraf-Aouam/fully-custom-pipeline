from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from auto_augment.block3.step_pipeline.contracts import (
    FactorySpec,
    GenerationTier,
    PlaceholderEntry,
)
from auto_augment.block3.step_pipeline.json_parsing import parse_json_loose
from auto_augment.block3.step_pipeline.llm_clients import LightningChatClient, LLMCallMeta
from auto_augment.block3.step_pipeline.prompting import load_prompt


def build_bag_of_words_prompt(
    entry: PlaceholderEntry,
    *,
    prompt_template: str,
    n_values: int = 100,
) -> str:
    """Format the bag-of-words prompt for a placeholder."""
    examples = ""
    if entry.canonical_value:
        examples = f'Examples from the data: "{entry.canonical_value}"'
    if entry.surface_examples:
        examples += ", ".join(f'"{ex}"' for ex in entry.surface_examples[:5])

    rules_str = ""
    if entry.rules:
        rules_str = "Rules/constraints: " + "; ".join(entry.rules)

    return (
        prompt_template
        .replace("{{PLACEHOLDER_NAME}}", entry.name)
        .replace("{{VALUE_TYPE}}", entry.value_type)
        .replace("{{DESCRIPTION}}", entry.description)
        .replace("{{EXAMPLES}}", examples)
        .replace("{{RULES}}", rules_str)
        .replace("{{N_VALUES}}", str(n_values))
    )


def generate_bag_of_words(
    entry: PlaceholderEntry,
    *,
    client: LightningChatClient,
    model: str,
    prompt_path: Path,
    n_values: int = 100,
) -> tuple[FactorySpec, LLMCallMeta]:
    """Call an LLM to generate a bag-of-words list for a placeholder.

    Returns a FactorySpec with the values and the call metadata.
    """
    prompt_template = load_prompt(prompt_path)
    prompt = build_bag_of_words_prompt(
        entry, prompt_template=prompt_template, n_values=n_values
    )

    response_text, meta = client.chat_with_model(model, prompt)
    parsed = parse_json_loose(response_text, fallback=[])

    # Ensure we got a list of strings/values
    if isinstance(parsed, list):
        values = [str(v).strip() for v in parsed if v is not None and str(v).strip()]
    elif isinstance(parsed, dict) and "values" in parsed:
        values = [
            str(v).strip()
            for v in parsed["values"]
            if v is not None and str(v).strip()
        ]
    else:
        values = []

    # Deduplicate
    seen = set()
    unique_values = []
    for v in values:
        if v not in seen:
            seen.add(v)
            unique_values.append(v)

    factory = FactorySpec(
        placeholder_name=entry.name,
        tier=GenerationTier.BAG_OF_WORDS,
        value_type=entry.value_type,
        values=unique_values,
        model_used=model,
        generation_note=(
            f"LLM bag-of-words via {model} "
            f"({len(unique_values)} unique values)"
        ),
    )
    return factory, meta


def generate_bag_of_words_batch(
    entries: Dict[str, PlaceholderEntry],
    *,
    client: LightningChatClient,
    model: str,
    prompt_path: Path,
    n_values: int = 100,
    verbose: bool = True,
) -> tuple[Dict[str, FactorySpec], list[LLMCallMeta]]:
    """Generate bags-of-words for multiple placeholders."""
    factories: Dict[str, FactorySpec] = {}
    metas: list[LLMCallMeta] = []

    for name, entry in entries.items():
        if verbose:
            print(
                f"  [bow] generating bag-of-words for '{name}' "
                f"(type={entry.value_type})",
                flush=True,
            )
        try:
            factory, meta = generate_bag_of_words(
                entry,
                client=client,
                model=model,
                prompt_path=prompt_path,
                n_values=n_values,
            )
            factories[name] = factory
            metas.append(meta)
            if verbose:
                print(
                    f"  [bow] '{name}' -> {len(factory.values)} values "
                    f"({meta.elapsed_s:.1f}s)",
                    flush=True,
                )
        except Exception as exc:
            if verbose:
                print(f"  [bow] '{name}' FAILED: {exc}", flush=True)
            # Provide an empty factory so the pipeline can continue
            factories[name] = FactorySpec(
                placeholder_name=name,
                tier=GenerationTier.BAG_OF_WORDS,
                value_type=entry.value_type,
                values=[str(entry.canonical_value)] if entry.canonical_value else [],
                generation_note=f"LLM bag-of-words FAILED: {exc}",
                fallback_used=True,
            )

    return factories, metas
