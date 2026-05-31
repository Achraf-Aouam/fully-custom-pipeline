"""WS2.7: LLM-based full document generation experiment.

Tests 4 modes (similar/novel x ready-to-use/skeleton) across 2 models.
Evaluates structural validity, content quality, and cost efficiency.

v2 (2026-04-09): Fixed few-shot example loading bug — ready modes now use
original (_og.md) documents instead of placeholder templates.  Added Strategy
A/B support and placeholder contamination detection.
"""
from __future__ import annotations

import datetime
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from pipeline.data_augmentation.llm_client import LLMClient
from pipeline.data_augmentation.json_utils import parse_json_loose


EXPERIMENT_DIR = Path(__file__).parent
OUTPUT_DIR = EXPERIMENT_DIR / "outputs"
OUTPUT_DIR_V2 = EXPERIMENT_DIR / "outputs_v2"
PROMPTS_DIR = EXPERIMENT_DIR / "prompts"

# Strategy for ready-to-use modes (1, 3).  Skeleton modes always use "C".
#   A = send original (_og.md) docs as few-shot examples
#   B = send template (.md) + original (_og.md) pair so LLM sees the mapping
READY_STRATEGY = "A"

MODELS = [
    "lightning-ai/gpt-oss-20b",
    "google/gemini-3-flash-preview",
]

MODES = [
    "mode1_similar_ready",
    "mode2_similar_skeleton",
    "mode3_novel_ready",
    "mode4_novel_skeleton",
]

# Corpus source docs for few-shot
DATASETS_ROOT = Path(__file__).resolve().parents[1] / "datasets" / "source"


READY_MODES = ("mode1_similar_ready", "mode3_novel_ready")
SKELETON_MODES = ("mode2_similar_skeleton", "mode4_novel_skeleton")


@dataclass
class TrialResult:
    mode: str
    model: str
    corpus: str
    doc_index: int
    raw_response: str
    elapsed_s: float
    prompt_chars: int
    response_chars: int
    parse_ok: bool
    has_document: bool
    has_gt_json: bool
    has_skeleton: bool
    has_placeholders: bool
    has_metadata: bool
    gt_key_count: int
    has_placeholder_contamination: bool = False
    notes: str = ""
    strategy: str = ""


def _numeric_sort_key(p: Path) -> int:
    """Sort helper: extract leading integer from stem (e.g. '3_og' -> 3)."""
    return int(re.match(r"(\d+)", p.stem).group(1))


def _load_few_shot_examples(
    corpus: str,
    mode: str,
    strategy: str = "A",
    max_docs: int = 3,
) -> List[Dict[str, str]]:
    """Load markdown + GT JSON pairs for few-shot prompting.

    For skeleton modes: loads placeholder templates (N.md).
    For ready modes, Strategy A: loads originals (N_og.md).
    For ready modes, Strategy B: loads both N.md + N_og.md.
    """
    corpus_dir = DATASETS_ROOT / corpus
    if not corpus_dir.exists():
        return []

    is_ready = mode in READY_MODES

    if is_ready:
        # Load original (filled) documents
        og_files = sorted(corpus_dir.glob("*_og.md"), key=_numeric_sort_key)[:max_docs]
        examples = []
        for og_path in og_files:
            base_number = og_path.stem.replace("_og", "")
            gt_path = corpus_dir / f"{base_number}.json"
            if not gt_path.exists():
                continue
            entry = {
                "doc_id": base_number,
                "markdown": og_path.read_text(encoding="utf-8"),
                "gt_json": gt_path.read_text(encoding="utf-8"),
            }
            if strategy == "B":
                template_path = corpus_dir / f"{base_number}.md"
                if template_path.exists():
                    entry["markdown_template"] = template_path.read_text(encoding="utf-8")
            examples.append(entry)
        return examples
    else:
        # Skeleton modes: load placeholder templates, exclude _og files
        md_files = sorted(
            [p for p in corpus_dir.glob("*.md") if "_og" not in p.stem],
            key=_numeric_sort_key,
        )[:max_docs]
        examples = []
        for md_path in md_files:
            gt_path = md_path.with_suffix(".json")
            if not gt_path.exists():
                continue
            examples.append({
                "doc_id": md_path.stem,
                "markdown": md_path.read_text(encoding="utf-8"),
                "gt_json": gt_path.read_text(encoding="utf-8"),
            })
        return examples


def _build_mode1_prompt(examples: List[Dict[str, str]], corpus: str) -> str:
    """Mode 1: Similar + Ready-to-use (Strategy A — originals only)."""
    parts = [
        f"You are generating synthetic {corpus} business documents for training a document extraction model.",
        "Below are real document examples with their ground truth JSON. Study the style, structure, layout, and field types carefully.",
        ""
    ]
    for i, ex in enumerate(examples, 1):
        parts.append(f"=== EXAMPLE {i} ===")
        parts.append(f"DOCUMENT:\n{ex['markdown']}")
        parts.append(f"GROUND TRUTH JSON:\n{ex['gt_json']}")
        parts.append("")

    parts.extend([
        "=== YOUR TASK ===",
        "Generate a NEW document in the SAME style, structure, and layout as the examples above,",
        "but with DIFFERENT realistic values (different names, dates, amounts, references, etc.).",
        "The document should look like it was OCR-scanned (imperfect formatting, occasional spacing issues).",
        "",
        "IMPORTANT: Do NOT use {{placeholder}} markers anywhere in your output.",
        "Fill ALL fields with realistic, concrete values (real company names, dates, monetary amounts, etc.).",
        "",
        "Output EXACTLY two sections separated by '---GT_JSON---':",
        "1. The complete document in markdown format",
        "2. The ground truth JSON with the same keys as the examples",
        "",
        "Output only the document and JSON, no explanations.",
    ])
    return "\n".join(parts)


def _build_mode1_prompt_b(examples: List[Dict[str, str]], corpus: str) -> str:
    """Mode 1: Similar + Ready-to-use (Strategy B — template + original pair)."""
    parts = [
        f"You are generating synthetic {corpus} business documents for training a document extraction model.",
        "Below are real document examples. For each, you see:",
        "- The TEMPLATE version with {{placeholder}} markers showing field locations",
        "- The FILLED version with real values replacing those placeholders",
        "- The ground truth JSON matching the filled version",
        "Study how placeholders map to real values, then generate a new filled document.",
        ""
    ]
    for i, ex in enumerate(examples, 1):
        parts.append(f"=== EXAMPLE {i} ===")
        if "markdown_template" in ex:
            parts.append(f"TEMPLATE (for reference):\n{ex['markdown_template']}")
            parts.append("")
        parts.append(f"FILLED DOCUMENT:\n{ex['markdown']}")
        parts.append(f"GROUND TRUTH JSON:\n{ex['gt_json']}")
        parts.append("")

    parts.extend([
        "=== YOUR TASK ===",
        "Generate a NEW document in the SAME style, structure, and layout as the examples above,",
        "but with DIFFERENT realistic values (different names, dates, amounts, references, etc.).",
        "The document should look like it was OCR-scanned (imperfect formatting, occasional spacing issues).",
        "",
        "IMPORTANT: Do NOT use {{placeholder}} markers anywhere in your output.",
        "Fill ALL fields with realistic, concrete values (real company names, dates, monetary amounts, etc.).",
        "",
        "Output EXACTLY two sections separated by '---GT_JSON---':",
        "1. The complete document in markdown format (with real values, NOT placeholders)",
        "2. The ground truth JSON with the same keys as the examples",
        "",
        "Output only the document and JSON, no explanations.",
    ])
    return "\n".join(parts)


def _build_mode2_prompt(examples: List[Dict[str, str]], corpus: str) -> str:
    """Mode 2: Similar + Skeleton."""
    parts = [
        f"You are creating a template for {corpus} business documents.",
        "Below are real document examples. Study their structure carefully.",
        ""
    ]
    for i, ex in enumerate(examples, 1):
        parts.append(f"=== EXAMPLE {i} ===")
        parts.append(f"DOCUMENT:\n{ex['markdown']}")
        parts.append(f"GROUND TRUTH JSON:\n{ex['gt_json']}")
        parts.append("")

    parts.extend([
        "=== YOUR TASK ===",
        "Generate a document TEMPLATE (skeleton) in the same style as the examples,",
        "with {{placeholder}} slots instead of actual values.",
        "",
        "Output THREE sections separated by delimiters:",
        "",
        "---SKELETON---",
        "The document template with {{placeholder_name}} slots (e.g., {{sender}}, {{date}}, {{total_ttc}})",
        "",
        "---META---",
        "JSON object mapping each placeholder to its metadata:",
        '{"placeholder_name": {"value_type": "date|numeric|person_name|organization|monetary_amount|text", "description": "what this field represents"}}',
        "",
        "---BOW---",
        "JSON object with 10 example values per placeholder:",
        '{"placeholder_name": ["value1", "value2", ...]}',
        "",
        "Output only the three sections, no explanations.",
    ])
    return "\n".join(parts)


def _build_mode3_prompt(examples: List[Dict[str, str]], corpus: str) -> str:
    """Mode 3: Novel + Ready-to-use (Strategy A — originals only)."""
    parts = [
        "You are generating synthetic business documents for training a document extraction model.",
        f"Below are {corpus} document examples. Study ONLY the OCR formatting style",
        "(imperfect spacing, table formatting, line breaks, character artifacts) - NOT the content.",
        ""
    ]
    for i, ex in enumerate(examples[:2], 1):
        parts.append(f"=== STYLE REFERENCE {i} ===")
        parts.append(f"DOCUMENT:\n{ex['markdown']}")
        parts.append("")

    parts.extend([
        "=== YOUR TASK ===",
        "Generate a COMPLETELY DIFFERENT type of business document (e.g., if examples are invoices,",
        "create a delivery note, purchase order, receipt, insurance certificate, contract, or payslip).",
        "Keep the same OCR formatting feel (imperfect spacing, occasional artifacts).",
        "",
        "IMPORTANT: Do NOT use {{placeholder}} markers anywhere in your output.",
        "Fill ALL fields with realistic, concrete values.",
        "",
        "Output EXACTLY two sections separated by '---GT_JSON---':",
        "1. The complete document in markdown format",
        "2. The ground truth JSON with key-value pairs for all extractable fields",
        "",
        "Output only the document and JSON, no explanations.",
    ])
    return "\n".join(parts)


def _build_mode3_prompt_b(examples: List[Dict[str, str]], corpus: str) -> str:
    """Mode 3: Novel + Ready-to-use (Strategy B — template + original pair)."""
    parts = [
        "You are generating synthetic business documents for training a document extraction model.",
        f"Below are {corpus} document examples. For each, you see:",
        "- The TEMPLATE version with {{placeholder}} markers (showing what fields exist)",
        "- The FILLED version with real values (showing OCR formatting style)",
        "Study ONLY the OCR formatting style (spacing, artifacts) - NOT the content.",
        ""
    ]
    for i, ex in enumerate(examples[:2], 1):
        parts.append(f"=== STYLE REFERENCE {i} ===")
        if "markdown_template" in ex:
            parts.append(f"TEMPLATE:\n{ex['markdown_template']}")
            parts.append("")
        parts.append(f"FILLED DOCUMENT:\n{ex['markdown']}")
        parts.append("")

    parts.extend([
        "=== YOUR TASK ===",
        "Generate a COMPLETELY DIFFERENT type of business document (e.g., if examples are invoices,",
        "create a delivery note, purchase order, receipt, insurance certificate, contract, or payslip).",
        "Keep the same OCR formatting feel (imperfect spacing, occasional artifacts).",
        "",
        "IMPORTANT: Do NOT use {{placeholder}} markers anywhere in your output.",
        "Fill ALL fields with realistic, concrete values.",
        "",
        "Output EXACTLY two sections separated by '---GT_JSON---':",
        "1. The complete document in markdown format (with real values, NOT placeholders)",
        "2. The ground truth JSON with key-value pairs for all extractable fields",
        "",
        "Output only the document and JSON, no explanations.",
    ])
    return "\n".join(parts)


def _build_mode4_prompt(examples: List[Dict[str, str]], corpus: str) -> str:
    """Mode 4: Novel + Skeleton."""
    parts = [
        "You are creating document templates for training a document extraction model.",
        f"Below are {corpus} documents. Study ONLY the OCR formatting style, NOT the content.",
        ""
    ]
    for i, ex in enumerate(examples[:2], 1):
        parts.append(f"=== STYLE REFERENCE {i} ===")
        parts.append(f"DOCUMENT:\n{ex['markdown']}")
        parts.append("")

    parts.extend([
        "=== YOUR TASK ===",
        "Generate a document TEMPLATE for a COMPLETELY DIFFERENT document type",
        "(e.g., delivery note, purchase order, receipt, insurance certificate, contract, payslip).",
        "Use {{placeholder}} slots and keep the OCR formatting feel.",
        "",
        "Output THREE sections separated by delimiters:",
        "",
        "---SKELETON---",
        "The document template with {{placeholder_name}} slots",
        "",
        "---META---",
        "JSON object mapping each placeholder to metadata:",
        '{"placeholder_name": {"value_type": "date|numeric|person_name|organization|monetary_amount|text", "description": "..."}}',
        "",
        "---BOW---",
        "JSON object with 10 example values per placeholder:",
        '{"placeholder_name": ["value1", "value2", ...]}',
        "",
        "Output only the three sections, no explanations.",
    ])
    return "\n".join(parts)


PROMPT_BUILDERS = {
    "mode1_similar_ready": _build_mode1_prompt,
    "mode2_similar_skeleton": _build_mode2_prompt,
    "mode3_novel_ready": _build_mode3_prompt,
    "mode4_novel_skeleton": _build_mode4_prompt,
}

PROMPT_BUILDERS_B = {
    "mode1_similar_ready": _build_mode1_prompt_b,
    "mode3_novel_ready": _build_mode3_prompt_b,
}


def _get_prompt_builder(mode: str, strategy: str):
    """Return the correct prompt builder for mode + strategy combination."""
    if strategy == "B" and mode in PROMPT_BUILDERS_B:
        return PROMPT_BUILDERS_B[mode]
    return PROMPT_BUILDERS[mode]


def _evaluate_ready_to_use(response: str) -> Dict[str, Any]:
    """Evaluate a Mode 1/3 (ready-to-use) response."""
    result = {
        "has_document": False,
        "has_gt_json": False,
        "gt_key_count": 0,
        "gt_keys": [],
        "gt_values": [],
        "document_length": 0,
        "parse_ok": False,
        "placeholder_contamination": False,
        "contaminated_placeholders": [],
    }

    parts = response.split("---GT_JSON---")
    if len(parts) >= 2:
        doc_text = parts[0].strip()
        json_text = parts[1].strip()
        result["has_document"] = len(doc_text) > 50
        result["document_length"] = len(doc_text)

        # Detect placeholder contamination in the document text
        contam = re.findall(r"\{\{(\w+)\}\}", doc_text)
        if contam:
            result["placeholder_contamination"] = True
            result["contaminated_placeholders"] = list(set(contam))

        try:
            gt = parse_json_loose(json_text, fallback=None)
            if isinstance(gt, dict) and gt:
                result["has_gt_json"] = True
                result["gt_key_count"] = len(gt)
                result["gt_keys"] = list(gt.keys())
                result["gt_values"] = [
                    str(v)[:80] for v in gt.values()
                ]
                result["parse_ok"] = True
        except Exception:
            pass
    elif len(response) > 100:
        # Model might not have used the delimiter
        result["has_document"] = True
        result["document_length"] = len(response)
        contam = re.findall(r"\{\{(\w+)\}\}", response)
        if contam:
            result["placeholder_contamination"] = True
            result["contaminated_placeholders"] = list(set(contam))

    return result


def _evaluate_skeleton(response: str) -> Dict[str, Any]:
    """Evaluate a Mode 2/4 (skeleton) response."""
    result = {
        "has_skeleton": False,
        "has_metadata": False,
        "has_bow": False,
        "placeholder_count": 0,
        "placeholders": [],
        "meta_keys": [],
        "bow_keys": [],
        "parse_ok": False,
    }

    # Find sections by delimiters
    skeleton_match = re.search(r"---SKELETON---(.*?)(?:---META---|$)", response, re.DOTALL)
    meta_match = re.search(r"---META---(.*?)(?:---BOW---|$)", response, re.DOTALL)
    bow_match = re.search(r"---BOW---(.*?)$", response, re.DOTALL)

    if skeleton_match:
        skeleton_text = skeleton_match.group(1).strip()
        placeholders = re.findall(r"\{\{(\w+)\}\}", skeleton_text)
        result["has_skeleton"] = len(skeleton_text) > 30
        result["placeholder_count"] = len(set(placeholders))
        result["placeholders"] = list(set(placeholders))

    if meta_match:
        meta_text = meta_match.group(1).strip()
        try:
            meta = parse_json_loose(meta_text, fallback=None)
            if isinstance(meta, dict) and meta:
                result["has_metadata"] = True
                result["meta_keys"] = list(meta.keys())
        except Exception:
            pass

    if bow_match:
        bow_text = bow_match.group(1).strip()
        try:
            bow = parse_json_loose(bow_text, fallback=None)
            if isinstance(bow, dict) and bow:
                result["has_bow"] = True
                result["bow_keys"] = list(bow.keys())
        except Exception:
            pass

    result["parse_ok"] = result["has_skeleton"] and (result["has_metadata"] or result["has_bow"])
    return result


def run_trial(
    client: LLMClient,
    model: str,
    mode: str,
    corpus: str,
    doc_index: int,
    examples: List[Dict[str, str]],
    strategy: str = "A",
) -> Tuple[TrialResult, Dict[str, Any]]:
    """Run a single WS2.7 trial."""
    prompt_builder = _get_prompt_builder(mode, strategy)
    prompt = prompt_builder(examples, corpus)

    print(f"  [{mode}] [{model.split('/')[-1]}] [{corpus}] doc#{doc_index} strategy={strategy} ...", flush=True)

    try:
        response_text, meta = client.chat_with_model(model, prompt)
    except Exception as exc:
        return TrialResult(
            mode=mode, model=model, corpus=corpus, doc_index=doc_index,
            raw_response="", elapsed_s=0, prompt_chars=len(prompt),
            response_chars=0, parse_ok=False, has_document=False,
            has_gt_json=False, has_skeleton=False, has_placeholders=False,
            has_metadata=False, gt_key_count=0, notes=f"LLM error: {exc}",
            strategy=strategy,
        ), {}

    # Evaluate based on mode type
    is_ready = mode in READY_MODES
    if is_ready:
        evaluation = _evaluate_ready_to_use(response_text)
    else:
        evaluation = _evaluate_skeleton(response_text)

    trial = TrialResult(
        mode=mode,
        model=model,
        corpus=corpus,
        doc_index=doc_index,
        raw_response=response_text,
        elapsed_s=round(meta.elapsed_s, 2),
        prompt_chars=meta.prompt_chars,
        response_chars=meta.response_chars,
        parse_ok=evaluation.get("parse_ok", False),
        has_document=evaluation.get("has_document", False),
        has_gt_json=evaluation.get("has_gt_json", False),
        has_skeleton=evaluation.get("has_skeleton", False),
        has_placeholders=evaluation.get("placeholder_count", 0) > 0,
        has_metadata=evaluation.get("has_metadata", False),
        gt_key_count=evaluation.get("gt_key_count", 0),
        has_placeholder_contamination=evaluation.get("placeholder_contamination", False),
        strategy=strategy,
    )

    contam_flag = " CONTAMINATED!" if trial.has_placeholder_contamination else ""
    print(
        f"    -> {meta.elapsed_s:.1f}s  parse={'OK' if trial.parse_ok else 'FAIL'}  "
        f"response={meta.response_chars} chars{contam_flag}",
        flush=True,
    )

    return trial, evaluation


def run_all_trials(
    corpora: List[str] = ["order", "invoice"],
    docs_per_trial: int = 3,
    output_dir: Optional[Path] = None,
    ready_strategy: Optional[str] = None,
) -> List[Tuple[TrialResult, Dict[str, Any]]]:
    """Run the full 2-model x 4-mode x N-corpus experiment matrix.

    Args:
        corpora: List of corpus names to run.
        docs_per_trial: Number of documents to generate per mode/model/corpus.
        output_dir: Where to write trial outputs.  Defaults to OUTPUT_DIR_V2.
        ready_strategy: Strategy for ready-to-use modes ("A" or "B").
                        Defaults to the module-level READY_STRATEGY.
    """
    client = LLMClient()
    out = output_dir or OUTPUT_DIR_V2
    strategy = ready_strategy or READY_STRATEGY
    all_results: List[Tuple[TrialResult, Dict[str, Any]]] = []

    for corpus in corpora:
        for model in MODELS:
            for mode in MODES:
                # Determine per-mode strategy and load examples accordingly
                is_ready = mode in READY_MODES
                mode_strategy = strategy if is_ready else "C"
                examples = _load_few_shot_examples(
                    corpus, mode, strategy=mode_strategy, max_docs=3,
                )
                if not examples:
                    print(f"  WARNING: no examples for corpus={corpus} mode={mode}", flush=True)
                    continue

                for doc_idx in range(docs_per_trial):
                    # Skip existing cached results
                    model_short = model.split("/")[-1]
                    trial_dir = out / f"{corpus}_{model_short}_{mode}"
                    trial_file = trial_dir / f"doc{doc_idx}.json"

                    if trial_file.exists():
                        cached = json.loads(trial_file.read_text(encoding="utf-8"))
                        t = cached["trial"]
                        trial = TrialResult(
                            mode=t["mode"], model=t["model"], corpus=t["corpus"],
                            doc_index=t["doc_index"], raw_response=cached.get("raw_response", ""),
                            elapsed_s=t["elapsed_s"], prompt_chars=t["prompt_chars"],
                            response_chars=t["response_chars"], parse_ok=t["parse_ok"],
                            has_document=t["has_document"], has_gt_json=t["has_gt_json"],
                            has_skeleton=t["has_skeleton"], has_placeholders=t["has_placeholders"],
                            has_metadata=t["has_metadata"], gt_key_count=t["gt_key_count"],
                            has_placeholder_contamination=t.get("has_placeholder_contamination", False),
                            notes=t.get("notes", ""),
                            strategy=t.get("strategy", ""),
                        )
                        evaluation = cached.get("evaluation", {})
                        all_results.append((trial, evaluation))
                        print(
                            f"  SKIP (cached): {corpus}/{model_short}/{mode}/doc{doc_idx}",
                            flush=True,
                        )
                        continue

                    trial, evaluation = run_trial(
                        client, model, mode, corpus, doc_idx, examples,
                        strategy=mode_strategy,
                    )
                    all_results.append((trial, evaluation))

                    # Save individual trial output
                    trial_dir.mkdir(parents=True, exist_ok=True)
                    trial_file.write_text(json.dumps({
                        "trial": {
                            "mode": trial.mode,
                            "model": trial.model,
                            "corpus": trial.corpus,
                            "doc_index": trial.doc_index,
                            "elapsed_s": trial.elapsed_s,
                            "prompt_chars": trial.prompt_chars,
                            "response_chars": trial.response_chars,
                            "parse_ok": trial.parse_ok,
                            "has_document": trial.has_document,
                            "has_gt_json": trial.has_gt_json,
                            "has_skeleton": trial.has_skeleton,
                            "has_placeholders": trial.has_placeholders,
                            "has_metadata": trial.has_metadata,
                            "gt_key_count": trial.gt_key_count,
                            "has_placeholder_contamination": trial.has_placeholder_contamination,
                            "notes": trial.notes,
                            "strategy": trial.strategy,
                        },
                        "evaluation": evaluation,
                        "raw_response": trial.raw_response,
                    }, indent=2, ensure_ascii=False), encoding="utf-8")

    return all_results


def generate_report(results: List[Tuple[TrialResult, Dict[str, Any]]]) -> str:
    """Generate the WS2.7 evaluation report."""
    strategies_used = set(t.strategy for t, _ in results if t.strategy)
    strategy_note = f"  Strategy: {', '.join(sorted(strategies_used))}" if strategies_used else ""

    lines = [
        "# WS2.7: LLM Full Document Generation - Experiment Report",
        "",
        f"**Date:** {datetime.date.today().isoformat()}",
        f"**Total trials:** {len(results)}",
        f"**Models:** {', '.join(MODELS)}",
        f"**Modes:** Similar/Novel x Ready-to-use/Skeleton (4 modes)",
    ]
    if strategy_note:
        lines.append(f"**{strategy_note.strip()}**")
    lines.extend([
        "",
        "## Summary Matrix",
        "",
        "| Mode | Model | Corpus | Parse OK | Contaminated | Avg Time(s) | Avg Resp Chars |",
        "|------|-------|--------|----------|-------------|-------------|----------------|",
    ])

    # Group by mode+model+corpus
    from collections import defaultdict
    groups: Dict[str, List[TrialResult]] = defaultdict(list)
    for trial, _ in results:
        key = f"{trial.mode}|{trial.model.split('/')[-1]}|{trial.corpus}"
        groups[key].append(trial)

    for key in sorted(groups.keys()):
        trials = groups[key]
        mode, model, corpus = key.split("|")
        parse_ok = sum(1 for t in trials if t.parse_ok)
        contam = sum(1 for t in trials if t.has_placeholder_contamination)
        avg_time = sum(t.elapsed_s for t in trials) / len(trials) if trials else 0
        avg_chars = sum(t.response_chars for t in trials) / len(trials) if trials else 0
        contam_str = f"{contam}/{len(trials)}" if "ready" in mode else "n/a"
        lines.append(
            f"| {mode} | {model} | {corpus} | "
            f"{parse_ok}/{len(trials)} | {contam_str} | {avg_time:.1f} | {avg_chars:.0f} |"
        )

    lines.extend(["", "## Per-Mode Analysis", ""])

    for mode in MODES:
        mode_trials = [t for t, _ in results if t.mode == mode]
        if not mode_trials:
            continue
        is_ready = "ready" in mode
        parse_rate = sum(1 for t in mode_trials if t.parse_ok) / len(mode_trials) * 100

        lines.extend([
            f"### {mode}",
            f"- **Parse success rate:** {parse_rate:.0f}%",
            f"- **Avg response time:** {sum(t.elapsed_s for t in mode_trials) / len(mode_trials):.1f}s",
        ])

        if is_ready:
            with_doc = sum(1 for t in mode_trials if t.has_document)
            with_gt = sum(1 for t in mode_trials if t.has_gt_json)
            avg_keys = sum(t.gt_key_count for t in mode_trials if t.has_gt_json) / max(1, with_gt)
            contam_count = sum(1 for t in mode_trials if t.has_placeholder_contamination)
            contam_rate = contam_count / len(mode_trials) * 100
            lines.extend([
                f"- **Documents generated:** {with_doc}/{len(mode_trials)}",
                f"- **Valid GT JSON:** {with_gt}/{len(mode_trials)}",
                f"- **Avg GT keys:** {avg_keys:.1f}",
                f"- **Placeholder contamination:** {contam_count}/{len(mode_trials)} ({contam_rate:.0f}%)",
            ])
        else:
            with_skel = sum(1 for t in mode_trials if t.has_skeleton)
            with_meta = sum(1 for t in mode_trials if t.has_metadata)
            with_ph = sum(1 for t in mode_trials if t.has_placeholders)
            lines.extend([
                f"- **Valid skeletons:** {with_skel}/{len(mode_trials)}",
                f"- **With metadata:** {with_meta}/{len(mode_trials)}",
                f"- **With placeholders:** {with_ph}/{len(mode_trials)}",
            ])
        lines.append("")

    # Model comparison
    lines.extend(["## Model Comparison", ""])
    for model in MODELS:
        model_short = model.split("/")[-1]
        model_trials = [t for t, _ in results if t.model == model]
        if not model_trials:
            continue
        parse_rate = sum(1 for t in model_trials if t.parse_ok) / len(model_trials) * 100
        avg_time = sum(t.elapsed_s for t in model_trials) / len(model_trials)
        avg_chars = sum(t.response_chars for t in model_trials) / len(model_trials)
        contam = sum(1 for t in model_trials if t.has_placeholder_contamination)
        ready_count = sum(1 for t in model_trials if t.mode in READY_MODES)
        contam_str = f"{contam}/{ready_count}" if ready_count else "n/a"
        lines.extend([
            f"### {model_short}",
            f"- **Parse success rate:** {parse_rate:.0f}%",
            f"- **Avg response time:** {avg_time:.1f}s",
            f"- **Avg response length:** {avg_chars:.0f} chars",
            f"- **Placeholder contamination (ready modes):** {contam_str}",
            "",
        ])

    # Recommendations
    lines.extend([
        "## Recommendations",
        "",
        "Based on the experiment results:",
        "",
    ])

    # Calculate best modes
    mode_scores: Dict[str, float] = {}
    for mode in MODES:
        mode_trials = [t for t, _ in results if t.mode == mode]
        if mode_trials:
            mode_scores[mode] = sum(1 for t in mode_trials if t.parse_ok) / len(mode_trials)

    best_mode = max(mode_scores, key=mode_scores.get) if mode_scores else "N/A"
    lines.extend([
        f"- **Best mode by parse rate:** {best_mode} ({mode_scores.get(best_mode, 0)*100:.0f}%)",
        "- See individual trial outputs in the outputs directory for sample quality inspection.",
        "",
    ])

    # Overall contamination summary
    ready_trials = [t for t, _ in results if t.mode in READY_MODES]
    if ready_trials:
        total_contam = sum(1 for t in ready_trials if t.has_placeholder_contamination)
        lines.extend([
            "## Placeholder Contamination Summary",
            "",
            f"- **Total ready-mode trials:** {len(ready_trials)}",
            f"- **Contaminated:** {total_contam} ({total_contam/len(ready_trials)*100:.0f}%)",
            f"- **Clean:** {len(ready_trials) - total_contam} ({(len(ready_trials) - total_contam)/len(ready_trials)*100:.0f}%)",
            "",
        ])

    return "\n".join(lines)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="WS2.7 LLM doc generation experiment")
    parser.add_argument("--strategy", choices=["A", "B"], default=READY_STRATEGY,
                        help="Strategy for ready-to-use modes (default: %(default)s)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Override output directory (default: outputs_v2)")
    parser.add_argument("--corpora", nargs="+", default=["order", "invoice"],
                        help="Corpora to run (default: order invoice)")
    parser.add_argument("--docs", type=int, default=3,
                        help="Docs per trial (default: 3)")
    args = parser.parse_args()

    out_dir = Path(args.output_dir) if args.output_dir else OUTPUT_DIR_V2
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("WS2.7: LLM Full Document Generation Experiment (v2)")
    print(f"  Strategy: {args.strategy}  |  Output: {out_dir.name}")
    print("=" * 60)

    results = run_all_trials(
        corpora=args.corpora,
        docs_per_trial=args.docs,
        output_dir=out_dir,
        ready_strategy=args.strategy,
    )

    # Generate report
    report = generate_report(results)
    report_path = EXPERIMENT_DIR / "REPORT_v2.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"\nReport written to: {report_path}")

    # Save aggregated results
    agg_path = out_dir / "aggregated_results.json"
    agg = []
    for trial, evaluation in results:
        agg.append({
            "mode": trial.mode,
            "model": trial.model,
            "corpus": trial.corpus,
            "doc_index": trial.doc_index,
            "elapsed_s": trial.elapsed_s,
            "prompt_chars": trial.prompt_chars,
            "response_chars": trial.response_chars,
            "parse_ok": trial.parse_ok,
            "has_document": trial.has_document,
            "has_gt_json": trial.has_gt_json,
            "has_skeleton": trial.has_skeleton,
            "has_placeholders": trial.has_placeholders,
            "has_metadata": trial.has_metadata,
            "gt_key_count": trial.gt_key_count,
            "has_placeholder_contamination": trial.has_placeholder_contamination,
            "notes": trial.notes,
            "strategy": trial.strategy,
        })
    agg_path.write_text(json.dumps(agg, indent=2), encoding="utf-8")
    print(f"Aggregated results: {agg_path}")
    print(f"\nTotal trials: {len(results)}")
    parse_ok = sum(1 for t, _ in results if t.parse_ok)
    contam = sum(1 for t, _ in results if t.has_placeholder_contamination)
    ready_count = sum(1 for t, _ in results if t.mode in READY_MODES)
    print(f"Parse OK: {parse_ok}/{len(results)}")
    if ready_count:
        print(f"Placeholder contamination (ready modes): {contam}/{ready_count}")


if __name__ == "__main__":
    main()
