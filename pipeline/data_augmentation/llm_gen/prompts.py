"""Prompt builders for LLM-based document generation.

Four modes x two strategies (A/B for ready modes):
- Mode 1: Similar + Ready-to-use
- Mode 2: Similar + Skeleton
- Mode 3: Novel + Ready-to-use
- Mode 4: Novel + Skeleton
"""
from __future__ import annotations

from typing import Callable, Dict, List


# ---------------------------------------------------------------------------
# Mode 1: Similar + Ready-to-use
# ---------------------------------------------------------------------------

def build_mode1_prompt(examples: List[Dict[str, str]], corpus: str) -> str:
    """Strategy A — originals only."""
    parts = [
        f"You are generating synthetic {corpus} business documents for training a document extraction model.",
        "Below are real document examples with their ground truth JSON. Study the style, structure, layout, and field types carefully.",
        "",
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


def build_mode1_prompt_b(examples: List[Dict[str, str]], corpus: str) -> str:
    """Strategy B — template + original pair."""
    parts = [
        f"You are generating synthetic {corpus} business documents for training a document extraction model.",
        "Below are real document examples. For each, you see:",
        "- The TEMPLATE version with {{placeholder}} markers showing field locations",
        "- The FILLED version with real values replacing those placeholders",
        "- The ground truth JSON matching the filled version",
        "Study how placeholders map to real values, then generate a new filled document.",
        "",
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


# ---------------------------------------------------------------------------
# Mode 2: Similar + Skeleton
# ---------------------------------------------------------------------------

def build_mode2_prompt(examples: List[Dict[str, str]], corpus: str) -> str:
    """Strategy C — always used for skeleton modes."""
    parts = [
        f"You are creating a template for {corpus} business documents.",
        "Below are real document examples. Study their structure carefully.",
        "",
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


# ---------------------------------------------------------------------------
# Mode 3: Novel + Ready-to-use
# ---------------------------------------------------------------------------

def build_mode3_prompt(examples: List[Dict[str, str]], corpus: str) -> str:
    """Strategy A — originals only."""
    parts = [
        "You are generating synthetic business documents for training a document extraction model.",
        f"Below are {corpus} document examples. Study ONLY the OCR formatting style",
        "(imperfect spacing, table formatting, line breaks, character artifacts) - NOT the content.",
        "",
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


def build_mode3_prompt_b(examples: List[Dict[str, str]], corpus: str) -> str:
    """Strategy B — template + original pair."""
    parts = [
        "You are generating synthetic business documents for training a document extraction model.",
        f"Below are {corpus} document examples. For each, you see:",
        "- The TEMPLATE version with {{placeholder}} markers (showing what fields exist)",
        "- The FILLED version with real values (showing OCR formatting style)",
        "Study ONLY the OCR formatting style (spacing, artifacts) - NOT the content.",
        "",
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


# ---------------------------------------------------------------------------
# Mode 4: Novel + Skeleton
# ---------------------------------------------------------------------------

def build_mode4_prompt(examples: List[Dict[str, str]], corpus: str) -> str:
    """Strategy C — always used for skeleton modes."""
    parts = [
        "You are creating document templates for training a document extraction model.",
        f"Below are {corpus} documents. Study ONLY the OCR formatting style, NOT the content.",
        "",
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


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------

PROMPT_BUILDERS: Dict[str, Callable] = {
    "mode1_similar_ready": build_mode1_prompt,
    "mode2_similar_skeleton": build_mode2_prompt,
    "mode3_novel_ready": build_mode3_prompt,
    "mode4_novel_skeleton": build_mode4_prompt,
}

PROMPT_BUILDERS_B: Dict[str, Callable] = {
    "mode1_similar_ready": build_mode1_prompt_b,
    "mode3_novel_ready": build_mode3_prompt_b,
}


def get_prompt_builder(mode: str, strategy: str) -> Callable:
    """Return the correct prompt builder for a mode + strategy combination.

    Skeleton modes ignore the strategy parameter (always use "C").
    Ready modes use strategy A by default; pass "B" for template+original pair.
    """
    if strategy == "B" and mode in PROMPT_BUILDERS_B:
        return PROMPT_BUILDERS_B[mode]
    return PROMPT_BUILDERS[mode]
