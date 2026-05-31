from __future__ import annotations

import json
import re
from typing import Any, Optional


def extract_json_block(text: str) -> str:
    """Extract a JSON block from LLM output (fenced or bare)."""
    fence_match = re.search(r"```(?:json)?\s*\n(.*?)```", text, re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()

    for start_char, end_char in [("{", "}"), ("[", "]")]:
        idx_start = text.find(start_char)
        idx_end = text.rfind(end_char)
        if idx_start != -1 and idx_end > idx_start:
            return text[idx_start : idx_end + 1]

    return text.strip()


def extract_code_block(text: str) -> str:
    """Extract a Python code block from LLM output."""
    fence_match = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()
    return text.strip()


def parse_json_loose(text: str, fallback: Any = None) -> Any:
    """Parse JSON tolerantly — tries raw, then extracted block, then with quote fixes."""
    for candidate in [text, extract_json_block(text)]:
        try:
            return json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            pass
        fixed = candidate.replace("'", '"')
        try:
            return json.loads(fixed)
        except (json.JSONDecodeError, ValueError):
            pass
    return fallback
