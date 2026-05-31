from __future__ import annotations

import json
import re
from typing import Any, Optional


def extract_json_block(text: str) -> Optional[str]:
    """Extract a JSON object or array from LLM response text."""
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        return stripped
    if stripped.startswith("[") and stripped.endswith("]"):
        return stripped

    fence_match = re.search(
        r"```(?:json)?\s*(\{[\s\S]*\}|\[[\s\S]*\])\s*```", text, flags=re.IGNORECASE
    )
    if fence_match:
        return fence_match.group(1).strip()

    first_arr = re.search(r"(\[[\s\S]*\])", text)
    if first_arr:
        return first_arr.group(1).strip()

    first_obj = re.search(r"(\{[\s\S]*\})", text)
    if first_obj:
        return first_obj.group(1).strip()

    return None


def extract_code_block(text: str) -> Optional[str]:
    """Extract a Python code block from LLM response text."""
    fence_match = re.search(
        r"```(?:python)?\s*([\s\S]*?)\s*```", text, flags=re.IGNORECASE
    )
    if fence_match:
        return fence_match.group(1).strip()
    # Fallback: if the whole response looks like code
    stripped = text.strip()
    if stripped.startswith("def ") or stripped.startswith("import "):
        return stripped
    return None


def parse_json_loose(text: str, *, fallback: Any = None) -> Any:
    """Parse JSON from LLM output, tolerating fences and minor format issues."""
    block = extract_json_block(text)
    if block is None:
        return fallback
    try:
        return json.loads(block)
    except json.JSONDecodeError:
        repaired = block.replace("'", '"')
        try:
            return json.loads(repaired)
        except json.JSONDecodeError:
            return fallback
