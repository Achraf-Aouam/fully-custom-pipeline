from __future__ import annotations

import re
from typing import Any, Dict, List


PLACEHOLDER_PATTERN = re.compile(r"\{\{([A-Za-z0-9_]+)\}\}")
DUPLICATED_SUFFIX_PATTERN = re.compile(r"\{\{([A-Za-z0-9_]+)\}\}[A-Za-z0-9_]+\}\}")


def sanitize_known_placeholder_residue(text: str) -> tuple[str, int]:
    """Auto-repair known malformed placeholder patterns like {{name}}extra}}."""
    repair_count = 0
    while True:
        match = DUPLICATED_SUFFIX_PATTERN.search(text)
        if not match:
            break
        name = match.group(1)
        text = text[:match.start()] + "{{" + name + "}}" + text[match.end():]
        repair_count += 1
    return text, repair_count


def _collect_issues(text: str) -> List[Dict[str, Any]]:
    issues: List[Dict[str, Any]] = []

    # Leftover placeholders
    for match in PLACEHOLDER_PATTERN.finditer(text):
        issues.append({
            "type": "leftover_placeholder",
            "name": match.group(1),
            "start": match.start(),
            "end": match.end(),
        })

    # Orphan braces
    valid_closer_starts = {m.end() - 2 for m in PLACEHOLDER_PATTERN.finditer(text)}
    for match in re.finditer(r"\}\}", text):
        if match.start() not in valid_closer_starts:
            issues.append({
                "type": "orphan_closing_brace",
                "start": match.start(),
                "end": match.end(),
            })

    valid_opener_starts = {m.start() for m in PLACEHOLDER_PATTERN.finditer(text)}
    for match in re.finditer(r"\{\{", text):
        if match.start() not in valid_opener_starts:
            issues.append({
                "type": "orphan_opening_brace",
                "start": match.start(),
                "end": match.end(),
            })

    return issues


def validate_text_quality(text: str) -> Dict[str, Any]:
    issues = _collect_issues(text)
    leftover_count = sum(1 for i in issues if i["type"] == "leftover_placeholder")
    brace_residue_count = sum(
        1 for i in issues if i["type"] in ("orphan_closing_brace", "orphan_opening_brace")
    )

    warnings: List[str] = []
    if leftover_count > 0:
        warnings.append(f"{leftover_count} leftover placeholder(s)")
    if brace_residue_count > 0:
        warnings.append(f"{brace_residue_count} orphan brace(s)")

    return {
        "valid": leftover_count == 0 and brace_residue_count == 0,
        "leftover_placeholder_count": leftover_count,
        "brace_residue_count": brace_residue_count,
        "text_quality_warnings": warnings,
        "issues": issues[:20],
    }
