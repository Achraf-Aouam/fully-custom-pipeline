from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence, Tuple


PLACEHOLDER_PATTERN = re.compile(r"\{\{([A-Za-z0-9_]+)\}\}")
MALFORMED_DUPLICATED_SUFFIX_PATTERN = re.compile(
    r"\{\{([A-Za-z0-9_]+)\}\}[A-Za-z0-9_]+\}\}"
)

Issue = Tuple[str, int, int]


def _snippet(text: str, start: int, end: int, radius: int = 20) -> str:
    left = max(0, start - radius)
    right = min(len(text), end + radius)
    return text[left:right].replace("\n", " / ")


def sanitize_known_placeholder_residue(text: str) -> tuple[str, Dict[str, Any]]:
    out = text
    repairs: List[Dict[str, Any]] = []
    total_repaired = 0

    while True:
        out, repaired = MALFORMED_DUPLICATED_SUFFIX_PATTERN.subn(
            lambda match: "{{" + match.group(1) + "}}",
            out,
        )
        if repaired == 0:
            break
        total_repaired += repaired
        repairs.append(
            {
                "repair_type": "duplicated_suffix",
                "count": repaired,
            }
        )

    return out, {
        "changed": out != text,
        "repair_count": total_repaired,
        "repairs": repairs,
    }


def _collect_issues(
    text: str,
    *,
    allow_placeholders: bool,
) -> List[Dict[str, Any]]:
    valid_placeholders = list(PLACEHOLDER_PATTERN.finditer(text))
    valid_closer_starts = {match.end() - 2 for match in valid_placeholders}
    issues: List[Dict[str, Any]] = []
    seen: set[Issue] = set()

    for match in MALFORMED_DUPLICATED_SUFFIX_PATTERN.finditer(text):
        key = ("duplicated_suffix", match.start(), match.end())
        if key in seen:
            continue
        seen.add(key)
        issues.append(
            {
                "issue_type": "duplicated_suffix",
                "start": match.start(),
                "end": match.end(),
                "snippet": _snippet(text, match.start(), match.end()),
            }
        )

    if not allow_placeholders:
        for match in PLACEHOLDER_PATTERN.finditer(text):
            key = ("leftover_placeholder", match.start(), match.end())
            if key in seen:
                continue
            seen.add(key)
            issues.append(
                {
                    "issue_type": "leftover_placeholder",
                    "start": match.start(),
                    "end": match.end(),
                    "snippet": _snippet(text, match.start(), match.end()),
                }
            )

    for match in re.finditer(r"\}\}", text):
        start, end = match.start(), match.end()
        if start in valid_closer_starts:
            continue
        key = ("orphan_closing", start, end)
        if key in seen:
            continue
        seen.add(key)
        issues.append(
            {
                "issue_type": "orphan_closing",
                "start": start,
                "end": end,
                "snippet": _snippet(text, start, end),
            }
        )

    return issues


def validate_text_quality(
    text: str,
    *,
    allow_placeholders: bool,
    limit: int = 10,
) -> Dict[str, Any]:
    issues = _collect_issues(
        text,
        allow_placeholders=allow_placeholders,
    )
    brace_residue_count = sum(
        1
        for issue in issues
        if issue["issue_type"] in {"duplicated_suffix", "orphan_closing"}
    )
    leftover_placeholder_count = sum(
        1 for issue in issues if issue["issue_type"] == "leftover_placeholder"
    )
    warnings = sorted({issue["issue_type"] for issue in issues})

    return {
        "valid": not issues,
        "brace_residue_count": brace_residue_count,
        "leftover_placeholder_count": leftover_placeholder_count,
        "text_quality_warnings": warnings,
        "issues": issues[:limit],
    }
