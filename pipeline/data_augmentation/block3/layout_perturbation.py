"""F9: Layout/structure perturbation for augmented documents.

Applies random structural variations to filled document text so that
samples from the same skeleton are not structurally identical.
"""
from __future__ import annotations

import random
import re


def perturb_layout(
    text: str,
    *,
    rng: random.Random,
    intensity: float = 0.3,
) -> str:
    """Apply random layout perturbations to filled document text.

    Args:
        text: The filled document markdown text.
        rng: Seeded random instance for reproducibility.
        intensity: 0.0-1.0 controls perturbation aggressiveness.
    """
    if not text or intensity <= 0:
        return text

    lines = text.split("\n")
    result: list[str] = []

    for i, line in enumerate(lines):
        # Skip table rows (contain |) to preserve table structure
        if "|" in line and line.strip().startswith("|"):
            result.append(line)
            continue

        # Random blank line insertion between non-empty lines
        if (
            line.strip()
            and i > 0
            and result
            and result[-1].strip()
            and rng.random() < 0.15 * intensity
        ):
            result.append("")

        # Random indent/dedent for non-header, non-empty lines
        if line.strip() and not line.strip().startswith("#") and rng.random() < 0.12 * intensity:
            spaces = rng.randint(1, 3)
            if rng.random() < 0.5 and line.startswith(" "):
                # Dedent: remove up to `spaces` leading spaces
                line = line[min(spaces, len(line) - len(line.lstrip())):]
            else:
                line = " " * spaces + line

        # Whitespace normalization noise: double spaces or collapse
        if rng.random() < 0.10 * intensity:
            if "  " in line:
                line = re.sub(r" {2,}", " ", line)
            elif " " in line.strip():
                pos = line.find(" ", len(line) - len(line.lstrip()))
                if pos > 0:
                    line = line[:pos] + "  " + line[pos + 1:]

        # Separator variation
        stripped = line.strip()
        if stripped in ("---", "===", "***", "- - -") and rng.random() < 0.3 * intensity:
            alternatives = ["---", "===", "***", "- - -", "────"]
            alternatives = [a for a in alternatives if a != stripped]
            line = rng.choice(alternatives)

        # Random blank line removal (collapse consecutive blanks)
        if not line.strip() and result and not result[-1].strip() and rng.random() < 0.2 * intensity:
            continue

        result.append(line)

    return "\n".join(result)
