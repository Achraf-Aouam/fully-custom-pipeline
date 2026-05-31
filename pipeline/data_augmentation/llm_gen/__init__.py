"""LLM-based document generation module.

Generates synthetic documents and skeleton templates via few-shot LLM prompting.
Supports 4 modes (similar/novel x ready-to-use/skeleton) and 2 ready-mode
strategies (A: originals-only, B: template+original pair).

Skeleton outputs integrate with Block 3 via the bridge module.
"""
