from __future__ import annotations

import re
from typing import Dict, List, Sequence, Set

from pipeline.data_augmentation.block3.contracts import (
    GenerationTier,
    PlaceholderEntry,
    SkeletonRecord,
)


HARDCODED_TYPES = {"date", "phone", "email", "postal_code"}
HARDCODED_NAME_PATTERNS = [
    r"(?i)phone", r"(?i)email", r"(?i)postal", r"(?i)zip", r"(?i)fax",
]

BAG_OF_WORDS_TYPES = {
    "organization", "person_name", "brand", "product",
    "location", "address", "free_text", "other",
}

NUMERIC_NAME_PATTERNS = [
    r"(?i)quantity", r"(?i)weight", r"(?i)number", r"(?i)count",
    r"(?i)amount", r"(?i)total", r"(?i)price", r"(?i)tax", r"(?i)rate",
    r"(?i)length", r"(?i)width", r"(?i)height", r"(?i)pallet", r"(?i)line_item",
]

CODE_NAME_PATTERNS = [
    r"(?i)code", r"(?i)ref", r"(?i)sku", r"(?i)model", r"(?i)vin",
    r"(?i)chassis", r"(?i)cnss", r"(?i)ice", r"(?i)rc", r"(?i)tax_id",
    r"(?i)fiscal", r"(?i)patente", r"(?i)licence",
]

CODEGEN_RULE_KEYWORDS = (
    "before", "after", "equal", "equals", "must equal",
    "less than", "greater than", "plus", "minus", "sum",
    "multiplied", "multiply", "divided", "divide", "=",
)

AMOUNT_LITERAL_PATTERNS = (
    r"(?i)amount_literal", r"(?i)amount_in_words",
    r"(?i)montant.*lettres", r"(?i)montant.*literal",
    r"(?i)total.*literal", r"(?i)letters", r"(?i)literal",
)

PERCENT_NAME_PATTERNS = [r"(?i)(^|_)(rate|percentage|percent)(_|$)"]


def _matches_any(name: str, patterns: list[str]) -> bool:
    return any(re.search(pat, name) for pat in patterns)


def _name_tokens(name: str) -> list[str]:
    return [t for t in re.split(r"[^A-Za-z0-9]+", name.casefold()) if t]


def _looks_like_amount_literal(entry: PlaceholderEntry) -> bool:
    haystacks = [entry.name, entry.description]
    return any(
        any(re.search(p, h) for p in AMOUNT_LITERAL_PATTERNS) for h in haystacks
    )


def _looks_like_code_identifier_family(name: str) -> bool:
    tokens = set(_name_tokens(name))
    if "tax" in tokens and "id" in tokens:
        return True
    if {"registration", "rc"} <= tokens:
        return True
    if {"social", "security", "cnss"} <= tokens:
        return True
    return bool(tokens & {"if", "patente", "cnss", "rc", "ice", "vin", "chassis"})


def _looks_like_percentage_family(name: str) -> bool:
    tokens = set(_name_tokens(name))
    if "tax" in tokens and ("rate" in tokens or "percentage" in tokens):
        return True
    return _matches_any(name, PERCENT_NAME_PATTERNS)


def is_codegen_rule_text(rule_text: str) -> bool:
    normalized = rule_text.lower().strip()
    return any(keyword in normalized for keyword in CODEGEN_RULE_KEYWORDS)


def extract_placeholder_refs(
    rule_text: str, candidate_names: Sequence[str],
) -> Set[str]:
    found: Set[str] = set()
    for name in sorted(candidate_names, key=len, reverse=True):
        pattern = r"(?<![A-Za-z0-9_])(?:\{\{)?%s(?:\}\})?(?![A-Za-z0-9_])" % (
            re.escape(name)
        )
        if re.search(pattern, rule_text):
            found.add(name)
    return found


# Semantic vtype values that should NOT be overridden by name-pattern heuristics
_SEMANTIC_BOW_TYPES = {"organization", "person_name", "free_text"}


def classify_placeholder(entry: PlaceholderEntry) -> GenerationTier:
    vtype = entry.value_type.lower().strip()
    name = entry.name.lower().strip()

    # 1. Rules with constraint keywords → CODE_GEN (highest priority)
    if entry.rules and any(
        keyword in " ".join(entry.rules).lower()
        for keyword in ("before", "after", "equal", "sum", "match", "linked", "=")
    ):
        return GenerationTier.CODE_GEN

    # 2. Amount literals → PASSTHROUGH
    if _looks_like_amount_literal(entry):
        return GenerationTier.PASSTHROUGH

    # 3. Unambiguous hardcoded types by vtype
    if vtype in HARDCODED_TYPES:
        return GenerationTier.HARDCODED
    if _matches_any(name, HARDCODED_NAME_PATTERNS):
        return GenerationTier.HARDCODED

    # 4. Semantic vtype takes priority over name-pattern heuristics
    #    Prevents "reference_client" (vtype=organization) from routing to HARDCODED
    if vtype in _SEMANTIC_BOW_TYPES:
        return GenerationTier.BAG_OF_WORDS

    # 5. Code/identifier patterns (only reached if vtype is NOT semantic)
    if (
        vtype in ("alphanumeric_code", "code")
        or _looks_like_code_identifier_family(name)
        or _matches_any(name, CODE_NAME_PATTERNS)
    ):
        return GenerationTier.HARDCODED

    # 6. Numeric/monetary by vtype
    if vtype == "numeric" or vtype == "monetary_amount":
        return GenerationTier.HARDCODED
    if _looks_like_percentage_family(name):
        return GenerationTier.HARDCODED
    if _matches_any(name, NUMERIC_NAME_PATTERNS):
        return GenerationTier.HARDCODED

    # 7. Remaining BOW types (address, location, brand, product, other)
    if vtype in BAG_OF_WORDS_TYPES:
        return GenerationTier.BAG_OF_WORDS

    return GenerationTier.BAG_OF_WORDS


def triage_skeleton(skeleton: SkeletonRecord) -> Dict[str, GenerationTier]:
    assignments: Dict[str, GenerationTier] = {}
    for name, entry in skeleton.all_placeholders.items():
        assignments[name] = classify_placeholder(entry)

    placeholder_names = list(skeleton.all_placeholders.keys())

    for entry in skeleton.all_placeholders.values():
        for rule in entry.rules:
            if not is_codegen_rule_text(rule):
                continue
            referenced = extract_placeholder_refs(rule, placeholder_names)
            referenced.add(entry.name)
            for ref_name in referenced:
                if ref_name in assignments:
                    assignments[ref_name] = GenerationTier.CODE_GEN

    for rule in skeleton.global_rules:
        if not is_codegen_rule_text(rule):
            continue
        referenced = extract_placeholder_refs(rule, placeholder_names)
        for ref_name in referenced:
            assignments[ref_name] = GenerationTier.CODE_GEN

    return assignments
