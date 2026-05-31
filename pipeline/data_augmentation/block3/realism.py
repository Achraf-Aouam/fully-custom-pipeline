"""Surface-form rendering and OCR noise simulation for Block 3 augmentation."""
from __future__ import annotations

import random
import re
from datetime import datetime
from typing import Any, Dict, Optional

from pipeline.data_augmentation.block3.contracts import PlaceholderEntry


_DATE_FORMATS = (
    "%Y-%m-%d",
    "%d/%m/%Y",
    "%d-%m-%Y",
    "%d.%m.%Y",
    "%Y/%m/%d",
)

_FRENCH_MONTHS = {
    1: ("janvier", "jan."),
    2: ("février", "fév."),
    3: ("mars", "mars"),
    4: ("avril", "avr."),
    5: ("mai", "mai"),
    6: ("juin", "juin"),
    7: ("juillet", "juil."),
    8: ("août", "août"),
    9: ("septembre", "sep."),
    10: ("octobre", "oct."),
    11: ("novembre", "nov."),
    12: ("décembre", "déc."),
}

_CHAR_SUBSTITUTIONS = {
    "0": "O",
    "O": "0",
    "1": "I",
    "I": "1",
    "5": "S",
    "S": "5",
    "8": "B",
    "B": "8",
}

# WS2.3: Field-specific OCR substitution maps
_DATE_OCR_SUBS = {"/": "-", "-": "/", ".": "/", "0": "O", "1": "l"}
_NUMERIC_OCR_SUBS = {",": ".", ".": ",", "0": "O", "1": "l", "5": "S"}
_NAME_OCR_SUBS = {
    "é": "e", "è": "e", "ê": "e", "ë": "e",
    "à": "a", "â": "a", "ä": "a",
    "ù": "u", "û": "u", "ü": "u",
    "î": "i", "ï": "i",
    "ô": "o", "ö": "o",
    "ç": "c",
    "0": "O", "O": "0",
}
_PHONE_OCR_SUBS = {"0": "O", "1": "l", "6": "b", "8": "B", " ": ""}


def _parse_date(value: str) -> datetime | None:
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    return None


def render_surface_value(
    entry: PlaceholderEntry,
    value: Any,
    *,
    rng: random.Random,
) -> str:
    text = "" if value is None else str(value)
    if not text:
        return text

    value_type = entry.value_type.casefold()

    # WS2.2: Expanded date formats
    if value_type == "date":
        parsed = _parse_date(text)
        if parsed:
            month_full, month_abbr = _FRENCH_MONTHS[parsed.month]
            variants = [
                parsed.strftime("%Y-%m-%d"),
                parsed.strftime("%d/%m/%Y"),
                parsed.strftime("%d-%m-%Y"),
                parsed.strftime("%d.%m.%Y"),
                # New: short year
                parsed.strftime("%d/%m/%y"),
                # New: French month name
                f"{parsed.day} {month_full} {parsed.year}",
                f"{parsed.day} {month_full.capitalize()} {parsed.year}",
                # New: French abbreviation
                f"{parsed.day} {month_abbr} {parsed.year}",
                # New: compact no-separator
                parsed.strftime("%d%m%Y"),
            ]
            return rng.choice(variants)

    # WS2.2: Expanded numeric/monetary formats
    if value_type in {"numeric", "monetary_amount"}:
        compact = text.replace(" ", "")
        if re.fullmatch(r"-?\d+(?:[.,]\d+)?", compact):
            normalized = compact.replace(",", ".")
            whole, dot, fraction = normalized.partition(".")

            # Different grouping styles
            grouping_style = rng.choice(["space", "dot", "none"])
            whole_groups = []
            w = whole.lstrip("-")
            sign = "-" if whole.startswith("-") else ""
            while w:
                whole_groups.append(w[-3:])
                w = w[:-3]
            if grouping_style == "space":
                grouped = " ".join(reversed(whole_groups))
            elif grouping_style == "dot":
                grouped = ".".join(reversed(whole_groups))
            else:
                grouped = "".join(reversed(whole_groups))
            grouped = sign + grouped

            rendered = grouped
            if dot:
                decimal = "," if rng.random() < 0.6 else "."
                rendered += decimal + fraction
            elif value_type == "monetary_amount" and rng.random() < 0.2:
                # Round amounts without decimals
                rendered = grouped

            if value_type == "monetary_amount" and rng.random() < 0.35:
                suffix = rng.choice([" MAD", " DH", " Dhs", " dhs"])
                if rng.random() < 0.3:
                    rendered = suffix.strip() + " " + rendered
                else:
                    rendered += suffix
            return rendered

    # WS2.2: Expanded name/org casing
    if value_type in {"organization", "person_name"}:
        variants = [text, text.upper(), text.title()]
        if value_type == "person_name" and " " in text:
            parts = text.split()
            variants.append(parts[0].upper() + " " + " ".join(p.title() for p in parts[1:]))
        return rng.choice(list(dict.fromkeys(variants)))

    if value_type == "address":
        variants = [
            text,
            re.sub(r"\s*,\s*", ", ", text),
            text.replace(",", "\n", 1) if "," in text else text,
        ]
        return rng.choice(list(dict.fromkeys(variants)))

    # WS2.2: Phone rendering
    if value_type == "phone":
        digits = re.sub(r"[^\d+]", "", text)
        if len(digits) >= 10:
            variants = [text]
            # Compact
            variants.append(digits)
            # Dot-separated
            if digits.startswith("+"):
                core = digits[4:]  # skip +212
                variants.append(f"+212 {'.'.join(core[i:i+2] for i in range(0, len(core), 2))}")
            elif digits.startswith("0") and len(digits) == 10:
                variants.append(".".join(digits[i:i+2] for i in range(0, 10, 2)))
                variants.append(f"+212 {digits[1:]}")
                # Space-separated
                variants.append(f"{digits[:2]} {digits[2:4]} {digits[4:6]} {digits[6:8]} {digits[8:]}")
            return rng.choice(list(dict.fromkeys(variants)))

    return text


def apply_ocr_noise(
    text: str,
    *,
    rng: random.Random,
    level: float,
) -> str:
    if not text or level <= 0:
        return text

    chars = list(text)
    substitutions = max(1, int(len(chars) * min(level, 0.1))) if len(chars) > 10 else 0
    candidate_indexes = [
        idx for idx, ch in enumerate(chars)
        if ch in _CHAR_SUBSTITUTIONS or ch == " "
    ]
    rng.shuffle(candidate_indexes)

    for idx in candidate_indexes[:substitutions]:
        ch = chars[idx]
        if ch == " " and rng.random() < 0.4:
            chars[idx] = ""
        elif ch in _CHAR_SUBSTITUTIONS:
            chars[idx] = _CHAR_SUBSTITUTIONS[ch]

    noisy = "".join(chars)
    noisy = re.sub(r" {2,}", " ", noisy)
    return noisy


def _apply_substitution_noise(
    text: str,
    sub_map: Dict[str, str],
    *,
    rng: random.Random,
    rate: float = 0.15,
) -> str:
    """Apply character-level substitution noise from a type-specific map."""
    if not text:
        return text
    chars = list(text)
    for i, ch in enumerate(chars):
        if ch in sub_map and rng.random() < rate:
            chars[i] = sub_map[ch]
    return "".join(chars)


def _ocr_substitution_map(entry: PlaceholderEntry | None) -> Dict[str, str]:
    if entry is None:
        return _CHAR_SUBSTITUTIONS

    vtype = entry.value_type.casefold()
    if vtype == "date":
        return _DATE_OCR_SUBS
    if vtype in {"numeric", "monetary_amount"}:
        return _NUMERIC_OCR_SUBS
    if vtype in {"person_name", "organization"}:
        return _NAME_OCR_SUBS
    if vtype == "phone":
        return _PHONE_OCR_SUBS
    return _CHAR_SUBSTITUTIONS


def apply_field_aware_ocr_noise_to_value(
    text: str,
    entry: PlaceholderEntry | None,
    *,
    rng: random.Random,
    rate: float = 0.12,
) -> str:
    """Apply field-type-specific OCR noise to a rendered value."""
    if not text:
        return text
    return _apply_substitution_noise(
        text,
        _ocr_substitution_map(entry),
        rng=rng,
        rate=rate,
    )


def apply_field_aware_ocr_noise(
    text: str,
    canonical_values: Dict[str, Any],
    placeholder_entries: Dict[str, PlaceholderEntry],
    *,
    rng: random.Random,
    rate: float = 0.12,
) -> str:
    """WS2.3: Apply field-type-specific OCR noise to rendered values in the text."""
    if not text:
        return text

    for name, value in canonical_values.items():
        val_str = str(value) if value is not None else ""
        if not val_str or val_str not in text:
            continue
        entry = placeholder_entries.get(name)
        noisy_val = apply_field_aware_ocr_noise_to_value(
            val_str,
            entry,
            rng=rng,
            rate=rate,
        )
        if noisy_val != val_str:
            text = text.replace(val_str, noisy_val, 1)

    return text
