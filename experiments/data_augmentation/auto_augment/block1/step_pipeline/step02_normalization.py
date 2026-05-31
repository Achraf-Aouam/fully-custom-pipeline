from __future__ import annotations

import json
import math
import re
import unicodedata
from datetime import datetime
from typing import Any, Iterable, List, Optional, Tuple


FLEX_PUNCT = set("-/.,:;()[]{}") | {"'", '"'}
OCR_NOISE_CHARS = set("`´^~|•·*_=+<>")
DATE_PARSE_FORMATS = [
    "%d/%m/%Y",
    "%d/%m/%y",
    "%d-%m-%Y",
    "%d-%m-%y",
    "%d.%m.%Y",
    "%d.%m.%y",
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%Y.%m.%d",
]


def json_value_to_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def placeholder_for(key: str) -> str:
    return "{{" + key + "}}"


def is_word_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def boundary_ok(text: str, start: int, end: int) -> bool:
    if start > 0 and is_word_char(text[start - 1]):
        return False
    if end < len(text) and is_word_char(text[end]):
        return False
    return True


DATE_PREFIX_TOKENS = {"le", "de", "du", "au"}


def date_boundary_ok(text: str, start: int, end: int) -> bool:
    """Allow tight date prefixes like `le03/01/2025` without loosening general matching."""
    if end < len(text) and is_word_char(text[end]):
        return False
    if start == 0:
        return True
    if not is_word_char(text[start - 1]):
        return True

    prefix_start = start - 1
    while prefix_start > 0 and text[prefix_start - 1].isalpha():
        prefix_start -= 1
    prefix = text[prefix_start:start].casefold()
    return prefix in DATE_PREFIX_TOKENS


def span_overlaps_any(start: int, end: int, spans: Iterable[Tuple[int, int]]) -> bool:
    for other_start, other_end in spans:
        if start < other_end and end > other_start:
            return True
    return False


def overlap(span_a: Tuple[int, int], span_b: Tuple[int, int]) -> bool:
    return span_a[0] < span_b[1] and span_b[0] < span_a[1]


def parse_date(value: str) -> Optional[datetime]:
    for fmt in DATE_PARSE_FORMATS:
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    return None


FRENCH_MONTHS = {
    1: ("janvier", "janv", "jan"),
    2: ("février", "févr", "fev"),
    3: ("mars", "mars", "mar"),
    4: ("avril", "avr", "avr"),
    5: ("mai", "mai", "mai"),
    6: ("juin", "juin", "jun"),
    7: ("juillet", "juil", "jul"),
    8: ("août", "août", "aug"),
    9: ("septembre", "sept", "sep"),
    10: ("octobre", "oct", "oct"),
    11: ("novembre", "nov", "nov"),
    12: ("décembre", "déc", "dec"),
}

ENGLISH_MONTHS_ABBR = {
    1: "Jan",
    2: "Feb",
    3: "Mar",
    4: "Apr",
    5: "May",
    6: "Jun",
    7: "Jul",
    8: "Aug",
    9: "Sep",
    10: "Oct",
    11: "Nov",
    12: "Dec",
}


def date_variants(value: str) -> List[str]:
    parsed = parse_date(value)
    if parsed is None:
        return []

    day = parsed.day
    month = parsed.month
    year4 = parsed.year
    year2 = year4 % 100
    variants = [
        f"{day:02d}/{month:02d}/{year4:04d}",
        f"{day:02d}/{month:02d}/{year2:02d}",
        f"{day}/{month}/{year4:04d}",
        f"{day}/{month}/{year2:02d}",
        f"{day:02d}-{month:02d}-{year4:04d}",
        f"{day:02d}-{month:02d}-{year2:02d}",
        f"{day:02d}.{month:02d}.{year4:04d}",
        f"{day:02d}.{month:02d}.{year2:02d}",
        f"{year4:04d}-{month:02d}-{day:02d}",
        f"{year4:04d}/{month:02d}/{day:02d}",
        f"{year4:04d}.{month:02d}.{day:02d}",
    ]
    # Month-name variants (French + English)
    fr_long, fr_short, _ = FRENCH_MONTHS[month]
    en_abbr = ENGLISH_MONTHS_ABBR[month]
    for m_name in [fr_long, fr_short, en_abbr, en_abbr.lower()]:
        variants.append(f"{day} {m_name} {year4}")
        variants.append(f"{day:02d} {m_name} {year4}")
        variants.append(f"{day} {m_name} {year2:02d}")
    return list(dict.fromkeys(variants))


def build_whitespace_pattern(value: str) -> str:
    tokens: List[Tuple[str, str]] = []
    buffer: List[str] = []
    for ch in value:
        if ch.isspace():
            if buffer:
                tokens.append(("text", "".join(buffer)))
                buffer = []
            tokens.append(("space", ""))
        elif ch in FLEX_PUNCT:
            if buffer:
                tokens.append(("text", "".join(buffer)))
                buffer = []
            tokens.append(("punct", ch))
        else:
            buffer.append(ch)
    if buffer:
        tokens.append(("text", "".join(buffer)))

    pattern_parts: List[str] = []
    for kind, token in tokens:
        if kind == "text":
            pattern_parts.append(re.escape(token))
        elif kind == "space":
            pattern_parts.append(r"\s+")
        else:
            pattern_parts.append(r"\s*" + re.escape(token) + r"\s*")
    return "".join(pattern_parts)


def normalize_for_fuzzy(text: str) -> str:
    normalized_chars: List[str] = []
    for ch in text:
        pieces = unicodedata.normalize("NFKD", ch)
        for piece in pieces:
            if unicodedata.combining(piece):
                continue
            piece = piece.casefold()
            if piece.isalnum():
                normalized_chars.append(piece)
            elif piece.isspace() or piece in FLEX_PUNCT or piece in OCR_NOISE_CHARS:
                normalized_chars.append(" ")
            else:
                normalized_chars.append(" ")
    return " ".join("".join(normalized_chars).split())


def tokenize_segments(text: str) -> List[Tuple[int, int, str]]:
    return [
        (match.start(), match.end(), match.group(0))
        for match in re.finditer(r"\S+", text)
    ]


def compact_preview(text: str, limit: int = 120) -> str:
    text = text.replace("\n", " / ")
    return text if len(text) <= limit else text[: limit - 3] + "..."


def position_to_line_col(text: str, index: int) -> Tuple[int, int]:
    line = text.count("\n", 0, index) + 1
    last_newline = text.rfind("\n", 0, index)
    if last_newline == -1:
        return line, index + 1
    return line, index - last_newline


def is_numeric_value(value: Any) -> bool:
    """Check if a value is numeric (int or float) and finite."""
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return isinstance(value, int) or math.isfinite(value)
    return False


def numeric_variants(value: Any) -> List[str]:
    """For numeric GT values, generate French/international formatting variants.

    E.g. 5944.05 -> ["5944.05", "5944,05", "5 944,05", "5.944,05", "5 944.05"]
    """
    if not is_numeric_value(value):
        return []

    variants: List[str] = []
    num = float(value)
    is_int = isinstance(value, int) or num == int(num)

    if is_int:
        int_val = int(num)
        plain = str(int_val)
        variants.append(plain)
        # Thousands separators for large numbers
        if abs(int_val) >= 1000:
            # Space separator: "5 944"
            formatted = f"{int_val:,}".replace(",", " ")
            variants.append(formatted)
            # Dot separator: "5.944"
            formatted_dot = f"{int_val:,}".replace(",", ".")
            variants.append(formatted_dot)
            # Comma separator: "5,944"
            variants.append(f"{int_val:,}")
        # Also represent as decimal: "5944.00", "5944,00"
        variants.append(f"{num:.2f}")
        variants.append(f"{num:.2f}".replace(".", ","))
    else:
        # Decimal number
        plain = f"{num:.2f}"  # "5944.05"
        variants.append(plain)
        # Comma decimal: "5944,05"
        variants.append(plain.replace(".", ","))

        int_part = int(num)
        if abs(int_part) >= 1000:
            # Space + comma: "5 944,05"
            int_formatted_space = f"{int_part:,}".replace(",", " ")
            dec_part = plain.split(".")[1]
            variants.append(f"{int_formatted_space},{dec_part}")
            # Dot + comma: "5.944,05"
            int_formatted_dot = f"{int_part:,}".replace(",", ".")
            variants.append(f"{int_formatted_dot},{dec_part}")
            # Space + dot: "5 944.05"
            variants.append(f"{int_formatted_space}.{dec_part}")
            # Comma + dot: "5,944.05"
            variants.append(f"{int_part:,}.{dec_part}")

        # No trailing zeros: "5944.5" vs "5944.50"
        stripped = f"{num:g}"
        if stripped not in variants:
            variants.append(stripped)
        stripped_comma = stripped.replace(".", ",")
        if stripped_comma not in variants:
            variants.append(stripped_comma)

    # Append common OCR currencies as suffixes so strict matching can still win.
    currency_suffixes = ["MAD", "DH", "DHS", "EUR", "USD", "€", "$"]
    for base in list(dict.fromkeys(variants)):
        for suffix in currency_suffixes:
            variants.append(f"{base} {suffix}")
            variants.append(f"{base}{suffix}")

    return list(dict.fromkeys(variants))
