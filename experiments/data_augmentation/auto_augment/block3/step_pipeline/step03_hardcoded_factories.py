from __future__ import annotations

import math
import random
import re
import string
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional

from auto_augment.block3.step_pipeline.contracts import FactorySpec, GenerationTier, PlaceholderEntry


# ═══════════════════════════════════════════════════════════════════════════
#  Built-in value lists
# ═══════════════════════════════════════════════════════════════════════════

MOROCCAN_FIRST_NAMES = [
    "Mohamed", "Ahmed", "Youssef", "Omar", "Karim", "Hassan", "Rachid",
    "Said", "Mustapha", "Ali", "Ibrahim", "Khalid", "Adil", "Jamal",
    "Abdelkader", "Nabil", "Mehdi", "Reda", "Hamza", "Zakaria",
    "Fatima", "Khadija", "Aicha", "Maryam", "Soukaina", "Nawal",
    "Salma", "Layla", "Samira", "Houda", "Nadia", "Zineb", "Amina",
    "Hanane", "Sara", "Imane", "Loubna", "Hayat", "Wafae", "Rajae",
    "Mostafa", "Brahim", "Abdellah", "Driss", "Hicham", "Fouad",
    "Aziz", "Anas", "Badr", "Ismail", "Othmane", "Taha", "Ilyas",
    "Soufiane", "Ayoub", "Abderrahim", "Lahcen", "Mounir", "Noreddine",
    "Saad", "Younes", "Moha", "Hafid", "Abdessamad", "Charaf",
    "Latifa", "Malika", "Rachida", "Hasna", "Karima", "Najat",
    "Meriem", "Sanae", "Ghizlane", "Touria", "Asma", "Dounia",
    "Ikram", "Basma", "Hajar", "Manal", "Rim", "Laila", "Noura",
    "Amal", "Btissam", "Siham", "Maha", "Saida", "Souad", "Fatiha",
]

MOROCCAN_LAST_NAMES = [
    "AOUAM", "ALAMI", "BENNIS", "BENNANI", "BERRADA", "BOUCHTA",
    "EL AMRANI", "EL FASSI", "EL IDRISSI", "EL KABBAJ", "EL MANSOURI",
    "EZZAHIRI", "FILALI", "GUENNOUN", "HAJJI", "IDRISSI",
    "JAIDI", "KADIRI", "LAHLOU", "LAMRANI", "MEKOUAR", "NACIRI",
    "OUAZZANI", "BENKIRANE", "CHAOUI", "DOUKKALI", "FASSI FIHRI",
    "GHARBAOUI", "HARIRI", "KETTANI", "MDAGHRI", "SQALLI",
    "TAZI", "ZNIBER", "BOUAZZA", "CHRAIBI", "DAOUDI", "ESSAADI",
    "FIKRI", "GHARBI", "HMIMOU", "JABRI", "KACIMI", "LOUDIYI",
    "MESKINI", "NAJI", "OTMANI", "RADI", "SEFRIOUI", "TOUHAMI",
    "ADFE", "BELHAJ", "CHAKIB", "EL OUAFI", "FAIZ", "HILAL",
    "MOUSSAOUI", "RAHMOUNI", "SLIMANI", "ZEROUAL", "AOUNI",
]

MOROCCAN_CITIES = [
    "Casablanca", "Rabat", "Marrakech", "Fès", "Tanger", "Agadir",
    "Meknès", "Oujda", "Kénitra", "Tétouan", "Safi", "El Jadida",
    "Nador", "Mohammedia", "Béni Mellal", "Khouribga", "Taza",
    "Settat", "Berrechid", "Khémisset", "Inezgane", "Larache",
    "Guelmim", "Errachidia", "Ouarzazate", "Essaouira", "Tiznit",
    "Taroudant", "Chefchaouen", "Al Hoceima", "Ifrane", "Azrou",
    "Dakhla", "Laayoune", "Tan-Tan", "Midelt", "Sidi Kacem",
    "Taourirt", "Sidi Slimane", "Berkane", "Fquih Ben Salah",
    "Souk El Arbaa", "Youssoufia", "Sidi Bennour", "Aïn Harrouda",
]

MOROCCAN_COMPANY_SUFFIXES = [
    "SARL", "SA", "SAS", "SARL AU", "SNC", "Auto-Entrepreneur",
]

CODE_IDENTIFIER_TOKENS = {"if", "patente", "cnss", "rc", "ice", "vin", "chassis"}


# ═══════════════════════════════════════════════════════════════════════════
#  Factory functions
# ═══════════════════════════════════════════════════════════════════════════


def _generate_date(
    *,
    start_year: int = 2020,
    end_year: int = 2026,
    fmt: str = "dd/mm/yyyy",
) -> str:
    """Generate a random date in the given range."""
    start = datetime(start_year, 1, 1)
    end = datetime(end_year, 12, 31)
    delta = (end - start).days
    d = start + timedelta(days=random.randint(0, max(delta, 1)))
    if fmt == "dd/mm/yyyy":
        return d.strftime("%d/%m/%Y")
    elif fmt == "dd/mm/yy":
        return d.strftime("%d/%m/%y")
    elif fmt == "yyyy-mm-dd":
        return d.strftime("%Y-%m-%d")
    elif fmt == "dd-mm-yyyy":
        return d.strftime("%d-%m-%Y")
    else:
        return d.strftime("%d/%m/%Y")


def _generate_dates_batch(n: int = 100) -> List[str]:
    """Generate n random dates."""
    return [_generate_date() for _ in range(n)]


def _generate_phone_moroccan() -> str:
    """Generate a Moroccan phone number."""
    prefix = random.choice(["05", "06", "07"])
    parts = [prefix + str(random.randint(10, 99))]
    for _ in range(3):
        parts.append(str(random.randint(10, 99)))
    sep = random.choice([" ", "-", "."])
    return sep.join(parts)


def _generate_phones_batch(n: int = 100) -> List[str]:
    return [_generate_phone_moroccan() for _ in range(n)]


def _generate_email(first_name: str = "", last_name: str = "") -> str:
    """Generate a plausible email address."""
    if not first_name:
        first_name = random.choice(MOROCCAN_FIRST_NAMES).lower()
    if not last_name:
        last_name = random.choice(MOROCCAN_LAST_NAMES).lower().replace(" ", "")
    domains = [
        "gmail.com", "yahoo.fr", "hotmail.com", "outlook.com",
        "menara.ma", "live.fr", "gmail.fr", "yahoo.com",
    ]
    sep = random.choice([".", "_", ""])
    return f"{first_name.lower()}{sep}{last_name.lower()}@{random.choice(domains)}"


def _generate_emails_batch(n: int = 100) -> List[str]:
    return [_generate_email() for _ in range(n)]


def _generate_numeric_value(canonical: Optional[str] = None) -> str:
    """Generate a numeric value with magnitude similar to the canonical."""
    if canonical:
        # Parse the canonical to understand magnitude
        cleaned = re.sub(r"[^\d.]", "", str(canonical))
        try:
            ref = float(cleaned) if cleaned else 100
        except ValueError:
            ref = 100
        magnitude = max(1, 10 ** (len(str(int(ref))) - 1))
        value = random.randint(magnitude, magnitude * 10 - 1)
        return str(value)
    return str(random.randint(1, 9999))


def _generate_numeric_batch(
    n: int = 100, canonical: Optional[str] = None
) -> List[str]:
    return [_generate_numeric_value(canonical) for _ in range(n)]


def _generate_monetary_amount(canonical: Optional[str] = None) -> str:
    """Generate a monetary amount."""
    if canonical:
        cleaned = re.sub(r"[^\d.,]", "", str(canonical))
        cleaned = cleaned.replace(",", ".")
        try:
            ref = float(cleaned) if cleaned else 1000.0
        except ValueError:
            ref = 1000.0
        magnitude = max(10.0, ref * 0.1)
        value = round(random.uniform(magnitude, ref * 3), 2)
    else:
        value = round(random.uniform(100, 50000), 2)
    # Format with 2 decimal places
    return f"{value:.2f}"


def _generate_monetary_batch(
    n: int = 100, canonical: Optional[str] = None
) -> List[str]:
    return [_generate_monetary_amount(canonical) for _ in range(n)]


def _generate_percentage_value(canonical: Optional[str] = None) -> str:
    base_values = [0, 5, 7, 10, 14, 20]
    include_symbol = canonical is not None and "%" in str(canonical)
    chosen = random.choice(base_values)
    return f"{chosen}%" if include_symbol else str(chosen)


def _generate_percentage_batch(
    n: int = 100, canonical: Optional[str] = None
) -> List[str]:
    values = set()
    attempts = 0
    while len(values) < min(n, 6) and attempts < n * 5:
        values.add(_generate_percentage_value(canonical))
        attempts += 1
    return list(values)


def _generate_alphanumeric_code(canonical: Optional[str] = None) -> str:
    """Generate an alphanumeric code similar in structure to the canonical."""
    if not canonical:
        length = random.randint(5, 10)
        return "".join(random.choices(string.ascii_uppercase + string.digits, k=length))

    # Analyse the canonical structure
    pattern_chars: List[str] = []
    for ch in str(canonical):
        if ch.isdigit():
            pattern_chars.append(random.choice(string.digits))
        elif ch.isalpha():
            if ch.isupper():
                pattern_chars.append(random.choice(string.ascii_uppercase))
            else:
                pattern_chars.append(random.choice(string.ascii_lowercase))
        else:
            pattern_chars.append(ch)  # preserve separators like '-', '/'
    return "".join(pattern_chars)


def _generate_code_batch(
    n: int = 100, canonical: Optional[str] = None
) -> List[str]:
    values = set()
    attempts = 0
    while len(values) < n and attempts < n * 5:
        values.add(_generate_alphanumeric_code(canonical))
        attempts += 1
    return list(values)


def _name_tokens(name: str) -> set[str]:
    return {token for token in re.split(r"[^A-Za-z0-9]+", name.casefold()) if token}


def _looks_like_code_identifier_family(name: str) -> bool:
    tokens = _name_tokens(name)
    if "tax" in tokens and "id" in tokens:
        return True
    if {"registration", "rc"} <= tokens:
        return True
    if {"social", "security", "cnss"} <= tokens:
        return True
    return bool(tokens & CODE_IDENTIFIER_TOKENS)


def _looks_like_percentage_family(name: str) -> bool:
    tokens = _name_tokens(name)
    if "tax" in tokens and ("rate" in tokens or "percentage" in tokens):
        return True
    return bool(tokens & {"rate", "percentage", "percent"})


def _looks_like_amount_literal(entry: PlaceholderEntry) -> bool:
    text = f"{entry.name} {entry.description}".casefold()
    return any(
        marker in text
        for marker in (
            "amount_literal",
            "amount_in_words",
            "montant",
            "literal",
            "lettres",
        )
    ) and any(
        marker in text for marker in ("literal", "words", "lettres", "amount")
    )


def _generate_postal_code() -> str:
    return str(random.randint(10000, 99999))


def _generate_postal_codes_batch(n: int = 100) -> List[str]:
    return [_generate_postal_code() for _ in range(n)]


def _generate_person_names_batch(n: int = 100) -> List[str]:
    """Generate full person names."""
    names = set()
    while len(names) < n:
        first = random.choice(MOROCCAN_FIRST_NAMES)
        last = random.choice(MOROCCAN_LAST_NAMES)
        names.add(f"{first} {last}")
    return list(names)


def _generate_first_names_batch(n: int = 100) -> List[str]:
    return list(set(random.choices(MOROCCAN_FIRST_NAMES, k=n * 2)))[:n]


def _generate_last_names_batch(n: int = 100) -> List[str]:
    return list(set(random.choices(MOROCCAN_LAST_NAMES, k=n * 2)))[:n]


def _generate_cities_batch(n: int = 100) -> List[str]:
    return MOROCCAN_CITIES[:n]


def _generate_addresses_batch(n: int = 80) -> List[str]:
    """Generate Moroccan-style addresses."""
    streets = [
        "AVENUE HASSAN II", "BOULEVARD MOHAMMED V", "RUE ALLAL BEN ABDELLAH",
        "AVENUE DES FAR", "BOULEVARD ZERKTOUNI", "RUE IBN TACHFINE",
        "AVENUE MOULAY ISMAIL", "BOULEVARD D'ANFA", "RUE DE FES",
        "AVENUE ABDELKRIM EL KHATTABI", "BOULEVARD BIR ANZARANE",
        "ROUTE DE TETOUAN", "ROUTE D'EL JADIDA", "ZONE INDUSTRIELLE",
        "QUARTIER INDUSTRIEL", "AVENUE ROYALE", "RUE DE MARRAKECH",
        "BOULEVARD DE LA RESISTANCE", "AVENUE LALLA YACOUT",
        "ROUTE DE RABAT", "RUE PATRICE LUMUMBA",
    ]
    addresses = set()
    while len(addresses) < n:
        street = random.choice(streets)
        city = random.choice(MOROCCAN_CITIES)
        num = random.randint(1, 500) if random.random() > 0.4 else ""
        prefix = f"{num}, " if num else ""
        addresses.add(f"{prefix}{street}\n{city} - MA")
    return list(addresses)


# ═══════════════════════════════════════════════════════════════════════════
#  Main factory builder
# ═══════════════════════════════════════════════════════════════════════════


def build_hardcoded_factory(
    entry: PlaceholderEntry,
    *,
    n_values: int = 100,
) -> Optional[FactorySpec]:
    """Build a hardcoded factory for a placeholder that qualifies for Tier 1.

    Returns None if the placeholder cannot be handled by a hardcoded factory.
    """
    vtype = entry.value_type.lower().strip()
    name = entry.name.lower().strip()
    canonical = entry.canonical_value

    factory_builders: Dict[str, Callable[[], List[Any]]] = {}

    # Date factories
    if vtype == "date" or "date" in name:
        factory_builders["date"] = _generate_dates_batch
        values = _generate_dates_batch(n_values)
        return FactorySpec(
            placeholder_name=entry.name,
            tier=GenerationTier.HARDCODED,
            value_type=vtype,
            values=values,
            generation_note=f"Hardcoded date factory ({n_values} values)",
        )

    # Phone factories
    if vtype == "phone" or "phone" in name or "fax" in name or "tel" in name:
        values = _generate_phones_batch(n_values)
        return FactorySpec(
            placeholder_name=entry.name,
            tier=GenerationTier.HARDCODED,
            value_type=vtype,
            values=values,
            generation_note=f"Hardcoded Moroccan phone factory ({n_values} values)",
        )

    # Email factories
    if vtype == "email" or "email" in name:
        values = _generate_emails_batch(n_values)
        return FactorySpec(
            placeholder_name=entry.name,
            tier=GenerationTier.HARDCODED,
            value_type=vtype,
            values=values,
            generation_note=f"Hardcoded email factory ({n_values} values)",
        )

    # Postal code
    if "postal" in name or "zip" in name:
        values = _generate_postal_codes_batch(n_values)
        return FactorySpec(
            placeholder_name=entry.name,
            tier=GenerationTier.HARDCODED,
            value_type=vtype,
            values=values,
            generation_note=f"Hardcoded postal code factory ({n_values} values)",
        )

    if _looks_like_amount_literal(entry):
        value = canonical if canonical is not None else entry.name
        return FactorySpec(
            placeholder_name=entry.name,
            tier=GenerationTier.PASSTHROUGH,
            value_type=vtype,
            values=[value],
            generation_note="Passthrough literal amount/value factory",
        )

    if _looks_like_code_identifier_family(name):
        values = _generate_code_batch(n_values, canonical)
        return FactorySpec(
            placeholder_name=entry.name,
            tier=GenerationTier.HARDCODED,
            value_type=vtype,
            values=values,
            generation_note=(
                f"Hardcoded identifier/code factory ({len(values)} values, "
                f"pattern from '{canonical}')"
            ),
        )

    if _looks_like_percentage_family(name):
        values = _generate_percentage_batch(n_values, canonical)
        return FactorySpec(
            placeholder_name=entry.name,
            tier=GenerationTier.HARDCODED,
            value_type=vtype,
            values=values,
            generation_note=f"Hardcoded percentage factory ({len(values)} values)",
        )

    # Monetary amounts
    if vtype == "monetary_amount" or any(
        k in name for k in ("amount", "total", "price", "tax", "ht", "ttc", "tva")
    ):
        values = _generate_monetary_batch(n_values, canonical)
        return FactorySpec(
            placeholder_name=entry.name,
            tier=GenerationTier.HARDCODED,
            value_type=vtype,
            values=values,
            generation_note=f"Hardcoded monetary factory ({n_values} values)",
        )

    # Numeric values
    if vtype == "numeric" or any(
        k in name
        for k in (
            "quantity", "weight", "number", "count", "length",
            "width", "height", "pallet", "line",
        )
    ):
        values = _generate_numeric_batch(n_values, canonical)
        return FactorySpec(
            placeholder_name=entry.name,
            tier=GenerationTier.HARDCODED,
            value_type=vtype,
            values=values,
            generation_note=f"Hardcoded numeric factory ({n_values} values)",
        )

    # Person name
    if vtype == "person_name" or "person" in name:
        if "first" in name:
            values = _generate_first_names_batch(n_values)
        elif "last" in name:
            values = _generate_last_names_batch(n_values)
        else:
            values = _generate_person_names_batch(n_values)
        return FactorySpec(
            placeholder_name=entry.name,
            tier=GenerationTier.HARDCODED,
            value_type=vtype,
            values=values,
            generation_note=f"Hardcoded person name factory ({len(values)} values)",
        )

    # Location / city
    if vtype == "location" or "city" in name or "location" in name:
        values = _generate_cities_batch(n_values)
        return FactorySpec(
            placeholder_name=entry.name,
            tier=GenerationTier.HARDCODED,
            value_type=vtype,
            values=values,
            generation_note=f"Hardcoded Moroccan cities ({len(values)} values)",
        )

    # Address
    if vtype == "address" or "address" in name or "adresse" in name:
        values = _generate_addresses_batch(min(n_values, 80))
        return FactorySpec(
            placeholder_name=entry.name,
            tier=GenerationTier.HARDCODED,
            value_type=vtype,
            values=values,
            generation_note=f"Hardcoded address factory ({len(values)} values)",
        )

    # Alphanumeric codes (fallback for code types)
    if vtype in ("alphanumeric_code", "code") or any(
        k in name
        for k in (
            "code", "ref", "sku", "model", "vin", "chassis", "cnss",
            "ice", "rc", "tax_id", "fiscal", "patente", "licence",
            "reference", "alloy", "temper", "carrier", "packaging",
            "project",
        )
    ):
        values = _generate_code_batch(n_values, canonical)
        return FactorySpec(
            placeholder_name=entry.name,
            tier=GenerationTier.HARDCODED,
            value_type=vtype,
            values=values,
            generation_note=f"Hardcoded alphanumeric code factory ({len(values)} values, pattern from '{canonical}')",
        )

    return None
