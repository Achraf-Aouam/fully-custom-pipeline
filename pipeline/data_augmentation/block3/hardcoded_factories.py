from __future__ import annotations

import random
import re
import string
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional

from pipeline.data_augmentation.block3.contracts import (
    FactorySpec,
    GenerationTier,
    PlaceholderEntry,
)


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
    "Salé", "Temara", "Ain Sebaa", "Bouznika", "Sefrou", "Sidi Bennour",
    "Youssoufia", "Ain Harrouda", "Tiflet", "Skhirat", "Beni Yakhlef",
    "Souk El Arbaa", "Azemmour", "Sidi Yahya El Gharb", "Moulay Bousselham",
    "Benslimane", "Ain El Aouda", "Imouzzer Kandar", "Missour",
    "Zagora", "Tinghir", "Boujdour", "Smara", "Assa", "Bouarfa",
    "Jerada", "Ait Melloul", "Biougra", "Tarfaya", "Sidi Ifni",
    "Chichaoua", "Demnat", "Azilal", "Kalaat Sraghna", "Ben Guerir",
    "Sidi Rahal", "Bouskoura", "Ain Atiq", "Harhoura", "Fnideq",
    "Martil", "M'diq", "Ksar El Kebir", "Ouezzane", "Moulay Yacoub",
]

MOROCCAN_COMPANIES = [
    "ALPHA LOGISTIQUE", "ATLAS INDUSTRIE", "CASA DISTRIBUTION",
    "ORANGE MAROC", "ZENITH LOGISTIQUE", "EURL PETRO-ENERGIES",
    "JESSAT DIGITAL", "SOFATRA", "SOMAPLAST", "MAGHREB METAL",
    "NOUR TRANS", "RIF EMBALLAGE", "TANGER SUPPLY", "AGADIR CABLES",
    "FES SERVICES", "SUD ALUMINIUM", "NOVA TECH", "ADM LOGISTICS",
    "MARJANE HOLDING", "COSUMAR", "LAFARGEHOLCIM MAROC", "MANAGEM",
    "AFRIQUIA GAZ", "LESIEUR CRISTAL", "CENTRALE DANONE", "DARI COUSPATE",
    "LABEL VIE", "ADDOHA", "ALLIANCES", "SONASID", "CIMENTS DU MAROC",
    "COLORADO", "JET CONTRACTORS", "STROC INDUSTRIE", "NEXANS MAROC",
    "AUTO NEJMA", "AFRIQUIA SMDC", "SNEP", "TOTAL ENERGIES MAROC",
    "MARSA MAROC", "SAHAM ASSURANCE", "WAFA ASSURANCE", "ATLANTA",
    "BMCE BANK", "CIH BANK", "CREDIT DU MAROC", "BMCI",
    "ATTIJARIWAFA BANK", "BANQUE POPULAIRE", "SOCIETE GENERALE MAROC",
    "BANK AL-MAGHRIB", "CDG CAPITAL", "TGCC", "SOTHEMA",
    "PROMOPHARM", "LYDEC", "REDAL", "AMENDIS", "ONCF",
    "ONDA", "ONEE", "OCP", "RAM ROYAL AIR MAROC", "CTM",
    "SUPRATOURS", "YNNA HOLDING", "CHAABI LIL ISKANE", "PALMERAIE HOLDING",
    "AKWA GROUP", "HOLMARCOM", "SAHAM GROUP", "ANOUAL INVEST",
    "FINATECH", "DISTRISOFT", "S2M", "INVOLYS", "DISWAY",
    "HPS", "MICRODATA", "M2M GROUP", "IB MAROC", "GEMADEC",
    "VALYANS CONSULTING", "HIGHTECH PAYMENT SYSTEMS", "MAGHREB OXYGENE",
    "MEDIACO MAROC", "STOKVIS NORD AFRIQUE", "AUTO HALL", "MATEL",
    "PLASTEP", "FERTIMA", "MAGHREB STEEL", "ZELLIDJA",
    "RISMA", "MADAEF", "MOGADOR HOTELS", "DAR SAADA",
    "TIKIDA", "VICTORIA RESORT", "EDEN PALACE", "PALAIS SOLEIL",
    "PREMIUM FOODS", "SBM", "BRASSERIES DU MAROC", "UNIMER",
    "MUTANDIS", "SARMA", "COPAG", "AZURA", "AIGUEBELLE",
    "PANZANI MAROC", "DOUNIA FOOD", "KOUTOUBIA", "TOP FOOD",
    "SUTA", "SICOPA", "VIDAL MAROC", "NOVATIS",
    "PFIZER MAROC", "SANOFI MAROC", "GALENICA", "MAPHAR",
    "SIEMENS MAROC", "SCHNEIDER ELECTRIC MAROC", "ABB MAROC",
    "VALEO MAROC", "LEONI MAROC", "YAZAKI MAROC", "FUJIKURA MAROC",
    "DELPHI MAROC", "APTIV MAROC", "LEAR CORPORATION MAROC",
    "RENAULT MAROC", "PSA MAROC", "BAMESA MAROC", "BONTAZ MAROC",
    "AMPHENOL MAROC", "MGI MAROC", "CEGELEC MAROC", "SNCE",
    "CFCIM", "SOPRIAM", "DIAMANTINE", "KITEA", "MOBILIA",
    "BRICOMA", "MR BRICOLAGE MAROC", "IKEA MAROC", "ASWAK ASSALAM",
    "CARREFOUR MAROC", "BIM STORES MAROC", "ACIMA",
    "DECATHLON MAROC", "KIABI MAROC", "LC WAIKIKI MAROC",
]

STREETS = [
    "AVENUE HASSAN II", "BOULEVARD MOHAMMED V", "RUE ALLAL BEN ABDELLAH",
    "AVENUE DES FAR", "BOULEVARD ZERKTOUNI", "RUE IBN TACHFINE",
    "AVENUE MOULAY ISMAIL", "BOULEVARD D'ANFA", "RUE DE FES",
    "AVENUE ABDELKRIM EL KHATTABI", "BOULEVARD BIR ANZARANE",
    "ROUTE DE TETOUAN", "ROUTE D'EL JADIDA", "ZONE INDUSTRIELLE",
    "QUARTIER INDUSTRIEL", "AVENUE ROYALE", "RUE DE MARRAKECH",
    "BOULEVARD DE LA RESISTANCE", "AVENUE LALLA YACOUT",
    "ROUTE DE RABAT", "RUE PATRICE LUMUMBA",
    "LOTISSEMENT AL BARAKA", "LOTISSEMENT ILHAM", "LOTISSEMENT NASSIM",
    "QUARTIER AL MASSIRA", "QUARTIER HAY MOHAMMADI", "QUARTIER MAARIF",
    "QUARTIER RACINE", "QUARTIER GUELIZ", "QUARTIER HIVERNAGE",
    "ZONE INDUSTRIELLE AIN SEBAA", "ZONE INDUSTRIELLE SIDI BERNOUSSI",
    "ZONE INDUSTRIELLE BOUSKOURA", "ZONE FRANCHE TANGER",
    "BP 1234", "BP 5678", "BP 910",
    "AVENUE MOHAMMED VI", "AVENUE AL MASSIRA", "AVENUE DE MEKNES",
    "RUE TARIK IBN ZIAD", "RUE MOULAY ABDELLAH", "RUE OUED ZIZ",
    "BOULEVARD YACOUB EL MANSOUR", "BOULEVARD GHANDI",
    "BOULEVARD MOULAY YOUSSEF", "BOULEVARD DE LA CORNICHE",
    "RESIDENCE LES JARDINS", "RESIDENCE AL ANDALOUS", "IMMEUBLE ATLAS",
    "CENTRE COMMERCIAL MOROCCO MALL", "TECHNOPARK CASABLANCA",
    "PARC INDUSTRIEL JORF LASFAR", "RUE DE STRASBOURG",
]

CODE_IDENTIFIER_TOKENS = {"if", "patente", "cnss", "rc", "ice", "vin", "chassis"}


def _generate_date(
    *, start_year: int = 2020, end_year: int = 2026, fmt: str = "dd/mm/yyyy",
) -> str:
    start = datetime(start_year, 1, 1)
    end = datetime(end_year, 12, 31)
    delta = (end - start).days
    d = start + timedelta(days=random.randint(0, max(delta, 1)))
    fmt_map = {
        "dd/mm/yyyy": "%d/%m/%Y", "dd/mm/yy": "%d/%m/%y",
        "yyyy-mm-dd": "%Y-%m-%d", "dd-mm-yyyy": "%d-%m-%Y",
    }
    return d.strftime(fmt_map.get(fmt, "%d/%m/%Y"))


def _generate_dates_batch(n: int = 100) -> List[str]:
    return [_generate_date() for _ in range(n)]


_TEMPORAL_ANCHOR_KEYWORDS = frozenset({"commande", "debut", "emission", "creation", "fabrication"})
_TEMPORAL_FOLLOWER_KEYWORDS = frozenset({"expedition", "livraison", "fin", "reception", "echeance", "expiration"})


def _detect_temporal_role(name: str) -> Optional[str]:
    tokens = frozenset(re.split(r"[^a-z0-9]+", name.lower())) - {""}
    if tokens & _TEMPORAL_ANCHOR_KEYWORDS:
        return "anchor"
    if tokens & _TEMPORAL_FOLLOWER_KEYWORDS:
        return "follower"
    return None


def build_linked_date_factory(
    names: List[str],
    *,
    anchor_name: str,
    offset_days_min: int = 3,
    offset_days_max: int = 30,
    n_values: int = 100,
) -> Dict[str, FactorySpec]:
    """Generate temporally-ordered date pairs: anchor date + realistic offset for followers."""
    start = datetime(2020, 1, 1)
    end = datetime(2025, 6, 30)
    delta_days = (end - start).days
    anchor_dates = [start + timedelta(days=random.randint(0, delta_days)) for _ in range(n_values)]

    date_fmts = ["%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y"]
    per_name: Dict[str, List[str]] = {}
    for name in names:
        role = _detect_temporal_role(name)
        vals = []
        for anchor_dt in anchor_dates:
            if name == anchor_name or role == "anchor":
                dt = anchor_dt
            else:
                dt = anchor_dt + timedelta(days=random.randint(offset_days_min, offset_days_max))
            vals.append(dt.strftime(random.choice(date_fmts)))
        per_name[name] = vals

    group_name = "linked_date_" + "_".join(sorted(names))
    return {
        name: FactorySpec(
            placeholder_name=name,
            tier=GenerationTier.HARDCODED,
            value_type="date",
            values=per_name[name],
            linked_placeholders=names,
            linked_group_name=group_name,
            generation_note=(
                f"Linked temporal date factory: anchor={anchor_name}, "
                f"offset=[{offset_days_min},{offset_days_max}]d"
            ),
        )
        for name in names
    }


def _generate_phone_moroccan() -> str:
    prefix = random.choice(["05", "06", "07"])
    parts = [prefix + str(random.randint(10, 99))]
    for _ in range(3):
        parts.append(str(random.randint(10, 99)))
    sep = random.choice([" ", "-", "."])
    return sep.join(parts)


def _generate_phones_batch(n: int = 100) -> List[str]:
    return [_generate_phone_moroccan() for _ in range(n)]


def _generate_email() -> str:
    first = random.choice(MOROCCAN_FIRST_NAMES).lower()
    last = random.choice(MOROCCAN_LAST_NAMES).lower().replace(" ", "")
    domains = [
        "gmail.com", "yahoo.fr", "hotmail.com", "outlook.com",
        "menara.ma", "live.fr", "gmail.fr", "yahoo.com",
    ]
    sep = random.choice([".", "_", ""])
    return f"{first}{sep}{last}@{random.choice(domains)}"


def _generate_emails_batch(n: int = 100) -> List[str]:
    return [_generate_email() for _ in range(n)]


def _generate_monetary_amount(canonical: Optional[str] = None) -> str:
    if canonical:
        cleaned = re.sub(r"[^\d.,]", "", str(canonical)).replace(",", ".")
        try:
            ref = float(cleaned) if cleaned else 1000.0
        except ValueError:
            ref = 1000.0
        magnitude = max(10.0, ref * 0.1)
        value = round(random.uniform(magnitude, ref * 3), 2)
    else:
        value = round(random.uniform(100, 50000), 2)
    return f"{value:.2f}"


def _generate_monetary_batch(n: int = 100, canonical: Optional[str] = None) -> List[str]:
    return [_generate_monetary_amount(canonical) for _ in range(n)]


def _generate_numeric_value(canonical: Optional[str] = None) -> str:
    if canonical:
        cleaned = re.sub(r"[^\d.]", "", str(canonical))
        try:
            ref = float(cleaned) if cleaned else 100
        except ValueError:
            ref = 100
        magnitude = max(1, 10 ** (len(str(int(ref))) - 1))
        return str(random.randint(magnitude, magnitude * 10 - 1))
    return str(random.randint(1, 9999))


def _generate_numeric_batch(n: int = 100, canonical: Optional[str] = None) -> List[str]:
    return [_generate_numeric_value(canonical) for _ in range(n)]


def _generate_percentage_value(canonical: Optional[str] = None) -> str:
    base_values = [0, 5, 7, 10, 14, 20, 7.5, 14.0, 19.6, 2.5, 3.5, 10.5, 0.0, 100.0, 15, 25, 30]
    include_symbol = canonical is not None and "%" in str(canonical)
    chosen = random.choice(base_values)
    if isinstance(chosen, float):
        formatted = f"{chosen:.1f}" if chosen != int(chosen) else str(int(chosen))
    else:
        formatted = str(chosen)
    return f"{formatted}%" if include_symbol else formatted


def _generate_percentage_batch(n: int = 100, canonical: Optional[str] = None) -> List[str]:
    values = set()
    attempts = 0
    target = min(n, 17)  # expanded pool has 17 base values
    while len(values) < target and attempts < n * 5:
        values.add(_generate_percentage_value(canonical))
        attempts += 1
    return list(values)


def _generate_alphanumeric_code(canonical: Optional[str] = None) -> str:
    if not canonical:
        length = random.randint(5, 10)
        return "".join(random.choices(string.ascii_uppercase + string.digits, k=length))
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
            pattern_chars.append(ch)
    return "".join(pattern_chars)


def _generate_code_batch(n: int = 100, canonical: Optional[str] = None) -> List[str]:
    values = set()
    attempts = 0
    while len(values) < n and attempts < n * 5:
        values.add(_generate_alphanumeric_code(canonical))
        attempts += 1
    return list(values)


def _generate_postal_codes_batch(n: int = 100) -> List[str]:
    return [str(random.randint(10000, 99999)) for _ in range(n)]


def _generate_person_names_batch(n: int = 100) -> List[str]:
    names = set()
    while len(names) < n:
        first = random.choice(MOROCCAN_FIRST_NAMES)
        last = random.choice(MOROCCAN_LAST_NAMES)
        names.add(f"{first} {last}")
    return list(names)


def _generate_company_names_batch(n: int = 100) -> List[str]:
    names = set(MOROCCAN_COMPANIES)
    suffixes = ["SARL", "SA", "SAS", "GROUPE", "INDUSTRIE", "LOGISTICS"]
    while len(names) < n:
        base = random.choice(MOROCCAN_COMPANIES)
        names.add(f"{base} {random.choice(suffixes)}")
    return list(names)[:n]


def _generate_cities_batch(n: int = 100) -> List[str]:
    if n >= len(MOROCCAN_CITIES):
        return list(MOROCCAN_CITIES)
    return random.sample(MOROCCAN_CITIES, n)


def _generate_addresses_batch(n: int = 80) -> List[str]:
    addresses = set()
    while len(addresses) < n:
        street = random.choice(STREETS)
        city = random.choice(MOROCCAN_CITIES)
        num = random.randint(1, 500) if random.random() > 0.4 else ""
        prefix = f"{num}, " if num else ""
        addresses.add(f"{prefix}{street}\n{city} - MA")
    return list(addresses)


_GENERIC_PREFIXES = [
    "VAL", "REF", "ITEM", "ENTRY", "REC", "DOC", "DATA", "NOTE",
    "ELEM", "OBJ", "SPEC", "TAG", "CODE", "UNIT", "SET", "LINE",
]


def _generate_generic_text_batch(entry: PlaceholderEntry, n: int = 30) -> List[str]:
    prefix = random.choice(_GENERIC_PREFIXES)
    values = []
    for i in range(1, n + 1):
        values.append(f"{prefix}-{i:04d}")
    return values


def _name_tokens(name: str) -> set[str]:
    return {t for t in re.split(r"[^A-Za-z0-9]+", name.casefold()) if t}


def _looks_like_code_identifier_family(name: str) -> bool:
    tokens = _name_tokens(name)
    if "tax" in tokens and "id" in tokens:
        return True
    if {"registration", "rc"} <= tokens:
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
        m in text for m in ("amount_literal", "amount_in_words", "montant", "literal", "lettres")
    ) and any(m in text for m in ("literal", "words", "lettres", "amount"))


def build_hardcoded_factory(
    entry: PlaceholderEntry, *, n_values: int = 100,
) -> Optional[FactorySpec]:
    vtype = entry.value_type.lower().strip()
    name = entry.name.lower().strip()
    canonical = entry.canonical_value

    if vtype == "date" or "date" in name:
        return FactorySpec(
            placeholder_name=entry.name, tier=GenerationTier.HARDCODED,
            value_type=vtype, values=_generate_dates_batch(n_values),
            generation_note=f"Hardcoded date factory ({n_values} values)",
        )

    if vtype == "phone" or any(k in name for k in ("phone", "fax", "tel", "gsm", "mobile", "contact")):
        return FactorySpec(
            placeholder_name=entry.name, tier=GenerationTier.HARDCODED,
            value_type=vtype, values=_generate_phones_batch(n_values),
            generation_note=f"Hardcoded Moroccan phone factory ({n_values} values)",
        )

    if vtype == "email" or "email" in name:
        return FactorySpec(
            placeholder_name=entry.name, tier=GenerationTier.HARDCODED,
            value_type=vtype, values=_generate_emails_batch(n_values),
            generation_note=f"Hardcoded email factory ({n_values} values)",
        )

    if "postal" in name or "zip" in name:
        return FactorySpec(
            placeholder_name=entry.name, tier=GenerationTier.HARDCODED,
            value_type=vtype, values=_generate_postal_codes_batch(n_values),
            generation_note=f"Hardcoded postal code factory ({n_values} values)",
        )

    if _looks_like_amount_literal(entry):
        value = canonical if canonical is not None else entry.name
        return FactorySpec(
            placeholder_name=entry.name, tier=GenerationTier.PASSTHROUGH,
            value_type=vtype, values=[value],
            generation_note="Passthrough literal amount/value factory",
        )

    if _looks_like_code_identifier_family(name):
        values = _generate_code_batch(n_values, canonical)
        return FactorySpec(
            placeholder_name=entry.name, tier=GenerationTier.HARDCODED,
            value_type=vtype, values=values,
            generation_note=f"Hardcoded identifier/code factory ({len(values)} values)",
        )

    if _looks_like_percentage_family(name):
        values = _generate_percentage_batch(n_values, canonical)
        return FactorySpec(
            placeholder_name=entry.name, tier=GenerationTier.HARDCODED,
            value_type=vtype, values=values,
            generation_note=f"Hardcoded percentage factory ({len(values)} values)",
        )

    if vtype == "monetary_amount" or any(
        k in name for k in ("amount", "total", "price", "tax", "ht", "ttc", "tva")
    ):
        return FactorySpec(
            placeholder_name=entry.name, tier=GenerationTier.HARDCODED,
            value_type=vtype, values=_generate_monetary_batch(n_values, canonical),
            generation_note=f"Hardcoded monetary factory ({n_values} values)",
        )

    if vtype == "numeric" or any(
        k in name for k in ("quantity", "weight", "number", "count", "length", "width", "height", "pallet", "line")
    ):
        return FactorySpec(
            placeholder_name=entry.name, tier=GenerationTier.HARDCODED,
            value_type=vtype, values=_generate_numeric_batch(n_values, canonical),
            generation_note=f"Hardcoded numeric factory ({n_values} values)",
        )

    if vtype == "organization" or any(
        k in name for k in ("company", "sender", "client", "agency", "agence", "societe", "entreprise")
    ):
        return FactorySpec(
            placeholder_name=entry.name, tier=GenerationTier.HARDCODED,
            value_type=vtype, values=_generate_company_names_batch(n_values),
            generation_note=f"Hardcoded organization factory ({n_values} values)",
        )

    if vtype == "person_name" or "person" in name:
        return FactorySpec(
            placeholder_name=entry.name, tier=GenerationTier.HARDCODED,
            value_type=vtype, values=_generate_person_names_batch(n_values),
            generation_note=f"Hardcoded person name factory ({n_values} values)",
        )

    if vtype == "location" or "city" in name or "location" in name:
        return FactorySpec(
            placeholder_name=entry.name, tier=GenerationTier.HARDCODED,
            value_type=vtype, values=_generate_cities_batch(n_values),
            generation_note=f"Hardcoded Moroccan cities ({n_values} values)",
        )

    if vtype == "address" or "address" in name or "adresse" in name:
        return FactorySpec(
            placeholder_name=entry.name, tier=GenerationTier.HARDCODED,
            value_type=vtype, values=_generate_addresses_batch(min(n_values, 80)),
            generation_note=f"Hardcoded address factory",
        )

    if vtype in ("alphanumeric_code", "code") or any(
        k in name for k in (
            "code", "ref", "sku", "model", "vin", "chassis", "cnss",
            "ice", "rc", "tax_id", "fiscal", "patente", "licence",
            "reference", "alloy", "carrier", "packaging", "project",
        )
    ):
        values = _generate_code_batch(n_values, canonical)
        return FactorySpec(
            placeholder_name=entry.name, tier=GenerationTier.HARDCODED,
            value_type=vtype, values=values,
            generation_note=f"Hardcoded alphanumeric code factory ({len(values)} values)",
        )

    return None


def build_fallback_factory(
    entry: PlaceholderEntry, *, n_values: int = 30,
) -> FactorySpec:
    hardcoded = build_hardcoded_factory(entry, n_values=n_values)
    if hardcoded is not None:
        hardcoded.generation_note = (
            f"{hardcoded.generation_note}; fallback_resolver"
        )
        hardcoded.fallback_used = True
        hardcoded.provenance = {
            **dict(hardcoded.provenance),
            "factory_origin": "fallback_resolver",
        }
        return hardcoded

    values = []
    if entry.canonical_value:
        values.append(entry.canonical_value)
    values.extend(_generate_generic_text_batch(entry, n=n_values))
    deduped = list(dict.fromkeys(str(v) for v in values if v not in (None, "")))
    return FactorySpec(
        placeholder_name=entry.name,
        tier=GenerationTier.HARDCODED,
        value_type=entry.value_type,
        values=deduped or [entry.name],
        generation_note="Generic fallback factory",
        fallback_used=True,
        provenance={"factory_origin": "fallback_resolver"},
    )
