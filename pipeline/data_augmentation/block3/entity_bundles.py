"""F3: Entity bundle generation for cross-placeholder semantic coherence.

Generates coherent entity profiles where related fields (name, email, phone,
address, city) are internally consistent, preventing unrealistic combinations
like sender="Banque Populaire" but sender_email="karim.naciri@gmail.com".
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from pipeline.data_augmentation.block3.contracts import (
    FactorySpec,
    GenerationTier,
    PlaceholderEntry,
    SkeletonRecord,
)
from pipeline.data_augmentation.block3.hardcoded_factories import (
    MOROCCAN_CITIES,
    MOROCCAN_COMPANIES,
    MOROCCAN_FIRST_NAMES,
    MOROCCAN_LAST_NAMES,
    STREETS,
)


_EMAIL_DOMAINS_COMPANY = [
    "ma", "com", "net", "org", "co.ma",
]
_EMAIL_DOMAINS_FREE = [
    "gmail.com", "yahoo.fr", "hotmail.com", "outlook.com", "live.fr",
]

_ENTITY_PREFIXES = {
    "sender": {"expediteur", "sender", "emetteur", "fournisseur", "vendeur", "societe_emettrice"},
    "receiver": {"destinataire", "receiver", "client", "acheteur", "beneficiaire"},
    "company": {"entreprise", "societe", "company", "org", "raison_sociale"},
}

_ENTITY_FIELD_ROLES = {
    "name": {"nom", "name", "raison_sociale", "denomination"},
    "email": {"email", "mail", "courriel"},
    "phone": {"tel", "phone", "telephone", "fax", "gsm", "portable"},
    "address": {"adresse", "address", "siege", "rue", "street"},
    "city": {"ville", "city", "localite"},
    "ice": {"ice"},
    "rc": {"rc", "registre_commerce"},
    "tax_id": {"tax_id", "if", "identifiant_fiscal", "patente"},
}


@dataclass
class EntityBundle:
    """A coherent set of entity fields."""
    entity_type: str  # "person" or "company"
    name: str = ""
    email: str = ""
    phone: str = ""
    address: str = ""
    city: str = ""
    ice: str = ""
    rc: str = ""
    tax_id: str = ""


def _generate_company_email(company_name: str, rng: random.Random) -> str:
    """Derive a coherent email from a company name."""
    slug = re.sub(r"[^a-z0-9]+", "", company_name.lower())[:12]
    domain_suffix = rng.choice(_EMAIL_DOMAINS_COMPANY)
    return f"contact@{slug}.{domain_suffix}"


def _generate_person_email(first: str, last: str, rng: random.Random) -> str:
    """Derive a coherent email from a person name."""
    f = first.lower().replace(" ", "")
    l = last.lower().replace(" ", "")
    patterns = [
        f"{f}.{l}",
        f"{f[0]}.{l}",
        f"{f}{l[0]}",
        f"{f}.{l}{rng.randint(1, 99)}",
    ]
    local = rng.choice(patterns)
    domain = rng.choice(_EMAIL_DOMAINS_FREE)
    return f"{local}@{domain}"


def _generate_phone(rng: random.Random) -> str:
    """Generate a realistic Moroccan phone number."""
    prefix = rng.choice(["06", "07", "05"])
    digits = "".join(str(rng.randint(0, 9)) for _ in range(8))
    return f"{prefix}{digits}"


def _generate_ice(rng: random.Random) -> str:
    return "".join(str(rng.randint(0, 9)) for _ in range(15))


def _generate_rc(rng: random.Random) -> str:
    return str(rng.randint(10000, 999999))


def _generate_tax_id(rng: random.Random) -> str:
    return str(rng.randint(1000000, 99999999))


def generate_entity_bundles(
    n: int = 100,
    *,
    rng: random.Random,
    entity_type: str = "mixed",
) -> List[EntityBundle]:
    """Generate n coherent entity profiles."""
    bundles = []
    for _ in range(n):
        if entity_type == "mixed":
            is_company = rng.random() < 0.6
        elif entity_type == "company":
            is_company = True
        else:
            is_company = False

        city = rng.choice(MOROCCAN_CITIES)
        street = rng.choice(STREETS)
        num = rng.randint(1, 500) if rng.random() > 0.4 else ""
        prefix = f"{num}, " if num else ""
        address = f"{prefix}{street}\n{city} - MA"

        if is_company:
            name = rng.choice(MOROCCAN_COMPANIES)
            email = _generate_company_email(name, rng)
            bundle = EntityBundle(
                entity_type="company",
                name=name,
                email=email,
                phone=_generate_phone(rng),
                address=address,
                city=city,
                ice=_generate_ice(rng),
                rc=_generate_rc(rng),
                tax_id=_generate_tax_id(rng),
            )
        else:
            first = rng.choice(MOROCCAN_FIRST_NAMES)
            last = rng.choice(MOROCCAN_LAST_NAMES)
            name = f"{first} {last}"
            email = _generate_person_email(first, last, rng)
            bundle = EntityBundle(
                entity_type="person",
                name=name,
                email=email,
                phone=_generate_phone(rng),
                address=address,
                city=city,
                ice="",
                rc="",
                tax_id="",
            )
        bundles.append(bundle)

    return bundles


def detect_entity_groups(
    skeleton: SkeletonRecord,
) -> Dict[str, List[str]]:
    """Identify placeholder groups that belong to the same logical entity.

    Returns a dict mapping entity group name -> list of placeholder names.
    E.g., {"sender": ["sender_nom", "sender_email", "sender_tel"]}
    """
    all_names = list(skeleton.all_placeholders.keys())
    groups: Dict[str, List[str]] = {}

    for entity_label, entity_keywords in _ENTITY_PREFIXES.items():
        members = []
        for ph_name in all_names:
            name_lower = ph_name.lower()
            tokens = set(re.split(r"[_\s]+", name_lower))
            if tokens & entity_keywords:
                members.append(ph_name)
            elif any(name_lower.startswith(kw + "_") for kw in entity_keywords):
                members.append(ph_name)
        if len(members) >= 2:
            groups[entity_label] = members

    return groups


def _detect_field_role(ph_name: str, entry: PlaceholderEntry) -> Optional[str]:
    """Detect what role a placeholder plays within an entity (name, email, phone, etc.)."""
    name_lower = ph_name.lower()
    tokens = set(re.split(r"[_\s]+", name_lower))
    desc_tokens = set(re.split(r"[_\s]+", entry.description.lower())) if entry.description else set()
    all_tokens = tokens | desc_tokens

    for role, keywords in _ENTITY_FIELD_ROLES.items():
        if all_tokens & keywords:
            return role
    # Fallback: if value_type gives a hint
    vtype = entry.value_type.casefold()
    if vtype == "email":
        return "email"
    if vtype == "phone":
        return "phone"
    if vtype == "address":
        return "address"
    if vtype in ("person_name", "organization"):
        return "name"
    return None


def build_entity_factories(
    skeleton: SkeletonRecord,
    entity_groups: Dict[str, List[str]],
    *,
    n_values: int = 50,
    rng: random.Random,
) -> Dict[str, FactorySpec]:
    """Build linked factories from entity bundles for detected entity groups."""
    factories: Dict[str, FactorySpec] = {}

    for group_name, member_names in entity_groups.items():
        # Detect roles for each member
        role_map: Dict[str, str] = {}
        for ph_name in member_names:
            entry = skeleton.all_placeholders.get(ph_name)
            if entry:
                role = _detect_field_role(ph_name, entry)
                if role:
                    role_map[ph_name] = role

        if not role_map:
            continue

        # Determine entity type from roles
        has_company_fields = any(r in ("ice", "rc", "tax_id") for r in role_map.values())
        entity_type = "company" if has_company_fields else "mixed"

        bundles = generate_entity_bundles(n_values, rng=rng, entity_type=entity_type)
        linked_group = f"entity_{group_name}"

        for ph_name, role in role_map.items():
            values = []
            for bundle in bundles:
                val = getattr(bundle, role, "")
                if val:
                    values.append(val)
            if not values:
                continue

            entry = skeleton.all_placeholders[ph_name]
            factories[ph_name] = FactorySpec(
                placeholder_name=ph_name,
                tier=GenerationTier.HARDCODED,
                value_type=entry.value_type,
                values=values,
                generation_note=f"Entity bundle ({group_name}.{role}, {len(values)} values)",
                linked_group_name=linked_group,
                linked_placeholders=list(role_map.keys()),
            )

    return factories
