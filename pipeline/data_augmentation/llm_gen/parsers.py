"""Response parsers for LLM-generated documents and skeletons."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from pipeline.data_augmentation.json_utils import parse_json_loose


def parse_ready_response(response: str) -> Dict[str, Any]:
    """Parse a ready-to-use mode (1/3) response.

    Expects format::

        <document text>
        ---GT_JSON---
        {"key": "value", ...}

    Returns dict with:
        document_text, gt_json, parse_ok, placeholder_contamination,
        contaminated_placeholders, gt_key_count, document_length
    """
    result: Dict[str, Any] = {
        "document_text": None,
        "gt_json": None,
        "gt_key_count": 0,
        "gt_keys": [],
        "document_length": 0,
        "parse_ok": False,
        "placeholder_contamination": False,
        "contaminated_placeholders": [],
    }

    parts = response.split("---GT_JSON---")
    if len(parts) >= 2:
        doc_text = parts[0].strip()
        json_text = parts[1].strip()
        result["document_text"] = doc_text
        result["document_length"] = len(doc_text)

        # Detect placeholder contamination
        contam = re.findall(r"\{\{(\w+)\}\}", doc_text)
        if contam:
            result["placeholder_contamination"] = True
            result["contaminated_placeholders"] = list(set(contam))

        try:
            gt = parse_json_loose(json_text, fallback=None)
            if isinstance(gt, dict) and gt:
                result["gt_json"] = gt
                result["gt_key_count"] = len(gt)
                result["gt_keys"] = list(gt.keys())
                result["parse_ok"] = True
        except Exception:
            pass
    elif len(response) > 100:
        result["document_text"] = response
        result["document_length"] = len(response)
        contam = re.findall(r"\{\{(\w+)\}\}", response)
        if contam:
            result["placeholder_contamination"] = True
            result["contaminated_placeholders"] = list(set(contam))

    return result


def parse_skeleton_response(response: str) -> Dict[str, Any]:
    """Parse a skeleton mode (2/4) response.

    Expects format::

        ---SKELETON---
        <template with {{placeholders}}>
        ---META---
        {"placeholder": {"value_type": "...", "description": "..."}}
        ---BOW---
        {"placeholder": ["val1", "val2", ...]}

    Returns dict with:
        skeleton_text, placeholder_meta, bow_values, placeholder_count,
        placeholders, parse_ok
    """
    result: Dict[str, Any] = {
        "skeleton_text": None,
        "placeholder_meta": None,
        "bow_values": None,
        "placeholder_count": 0,
        "placeholders": [],
        "parse_ok": False,
    }

    skeleton_match = re.search(r"---SKELETON---(.*?)(?:---META---|$)", response, re.DOTALL)
    meta_match = re.search(r"---META---(.*?)(?:---BOW---|$)", response, re.DOTALL)
    bow_match = re.search(r"---BOW---(.*?)$", response, re.DOTALL)

    if skeleton_match:
        skeleton_text = skeleton_match.group(1).strip()
        placeholders = list(set(re.findall(r"\{\{(\w+)\}\}", skeleton_text)))
        result["skeleton_text"] = skeleton_text
        result["placeholder_count"] = len(placeholders)
        result["placeholders"] = placeholders

    if meta_match:
        meta_text = meta_match.group(1).strip()
        try:
            meta = parse_json_loose(meta_text, fallback=None)
            if isinstance(meta, dict) and meta:
                result["placeholder_meta"] = meta
        except Exception:
            pass

    if bow_match:
        bow_text = bow_match.group(1).strip()
        try:
            bow = parse_json_loose(bow_text, fallback=None)
            if isinstance(bow, dict) and bow:
                result["bow_values"] = bow
        except Exception:
            pass

    has_skeleton = result["skeleton_text"] is not None and len(result["skeleton_text"]) > 30
    has_meta_or_bow = result["placeholder_meta"] is not None or result["bow_values"] is not None
    result["parse_ok"] = has_skeleton and has_meta_or_bow

    return result
