from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from auto_augment.block3.step_pipeline.contracts import (
    Block3Config,
    PlaceholderEntry,
    ProjectPaths,
    SkeletonRecord,
)


# ---------------------------------------------------------------------------
# Project root / path helpers
# ---------------------------------------------------------------------------


def find_project_root() -> Path:
    """Walk up from this file until we find `auto_augment/`."""
    current = Path(__file__).resolve().parent
    for _ in range(10):
        if (current / "auto_augment").is_dir():
            return current
        current = current.parent
    raise FileNotFoundError("Cannot locate project root containing auto_augment/")


def build_project_paths(project_root: Path) -> ProjectPaths:
    block3 = project_root / "auto_augment" / "block3"
    return ProjectPaths(
        project_root=project_root,
        block3_root=block3,
        prompts_dir=block3 / "prompts",
        artifact_dir=block3 / "artifacts",
        runs_dir=block3 / "artifacts" / "runs",
        cache_dir=block3 / "cache",
    )


def ensure_dirs(dirs: Sequence[Path]) -> None:
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


def make_run_id(prefix: str = "block3") -> str:
    timestamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    millis = int((time.time() % 1) * 1000)
    return f"{prefix}_{timestamp}_{millis:03d}"


# ---------------------------------------------------------------------------
# JSON / text I/O
# ---------------------------------------------------------------------------


def dump_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def dump_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _normalize_block1_results_payload(raw_results: Any) -> List[Dict[str, Any]]:
    """Accept both legacy and current Block 1 result payload shapes."""
    if isinstance(raw_results, list):
        return [item for item in raw_results if isinstance(item, dict)]
    if isinstance(raw_results, dict):
        nested_results = raw_results.get("results", [])
        if isinstance(nested_results, list):
            return [item for item in nested_results if isinstance(item, dict)]
    return []


# ---------------------------------------------------------------------------
# Skeleton loading — from Block 2 artifacts
# ---------------------------------------------------------------------------


def _resolve_latest_run_dir(runs_dir: Path, prefix: str) -> Optional[Path]:
    """Find the most recent timestamped run directory."""
    if not runs_dir.is_dir():
        return None
    candidates = sorted(
        [d for d in runs_dir.iterdir() if d.is_dir() and d.name.startswith(prefix)],
        key=lambda p: p.name,
        reverse=True,
    )
    return candidates[0] if candidates else None


def _parse_placeholder_map(
    pmap: Dict[str, Any],
) -> tuple[
    Dict[str, PlaceholderEntry],
    Dict[str, PlaceholderEntry],
    Dict[str, Any],
    List[str],
]:
    """Parse a placeholder_map.json into structured entries."""
    gt = {}
    for key, data in pmap.get("gt_keys", {}).items():
        gt[key] = PlaceholderEntry.from_dict(data, is_gt=True)

    non_gt = {}
    for key, data in pmap.get("non_gt_keys", {}).items():
        non_gt[key] = PlaceholderEntry.from_dict(data, is_gt=False)

    missing = dict(pmap.get("missing_target_keys", {}))
    rules = list(pmap.get("rules", []))
    return gt, non_gt, missing, rules


def load_block2_skeletons(
    project_root: Path,
    *,
    block2_run_dir: Optional[str] = None,
    corpora: Sequence[str] = ("order", "invoice", "vehicle"),
    max_docs_per_corpus: Optional[int] = None,
) -> Dict[str, List[SkeletonRecord]]:
    """Load skeletons from a Block 2 run directory."""
    block2_runs = project_root / "auto_augment" / "block2" / "artifacts" / "runs"

    if block2_run_dir:
        run_dir = Path(block2_run_dir)
        if not run_dir.is_absolute():
            run_dir = project_root / block2_run_dir
    else:
        run_dir = _resolve_latest_run_dir(block2_runs, "block2_")

    if run_dir is None or not run_dir.is_dir():
        raise FileNotFoundError(
            f"Block 2 run directory not found: {run_dir}. "
            "Run Block 2 first or specify --block2-run-dir."
        )

    result: Dict[str, List[SkeletonRecord]] = {}
    for corpus_name in corpora:
        corpus_dir = run_dir / corpus_name
        if not corpus_dir.is_dir():
            continue
        skeletons: List[SkeletonRecord] = []
        doc_dirs = sorted(
            [d for d in corpus_dir.iterdir() if d.is_dir()],
            key=lambda p: p.name,
        )
        if max_docs_per_corpus is not None:
            doc_dirs = doc_dirs[:max_docs_per_corpus]

        for doc_dir in doc_dirs:
            template_path = doc_dir / "template_v4.md"
            pmap_path = doc_dir / "placeholder_map.json"
            if not template_path.is_file() or not pmap_path.is_file():
                continue
            template_text = template_path.read_text(encoding="utf-8")
            pmap_raw = load_json(pmap_path)
            gt, non_gt, missing, rules = _parse_placeholder_map(pmap_raw)

            skeletons.append(
                SkeletonRecord(
                    doc_id=doc_dir.name,
                    corpus_name=corpus_name,
                    skeleton_source="block2",
                    template_text=template_text,
                    placeholder_map=pmap_raw,
                    gt_placeholders=gt,
                    non_gt_placeholders=non_gt,
                    missing_target_keys=missing,
                    global_rules=rules,
                )
            )
        if skeletons:
            result[corpus_name] = skeletons

    return result


def load_block1_skeletons(
    project_root: Path,
    *,
    block1_run_dir: Optional[str] = None,
    corpora: Sequence[str] = ("order", "invoice", "vehicle"),
    max_docs_per_corpus: Optional[int] = None,
) -> Dict[str, List[SkeletonRecord]]:
    """Load simpler skeletons from a Block 1 run directory.

    Block 1 produces template_v1 with only GT placeholders. We construct
    a minimal placeholder map from the block1_results.json.
    """
    block1_runs = project_root / "auto_augment" / "block1" / "artifacts" / "runs"

    if block1_run_dir:
        run_dir = Path(block1_run_dir)
        if not run_dir.is_absolute():
            run_dir = project_root / block1_run_dir
    else:
        run_dir = _resolve_latest_run_dir(block1_runs, "block1_")

    if run_dir is None or not run_dir.is_dir():
        return {}

    results_path = run_dir / "block1_results.json"
    if not results_path.is_file():
        return {}

    raw_results = load_json(results_path)
    normalized_results = _normalize_block1_results_payload(raw_results)
    if not normalized_results:
        return {}

    result: Dict[str, List[SkeletonRecord]] = {}
    for record in normalized_results:
        corpus = str(record.get("corpus_name", "unknown"))
        if corpus not in corpora:
            continue
        doc_id = str(record.get("doc_id", ""))
        template_text = str(record.get("template_text", ""))
        gt = dict(record.get("gt", {}))
        if not template_text or not gt:
            continue

        # Build a minimal placeholder map from GT keys
        gt_entries: Dict[str, PlaceholderEntry] = {}
        template_placeholders = set(
            re.findall(r"\{\{([A-Za-z0-9_]+)\}\}", template_text)
        )
        for key, value in gt.items():
            if key in template_placeholders:
                gt_entries[key] = PlaceholderEntry(
                    name=key,
                    source="gt",
                    value_type="other",
                    description=f"GT key {key}",
                    consistent=template_text.count(f"{{{{{key}}}}}") > 1,
                    confidence=1.0,
                    occurrences=template_text.count(f"{{{{{key}}}}}"),
                    canonical_value=str(value) if value is not None else None,
                    surface_examples=[str(value)] if value is not None else [],
                    nullable=True,
                    is_gt=True,
                )

        if gt_entries:
            skeleton = SkeletonRecord(
                doc_id=doc_id,
                corpus_name=corpus,
                skeleton_source="block1",
                template_text=template_text,
                placeholder_map={"gt_keys": {k: {} for k in gt_entries}},
                gt_placeholders=gt_entries,
            )
            result.setdefault(corpus, []).append(skeleton)

    # Apply cap
    if max_docs_per_corpus is not None:
        for corpus in result:
            result[corpus] = result[corpus][:max_docs_per_corpus]

    return result


def parse_corpora_arg(arg: str) -> tuple[str, ...]:
    return tuple(c.strip() for c in arg.split(",") if c.strip())
