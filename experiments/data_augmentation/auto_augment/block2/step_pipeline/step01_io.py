from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from auto_augment.block2.step_pipeline.contracts import Block1Record, ProjectPaths


def find_project_root(start: Optional[Path] = None) -> Path:
    start = (start or Path.cwd()).resolve()
    for candidate in [start, *start.parents]:
        has_data = (candidate / "datasets" / "source").exists()
        has_spec = (candidate / "docs" / "specs" / "pipeline_spec.md").exists()
        if has_data and has_spec:
            return candidate
    raise RuntimeError("Could not locate project root from current working directory")


def build_project_paths(project_root: Path) -> ProjectPaths:
    artifact_dir = project_root / "auto_augment" / "block2" / "artifacts"
    return ProjectPaths(
        project_root=project_root,
        spec_path=project_root / "docs" / "specs" / "pipeline_spec.md",
        prompts_dir=project_root / "auto_augment" / "block2" / "prompts",
        artifact_dir=artifact_dir,
        runs_dir=artifact_dir / "runs",
        cache_dir=project_root / "auto_augment" / "block2" / "cache",
    )


def make_run_id(prefix: str = "block2") -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}_{ts}"


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(read_text(path))


def dump_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def dump_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_corpora_arg(corpora_arg: str) -> List[str]:
    parts = [part.strip().casefold() for part in corpora_arg.split(",") if part.strip()]
    allowed = {"order", "invoice", "vehicle"}
    unknown = [name for name in parts if name not in allowed]
    if unknown:
        raise ValueError(
            f"Unsupported corpora: {unknown}. Allowed values: order, invoice, vehicle"
        )
    return parts


def ensure_dirs(paths: Iterable[Path]) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def _coerce_path(project_root: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (project_root / path).resolve()


def _latest_block1_results_path(project_root: Path) -> Path:
    candidates = sorted(
        (project_root / "auto_augment" / "block1" / "artifacts" / "runs").glob(
            "block1_*/block1_results.json"
        ),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(
            "Could not find any block1_results.json under auto_augment/block1/artifacts/runs"
        )
    return candidates[0]


def resolve_block1_results_path(
    project_root: Path,
    *,
    block1_results_path: Optional[str],
    block1_run_dir: Optional[str],
) -> Path:
    if block1_results_path:
        path = _coerce_path(project_root, block1_results_path)
        if not path.exists():
            raise FileNotFoundError(f"Block 1 results path does not exist: {path}")
        return path

    if block1_run_dir:
        run_dir = _coerce_path(project_root, block1_run_dir)
        path = run_dir / "block1_results.json"
        if not path.exists():
            raise FileNotFoundError(
                f"Could not find block1_results.json inside run dir: {run_dir}"
            )
        return path

    return _latest_block1_results_path(project_root)


def _safe_template_text(record: Dict[str, Any], template_path: Optional[Path]) -> str:
    template_text = str(record.get("template_text", "") or "")
    if template_text:
        return template_text
    if template_path and template_path.exists():
        return read_text(template_path)
    return ""


def _record_sort_key(record: Block1Record) -> Tuple[str, str]:
    return (record.corpus_name.casefold(), record.doc_id.casefold())


def load_block1_records(
    block1_results_file: Path,
    *,
    corpora: Sequence[str],
    max_docs_per_corpus: Optional[int] = None,
) -> Dict[str, List[Block1Record]]:
    payload = read_json(block1_results_file)
    rows = payload.get("results", payload)
    if not isinstance(rows, list):
        raise ValueError(f"Unexpected Block 1 export shape in {block1_results_file}")

    allowed = {name.casefold() for name in corpora}
    grouped: Dict[str, List[Block1Record]] = {name: [] for name in allowed}

    for item in rows:
        if not isinstance(item, dict):
            continue
        corpus_name = str(item.get("corpus_name", "unknown")).casefold()
        if corpus_name not in allowed:
            continue

        raw_path = Path(str(item.get("raw_path", "")))
        gt_path = Path(str(item.get("gt_path", "")))
        template_path_str = str(item.get("template_path", "") or "").strip()
        template_path = Path(template_path_str) if template_path_str else None

        record = Block1Record(
            doc_id=str(item.get("doc_id", "")),
            corpus_name=corpus_name,
            raw_path=raw_path,
            gt_path=gt_path,
            template_path=template_path,
            raw_text=str(item.get("raw_text", "")),
            gt=dict(item.get("gt", {})),
            block1_template_text=str(item.get("reconstructed_text", "")),
            manual_template_text=_safe_template_text(item, template_path),
            block1_unmatched_keys=[
                str(key) for key in item.get("unmatched_keys", []) if str(key).strip()
            ],
            block1_unmatched_reasons={
                str(key): str(value)
                for key, value in dict(item.get("unmatched_reasons", {})).items()
            },
            block1_validation=dict(item.get("validation", {})),
            source_record=dict(item),
        )
        grouped.setdefault(corpus_name, []).append(record)

    for corpus_name in list(grouped.keys()):
        grouped[corpus_name] = sorted(grouped[corpus_name], key=_record_sort_key)
        if max_docs_per_corpus is not None:
            grouped[corpus_name] = grouped[corpus_name][:max_docs_per_corpus]

    return {name: grouped.get(name, []) for name in sorted(allowed)}
