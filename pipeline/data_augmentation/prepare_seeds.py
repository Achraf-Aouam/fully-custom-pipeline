"""Prepare Block 1 seed folders from a raw export bundle."""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

from pipeline.storage.dataset_repository import ELIGIBLE_SUPERVISION_STATES
from pipeline.storage.utils import storage_uri_to_path


def _read_bundle(bundle_path: Path) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    with zipfile.ZipFile(bundle_path, "r") as archive:
        manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
        rows = [
            json.loads(line)
            for line in archive.read("rows.jsonl").decode("utf-8").splitlines()
            if line.strip()
        ]
    return manifest, rows


def _dump_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _resolve_seed_id(row: Dict[str, Any]) -> str:
    document = row.get("document", {})
    source_name = str(document.get("source_file_name", "")).strip()
    doc_id = str(document.get("document_id", "")).strip()
    stem = Path(source_name).stem.strip() if source_name else ""
    if not stem and not doc_id:
        raise ValueError("Bundle row is missing both document.source_file_name and document.document_id")
    short = doc_id.replace("-", "")[:8]
    if stem and short:
        return f"{stem}_{short}"
    return stem or doc_id


def prepare_seeds_from_bundle(
    bundle_path: Path,
    output_dir: Path,
    *,
    corpus_name: str = "default",
) -> Dict[str, Any]:
    manifest, rows = _read_bundle(bundle_path)
    manifest_filters = dict(manifest.get("filters", {}))
    require_eligible = bool(manifest_filters.get("augmentation_eligible_only", False))

    raw_dir = output_dir / "raw"
    gt_dir = output_dir / "gt"
    raw_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    seen_seed_ids: set[str] = set()
    prepared_rows: List[Dict[str, Any]] = []

    for row in rows:
        if row.get("row_type") != "raw_real_document":
            raise ValueError(
                f"Unsupported row_type={row.get('row_type')!r}; expected 'raw_real_document'"
            )

        seed_id = _resolve_seed_id(row)
        if seed_id in seen_seed_ids:
            raise ValueError(
                f"Duplicate seed id derived from source filenames: {seed_id}"
            )
        seen_seed_ids.add(seed_id)

        supervision = dict(row.get("supervision", {}))
        current_state = str(supervision.get("current_supervision_state", "")).strip()
        if require_eligible and current_state not in ELIGIBLE_SUPERVISION_STATES:
            raise ValueError(
                "Bundle manifest requested augmentation_eligible_only=true, "
                f"but row {seed_id} has state {current_state!r}"
            )

        markdown_ref = row.get("artifacts", {}).get("document_markdown")
        if not isinstance(markdown_ref, dict) or not markdown_ref.get("storage_uri"):
            raise ValueError(f"Row {seed_id} is missing artifacts.document_markdown")
        markdown_path = storage_uri_to_path(str(markdown_ref["storage_uri"]))
        if not markdown_path.is_file():
            raise ValueError(
                f"Markdown artifact for row {seed_id} does not exist: {markdown_path}"
            )

        current_truth = row.get("extraction", {}).get("current_canonical_truth")
        if not isinstance(current_truth, dict) or not current_truth:
            raise ValueError(
                f"Row {seed_id} is missing a non-empty extraction.current_canonical_truth"
            )

        raw_target = raw_dir / f"{seed_id}.md"
        gt_target = gt_dir / f"{seed_id}.json"
        raw_target.write_text(markdown_path.read_text(encoding="utf-8"), encoding="utf-8")
        _dump_json(gt_target, current_truth)

        prepared_rows.append(
            {
                "seed_id": seed_id,
                "job_id": row.get("document", {}).get("job_id"),
                "document_id": row.get("document", {}).get("document_id"),
                "source_file_name": row.get("document", {}).get("source_file_name"),
                "current_supervision_state": current_state,
                "corpus_name": corpus_name,
                "artifacts": {
                    "document_markdown": dict(markdown_ref),
                    "source_file": row.get("artifacts", {}).get("source_file"),
                },
            }
        )

    summary = {
        "bundle_path": str(bundle_path.resolve()),
        "snapshot_id": manifest.get("snapshot_id"),
        "corpus_name": corpus_name,
        "row_count": len(rows),
        "prepared_count": len(prepared_rows),
        "seed_ids": [item["seed_id"] for item in prepared_rows],
        "filters": manifest_filters,
        "rows": prepared_rows,
    }
    _dump_json(output_dir / "seed_manifest.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare Block 1 raw/gt seed folders from a raw export bundle"
    )
    parser.add_argument(
        "--bundle-path",
        required=True,
        help="Path to raw export bundle.zip",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output directory that will receive raw/, gt/, and seed_manifest.json",
    )
    parser.add_argument(
        "--corpus",
        default="default",
        help="Corpus name to record in the seed manifest",
    )
    args = parser.parse_args()

    bundle_path = Path(args.bundle_path)
    if not bundle_path.is_file():
        print(f"Error: bundle-path '{bundle_path}' not found", file=sys.stderr)
        sys.exit(1)

    output_dir = Path(args.output_dir)
    summary = prepare_seeds_from_bundle(
        bundle_path,
        output_dir,
        corpus_name=args.corpus,
    )

    print(
        f"Prepared {summary['prepared_count']} seeds in corpus '{summary['corpus_name']}'"
    )
    print(f"Seed ids: {', '.join(summary['seed_ids'])}")
    print(f"Outputs saved to {output_dir}")


if __name__ == "__main__":
    main()
