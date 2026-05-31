"""
Create a raw lineage export bundle from the canonical storage layer.

This script now shares the same snapshot/export logic used by the API, so the
bundle layout and row schema stay aligned across operator workflows.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.core.job_store import JobStore


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create a raw real-document export bundle (manifest.json + rows.jsonl)."
    )
    parser.add_argument(
        "--db-path",
        default="output/pipeline_jobs.db",
        help="Path to the lineage SQLite database",
    )
    parser.add_argument(
        "--created-by",
        default=None,
        help="Operator or service identifier stored in the snapshot manifest",
    )
    parser.add_argument(
        "--note",
        default=None,
        help="Optional note stored in the snapshot manifest",
    )
    parser.add_argument(
        "--only-reviewed",
        action="store_true",
        default=False,
        help="Exclude unreviewed rows from the raw export bundle",
    )
    parser.add_argument(
        "--augmentation-eligible-only",
        action="store_true",
        default=False,
        help="Export only augmentation-eligible reviewed rows",
    )
    parser.add_argument(
        "--document-id",
        action="append",
        dest="document_ids",
        default=None,
        help="Restrict export to one or more document IDs",
    )
    parser.add_argument("--created-from", default=None)
    parser.add_argument("--created-to", default=None)
    args = parser.parse_args()

    db_path = Path(args.db_path)
    if not db_path.exists():
        print(f"Database not found: {db_path}", file=sys.stderr)
        return 1

    store = JobStore(db_path=str(db_path))
    snapshot = store.create_raw_export_snapshot(
        filters={
            "completed_only": True,
            "include_unreviewed": not args.only_reviewed,
            "include_augmented": False,
            "augmentation_eligible_only": args.augmentation_eligible_only,
            "document_ids": args.document_ids,
            "created_from": args.created_from,
            "created_to": args.created_to,
        },
        created_by=args.created_by,
        note=args.note,
    )

    bundle_path = store.get_export_bundle_path(snapshot["snapshot_id"])
    print(json.dumps(snapshot, indent=2, ensure_ascii=False))
    if bundle_path:
        print(f"Bundle: {bundle_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
