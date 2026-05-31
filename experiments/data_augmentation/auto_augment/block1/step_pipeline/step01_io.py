from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from step_pipeline.contracts import LoadedSample, ProjectPaths, SamplePaths


def find_project_root(start: Optional[Path] = None) -> Path:
    start = (start or Path.cwd()).resolve()
    for candidate in [start, *start.parents]:
        has_order = (candidate / "datasets" / "source" / "order").exists()
        has_spec = (candidate / "docs" / "specs" / "pipeline_spec.md").exists()
        if has_order and has_spec:
            return candidate
    raise RuntimeError(
        "Could not locate the project root from the current working directory."
    )


def build_project_paths(project_root: Path) -> ProjectPaths:
    artifact_dir = project_root / "auto_augment" / "block1" / "artifacts"
    return ProjectPaths(
        project_root=project_root,
        spec_path=project_root / "docs" / "specs" / "pipeline_spec.md",
        order_dir=project_root / "datasets" / "source" / "order",
        artifact_dir=artifact_dir,
        v1_dir=artifact_dir / "v1",
        log_dir=artifact_dir / "logs",
        validation_dir=artifact_dir / "validation",
    )


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def dump_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def dump_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def sort_key(path: Path) -> Tuple[int, str]:
    stem = path.stem
    if stem.endswith("_og"):
        stem = stem[:-3]
    try:
        return int(stem), stem
    except ValueError:
        return 10**9, stem


# ---------------------------------------------------------------------------
# Order discovery (original convention: N_og.md + N.json + N.md in same dir)
# ---------------------------------------------------------------------------

def discover_samples(order_dir: Path) -> List[SamplePaths]:
    """Original order-only discovery. Kept for backward compatibility."""
    return discover_order_samples(order_dir)


def discover_order_samples(order_dir: Path) -> List[SamplePaths]:
    samples: List[SamplePaths] = []
    for raw_path in sorted(order_dir.glob("*_og.md"), key=sort_key):
        stem = raw_path.stem[:-3]
        gt_path = order_dir / f"{stem}.json"
        template_path = order_dir / f"{stem}.md"
        if gt_path.exists():
            samples.append(
                SamplePaths(
                    doc_id=stem,
                    raw_path=raw_path,
                    gt_path=gt_path,
                    template_path=template_path if template_path.exists() else None,
                    corpus_name="order",
                )
            )
    return samples


# ---------------------------------------------------------------------------
# Invoice discovery: raw in eval/invoice_inputs, GT in source/invoice, templates in source/invoice
# ---------------------------------------------------------------------------

def discover_invoice_samples(project_root: Path) -> List[SamplePaths]:
    raw_dir = project_root / "datasets" / "eval" / "invoice_inputs"
    gt_dir = project_root / "datasets" / "source" / "invoice"
    template_dir = gt_dir  # templates and GT are in the same directory

    samples: List[SamplePaths] = []
    for raw_path in sorted(raw_dir.glob("*.md"), key=sort_key):
        stem = raw_path.stem
        gt_path = gt_dir / f"{stem}.json"
        template_path = template_dir / f"{stem}.md"
        if gt_path.exists():
            samples.append(
                SamplePaths(
                    doc_id=f"invoice_{stem}",
                    raw_path=raw_path,
                    gt_path=gt_path,
                    template_path=template_path if template_path.exists() else None,
                    corpus_name="invoice",
                )
            )
    return samples


# ---------------------------------------------------------------------------
# VEHICLE discovery: VIN subdirectories with separate raw/GT/template dirs
# ---------------------------------------------------------------------------

def discover_vehicle_samples(project_root: Path) -> List[SamplePaths]:
    raw_base = project_root / "datasets" / "source" / "vehicle" / "VEHICLE_md"
    gt_base = project_root / "datasets" / "source" / "vehicle" / "vehicle_gt_new"
    template_base = project_root / "datasets" / "source" / "vehicle" / "VEHICLE_template"

    samples: List[SamplePaths] = []
    if not raw_base.exists():
        return samples

    for vin_dir in sorted(raw_base.iterdir()):
        if not vin_dir.is_dir():
            continue
        vin = vin_dir.name
        for raw_path in sorted(vin_dir.glob("*.md")):
            doc_name = raw_path.stem
            # GT JSON uses underscores instead of spaces
            gt_name = doc_name.replace(" ", "_") + ".json"
            gt_path = gt_base / vin / gt_name
            template_path = template_base / vin / raw_path.name

            if gt_path.exists():
                samples.append(
                    SamplePaths(
                        doc_id=f"vehicle_{vin}_{doc_name}",
                        raw_path=raw_path,
                        gt_path=gt_path,
                        template_path=template_path if template_path.exists() else None,
                        corpus_name="vehicle",
                    )
                )
    return samples


# ---------------------------------------------------------------------------
# Unified discovery
# ---------------------------------------------------------------------------

def discover_all_samples(project_root: Path) -> Dict[str, List[SamplePaths]]:
    """Discover samples from all three corpora."""
    order_dir = project_root / "datasets" / "source" / "order"
    return {
        "order": discover_order_samples(order_dir),
        "invoice": discover_invoice_samples(project_root),
        "vehicle": discover_vehicle_samples(project_root),
    }


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_sample_from_paths(sample: SamplePaths) -> LoadedSample:
    raw_text = read_text(sample.raw_path)
    gt = json.loads(read_text(sample.gt_path))
    template_text = ""
    if sample.template_path is not None and sample.template_path.exists():
        template_text = read_text(sample.template_path)
    return LoadedSample(
        doc_id=sample.doc_id,
        raw_path=sample.raw_path,
        gt_path=sample.gt_path,
        template_path=sample.template_path,
        raw_text=raw_text,
        gt=gt,
        template_text=template_text,
    )


def load_sample(samples: Sequence[SamplePaths], doc_id: str) -> LoadedSample:
    for sample in samples:
        if sample.doc_id == str(doc_id):
            return load_sample_from_paths(sample)
    raise KeyError(f"No sample found for doc_id={doc_id}")
