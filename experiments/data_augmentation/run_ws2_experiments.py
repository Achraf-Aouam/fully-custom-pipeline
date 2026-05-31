from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from pipeline.data_augmentation.block1.contracts import SamplePaths
from pipeline.data_augmentation.block1.pipeline import dump_json, process_corpus
from pipeline.data_augmentation.block2.__main__ import load_block1_records
from pipeline.data_augmentation.block2.contracts import Block2Config
from pipeline.data_augmentation.block2.pipeline import run_block2
from pipeline.data_augmentation.block3.contracts import Block3Config
from pipeline.data_augmentation.block3.pipeline import run_block3


DEFAULT_MANIFEST = REPO_ROOT / "experiments" / "data_augmentation" / "ws2_subset_manifest.json"
DEFAULT_OUTPUT = REPO_ROOT / "output" / "ws2_experiments"


@dataclass(frozen=True)
class VariantSpec:
    name: str
    description: str
    block1: Dict[str, Any]
    block2: Dict[str, Any]
    block3: Dict[str, Any]


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_path(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else REPO_ROOT / path


def load_subset_manifest(path: Path) -> Dict[str, Any]:
    manifest = _read_json(path)
    resolved = {"version": manifest["version"], "reference_sets": manifest.get("reference_sets", {}), "corpora": {}}
    for corpus, entries in manifest["corpora"].items():
        resolved_entries = []
        for entry in entries:
            resolved_entry = dict(entry)
            for key in ("raw_path", "gt_path", "template_path", "reference_template_path"):
                if entry.get(key):
                    resolved_entry[key] = str(_resolve_path(entry[key]))
            resolved_entries.append(resolved_entry)
        resolved["corpora"][corpus] = resolved_entries
    return resolved


def default_variants(samples_per_skeleton: int) -> List[VariantSpec]:
    return [
        VariantSpec(
            name="baseline",
            description="Default full-LLM WS2 baseline on the fixed subset.",
            block1={},
            block2={},
            block3={"samples_per_skeleton": samples_per_skeleton},
        )
    ]


def load_variants(path: Path | None, *, samples_per_skeleton: int) -> List[VariantSpec]:
    if path is None:
        return default_variants(samples_per_skeleton)
    payload = _read_json(path)
    variants = []
    for raw in payload.get("variants", []):
        block3 = dict(raw.get("block3", {}))
        block3.setdefault("samples_per_skeleton", samples_per_skeleton)
        variants.append(
            VariantSpec(
                name=raw["name"],
                description=raw.get("description", raw["name"]),
                block1=dict(raw.get("block1", {})),
                block2=dict(raw.get("block2", {})),
                block3=block3,
            )
        )
    seen_names: set = set()
    for v in variants:
        if v.name in seen_names:
            raise ValueError(f"Duplicate variant name: {v.name!r}")
        seen_names.add(v.name)
    return variants


def _variant_bool(block: Dict[str, Any], key: str, default: bool) -> bool:
    value = block.get(key, default)
    return default if value is None else bool(value)


def _build_block3_config(
    block3_variant: Dict[str, Any],
    *,
    corpora: Iterable[str],
    block2_run_dir: Path,
    output_dir: Path,
) -> Block3Config:
    defaults = Block3Config()
    return Block3Config(
        corpora=tuple(corpora),
        block2_run_dir=str(block2_run_dir),
        samples_per_skeleton=int(
            block3_variant.get("samples_per_skeleton", defaults.samples_per_skeleton)
        ),
        max_docs_per_corpus=block3_variant.get(
            "max_docs_per_corpus", defaults.max_docs_per_corpus
        ),
        bow_model=str(block3_variant.get("bow_model", defaults.bow_model)),
        codegen_model=str(block3_variant.get("codegen_model", defaults.codegen_model)),
        sandbox_policy=str(
            block3_variant.get("sandbox_policy", defaults.sandbox_policy)
        ),
        bow_max_retries=int(
            block3_variant.get("bow_max_retries", defaults.bow_max_retries)
        ),
        bow_retry_backoff_s=float(
            block3_variant.get("bow_retry_backoff_s", defaults.bow_retry_backoff_s)
        ),
        cache_enabled=_variant_bool(
            block3_variant, "cache_enabled", defaults.cache_enabled
        ),
        synthesize_missing_placeholders=_variant_bool(
            block3_variant,
            "synthesize_missing_placeholders",
            defaults.synthesize_missing_placeholders,
        ),
        use_fallback_factories=_variant_bool(
            block3_variant, "use_fallback_factories", defaults.use_fallback_factories
        ),
        render_surface_forms=_variant_bool(
            block3_variant, "render_surface_forms", defaults.render_surface_forms
        ),
        apply_ocr_noise=_variant_bool(
            block3_variant, "apply_ocr_noise", defaults.apply_ocr_noise
        ),
        ocr_noise_level=float(
            block3_variant.get("ocr_noise_level", defaults.ocr_noise_level)
        ),
        per_occurrence_variation=_variant_bool(
            block3_variant,
            "per_occurrence_variation",
            defaults.per_occurrence_variation,
        ),
        apply_layout_perturbation=_variant_bool(
            block3_variant,
            "apply_layout_perturbation",
            defaults.apply_layout_perturbation,
        ),
        layout_perturbation_intensity=float(
            block3_variant.get(
                "layout_perturbation_intensity",
                defaults.layout_perturbation_intensity,
            )
        ),
        field_aware_ocr_noise=_variant_bool(
            block3_variant,
            "field_aware_ocr_noise",
            defaults.field_aware_ocr_noise,
        ),
        batch_bow_calls=_variant_bool(
            block3_variant, "batch_bow_calls", defaults.batch_bow_calls
        ),
        bow_prompt_path=block3_variant.get(
            "bow_prompt_path", defaults.bow_prompt_path
        ),
        codegen_prompt_path=block3_variant.get(
            "codegen_prompt_path", defaults.codegen_prompt_path
        ),
        tier_override_rules=tuple(
            block3_variant.get("tier_override_rules", defaults.tier_override_rules)
        ),
        resume_run_dir=block3_variant.get(
            "resume_run_dir", defaults.resume_run_dir
        ),
        seed=int(block3_variant.get("seed", defaults.seed)),
        output_dir=str(output_dir),
        verbose=_variant_bool(block3_variant, "verbose", defaults.verbose),
        no_llm=_variant_bool(block3_variant, "no_llm", defaults.no_llm),
        llm_max_workers=int(
            block3_variant.get("llm_max_workers", defaults.llm_max_workers)
        ),
    )


def _build_samples(entries: Iterable[Dict[str, Any]], corpus: str) -> List[SamplePaths]:
    samples = []
    for entry in entries:
        samples.append(
            SamplePaths(
                doc_id=entry["doc_id"],
                raw_path=Path(entry["raw_path"]),
                gt_path=Path(entry["gt_path"]),
                template_path=Path(entry["template_path"]) if entry.get("template_path") else None,
                corpus_name=corpus,
            )
        )
    return samples


def _token_jaccard(left: str, right: str) -> float:
    left_tokens = {token for token in left.lower().split() if token}
    right_tokens = {token for token in right.lower().split() if token}
    if not left_tokens and not right_tokens:
        return 1.0
    union = left_tokens | right_tokens
    if not union:
        return 0.0
    return len(left_tokens & right_tokens) / len(union)


def _placeholder_jaccard(left: str, right: str) -> float:
    import re

    pattern = re.compile(r"\{\{([A-Za-z0-9_]+)\}\}")
    left_names = set(pattern.findall(left))
    right_names = set(pattern.findall(right))
    if not left_names and not right_names:
        return 1.0
    union = left_names | right_names
    if not union:
        return 0.0
    return len(left_names & right_names) / len(union)


def _summarize_block1_failures(block1_results: Dict[str, Any]) -> Dict[str, Dict[str, int]]:
    by_corpus: Dict[str, Dict[str, int]] = {}
    for corpus, results in block1_results["results"].items():
        counts: Dict[str, int] = {}
        for result in results:
            for reason in result.get("unmatched_reasons", {}).values():
                counts[reason] = counts.get(reason, 0) + 1
        by_corpus[corpus] = counts
    return by_corpus


def _measure_block2_drift(
    manifest: Dict[str, Any],
    block2_run_dir: Path,
) -> Dict[str, Any]:
    by_corpus: Dict[str, List[Dict[str, Any]]] = {}
    for corpus, entries in manifest["corpora"].items():
        corpus_rows = []
        for entry in entries:
            reference_path = entry.get("reference_template_path")
            if not reference_path:
                continue
            produced = block2_run_dir / corpus / entry["doc_id"] / "template_v4.md"
            if not produced.is_file():
                continue
            produced_text = produced.read_text(encoding="utf-8")
            reference_text = Path(reference_path).read_text(encoding="utf-8")
            corpus_rows.append(
                {
                    "doc_id": entry["doc_id"],
                    "token_jaccard": round(_token_jaccard(produced_text, reference_text), 4),
                    "placeholder_jaccard": round(_placeholder_jaccard(produced_text, reference_text), 4),
                }
            )
        if corpus_rows:
            by_corpus[corpus] = corpus_rows
    return by_corpus


def _write_markdown_report(run_dir: Path, variant: VariantSpec, summary: Dict[str, Any]) -> None:
    lines = [
        f"# WS2 Experiment Report - {variant.name}",
        "",
        variant.description,
        "",
        "## Recommendation",
        "",
        summary["recommendation"],
        "",
        "## Block 3",
        "",
    ]
    for corpus, corpus_summary in summary["block3"]["corpus_summaries"].items():
        lines.extend(
            [
                f"### {corpus}",
                "",
                f"- valid sample rate: {corpus_summary['valid_sample_rate_pct']}%",
                f"- fallback rate: {corpus_summary['fallback_rate_pct']}%",
                f"- non-canonical variation rate: {corpus_summary['non_canonical_variation_rate_pct']}%",
                f"- quarantine reasons: {corpus_summary['quarantine_reasons']}",
                "",
            ]
        )
    lines.extend(["## Block 1 Failures", ""])
    for corpus, reasons in summary["block1_failures"].items():
        lines.append(f"- {corpus}: {reasons}")
    lines.extend(["", "## Block 2 Drift", ""])
    for corpus, rows in summary["block2_drift"].items():
        lines.append(f"- {corpus}: {rows}")
    lines.append("")
    (run_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def _variant_recommendation(summary: Dict[str, Any]) -> str:
    corpus_summaries = summary["block3"]["corpus_summaries"]
    if not corpus_summaries:
        return "Keep this as a diagnostic variant only: no corpus data was produced (corpus_summaries is empty)."
    if all(item["valid_sample_rate_pct"] >= 80.0 for item in corpus_summaries.values()):
        if all(item["fallback_rate_pct"] <= 35.0 for item in corpus_summaries.values()):
            return "Promote this variant: quality looks usable and the fallback burden is still manageable."
    return "Keep this as a diagnostic variant only: inspect the corpus rows and the failure buckets before promoting."


def run_variant(
    manifest: Dict[str, Any],
    variant: VariantSpec,
    *,
    output_root: Path,
) -> Dict[str, Any]:
    variant_root = output_root / variant.name
    block1_root = variant_root / "block1"
    block2_root = variant_root / "block2"
    block3_root = variant_root / "block3"
    variant_root.mkdir(parents=True, exist_ok=True)

    block1_results = {"results": {}, "summary": {}}
    for corpus, entries in manifest["corpora"].items():
        samples = _build_samples(entries, corpus)
        corpus_out = block1_root / corpus
        results, summary = process_corpus(
            samples,
            output_dir=corpus_out,
            top_k=int(variant.block1.get("top_k", 6)),
            fuzzy_acceptance_threshold=float(variant.block1.get("fuzzy_acceptance_threshold", 84.0)),
            key_type_fuzzy_gates=variant.block1.get("key_type_fuzzy_gates"),
        )
        for result in results:
            result["corpus_name"] = corpus
        block1_results["results"][corpus] = results
        block1_results["summary"][corpus] = summary

    block1_results_path = variant_root / "block1_results.json"
    dump_json(block1_results_path, block1_results)

    records_by_corpus = load_block1_records(block1_results_path)
    block2_result = run_block2(
        Block2Config(
            corpora=tuple(records_by_corpus.keys()),
            block1_results_path=str(block1_results_path),
            no_llm=bool(variant.block2.get("no_llm", False)),
            use_cloud_review=bool(variant.block2.get("use_cloud_review", True)),
            use_structured_extra_sweep=bool(variant.block2.get("use_structured_extra_sweep", True)),
            allow_review_extra_placeholders=bool(variant.block2.get("allow_review_extra_placeholders", False)),
            review_consistency_fallback=bool(variant.block2.get("review_consistency_fallback", True)),
            max_docs_per_corpus=variant.block2.get("max_docs_per_corpus"),
            semantic_review_prompt_path=variant.block2.get("semantic_review_prompt_path"),
            output_dir=str(block2_root),
        ),
        records_by_corpus,
    )

    block3_result = run_block3(
        _build_block3_config(
            variant.block3,
            corpora=records_by_corpus.keys(),
            block2_run_dir=Path(block2_result["run_dir"]),
            output_dir=block3_root,
        )
    )

    summary = {
        "variant": variant.name,
        "description": variant.description,
        "block1_summary": block1_results["summary"],
        "block1_failures": _summarize_block1_failures(block1_results),
        "block2": block2_result["summary"],
        "block2_drift": _measure_block2_drift(manifest, Path(block2_result["run_dir"])),
        "block3": block3_result["summary"],
    }
    summary["recommendation"] = _variant_recommendation(summary)
    dump_json(variant_root / "summary.json", summary)
    _write_markdown_report(variant_root, variant, summary)
    return summary


def _write_comparison(output_root: Path, summaries: List[Dict[str, Any]]) -> None:
    comparison = {"variants": summaries}
    dump_json(output_root / "comparison.json", comparison)

    def _avg_valid(s: Dict[str, Any]) -> float:
        items = list(s["block3"]["corpus_summaries"].values())
        return sum(i["valid_sample_rate_pct"] for i in items) / len(items) if items else 0.0

    ranked = sorted(summaries, key=_avg_valid, reverse=True)
    best_rate = _avg_valid(ranked[0]) if ranked else 0.0
    lines = ["# WS2 Variant Comparison (ranked by avg valid_sample_rate_pct)", ""]
    for rank, summary in enumerate(ranked, 1):
        avg = _avg_valid(summary)
        tag = " (baseline)" if rank == 1 else f" ({avg - best_rate:+.1f}% vs best)"
        lines.append(f"## #{rank} {summary['variant']} --avg valid {avg:.1f}%{tag}")
        lines.append("")
        lines.append(summary["recommendation"])
        lines.append("")
        for corpus, cs in summary["block3"]["corpus_summaries"].items():
            lines.append(
                f"- {corpus}: valid={cs['valid_sample_rate_pct']}% "
                f"fallback={cs['fallback_rate_pct']}% "
                f"variation={cs['non_canonical_variation_rate_pct']}%"
            )
        lines.append("")
    (output_root / "comparison.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run WS2 augmentation experiments on the fixed subset.")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--variant-file", default=None)
    parser.add_argument("--variant", action="append", default=[])
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--samples-per-skeleton", type=int, default=5)
    args = parser.parse_args()

    manifest = load_subset_manifest(Path(args.manifest))
    variants = load_variants(
        Path(args.variant_file) if args.variant_file else None,
        samples_per_skeleton=args.samples_per_skeleton,
    )
    if args.variant:
        requested = set(args.variant)
        variants = [variant for variant in variants if variant.name in requested]
    if not variants:
        raise SystemExit("No variants selected.")

    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    summaries: List[Dict[str, Any]] = []
    failed_variants: List[str] = []
    for variant in variants:
        print(f"[WS2] Running variant: {variant.name!r} ...", flush=True)
        try:
            summary = run_variant(manifest, variant, output_root=output_root)
            summaries.append(summary)
            print(f"[WS2] Variant {variant.name!r} complete.", flush=True)
        except Exception as exc:
            print(f"[WS2] ERROR: variant {variant.name!r} failed: {exc}", flush=True)
            failed_variants.append(variant.name)
    if failed_variants:
        print(f"[WS2] WARNING: {len(failed_variants)} variant(s) failed: {failed_variants}", flush=True)
    print(f"[WS2] {len(summaries)}/{len(variants)} variant(s) completed.", flush=True)
    _write_comparison(output_root, summaries)
    print(json.dumps({"output_dir": str(output_root), "variants": [s["variant"] for s in summaries]}, indent=2))


if __name__ == "__main__":
    main()
