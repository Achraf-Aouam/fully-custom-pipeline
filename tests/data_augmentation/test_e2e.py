"""End-to-end test for the data augmentation pipeline: Block 1 → Block 2 → Block 3."""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import pytest

# Add repo root to path
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

FIXTURES = Path(__file__).parent / "fixtures"
OUTPUT_DIR = REPO_ROOT / "output" / "test_augmentation"


@pytest.fixture()
def block1_results_path() -> Path:
    return _run_block1()


@pytest.fixture()
def block2_run_dir(block1_results_path: Path) -> Path:
    return _run_block2(block1_results_path)


def _run_block1() -> Path:
    print("=" * 60)
    print("BLOCK 1: GT Reverse Matching")
    print("=" * 60)

    from pipeline.data_augmentation.block1.contracts import SamplePaths, LoadedSample
    from pipeline.data_augmentation.block1.pipeline import (
        load_sample_from_paths,
        process_document,
        process_corpus,
        dump_json,
    )

    # Discover samples
    raw_dir = FIXTURES / "raw"
    gt_dir = FIXTURES / "gt"
    template_dir = FIXTURES / "templates"

    sample = SamplePaths(
        doc_id="doc_001",
        raw_path=raw_dir / "doc_001.md",
        gt_path=gt_dir / "doc_001.json",
        template_path=template_dir / "doc_001.md",
        corpus_name="test",
    )
    assert sample.raw_path.is_file(), f"Raw file missing: {sample.raw_path}"
    assert sample.gt_path.is_file(), f"GT file missing: {sample.gt_path}"
    print(f"  Sample discovered: {sample.doc_id}")

    # Load sample
    loaded = load_sample_from_paths(sample)
    assert loaded.raw_text, "Raw text is empty"
    assert loaded.gt, "GT is empty"
    assert loaded.template_text, "Template text is empty"
    print(f"  Sample loaded: {len(loaded.raw_text)} chars, {len(loaded.gt)} GT keys")

    # Process single document
    b1_output = OUTPUT_DIR / "block1"
    result = process_document(loaded, output_dir=b1_output)

    matched = result["matched_key_count"]
    total = result["gt_key_count"]
    print(f"  Matched: {matched}/{total} GT keys")
    print(f"  Strategies: {result['strategy_group_counts']}")
    print(f"  Unmatched: {result['unmatched_keys']}")

    # Check validation against template
    val = result["validation"]
    print(f"  Validation: status={val['status']}, ratio={val['ratio']:.2f}")

    assert matched > 0, "No GT keys matched at all!"
    assert matched >= total * 0.7, f"Too few matched: {matched}/{total}"

    # Process corpus
    results, summary = process_corpus([sample], output_dir=b1_output)
    assert len(results) == 1
    print(f"  Corpus summary: {summary['gt_keys_matched']}/{summary['gt_keys_total']} matched")

    # Save for Block 2
    dump_json(b1_output / "block1_results.json", {
        "corpus": "test",
        "results": results,
        "summary": summary,
    })
    print(f"  Results saved to {b1_output}")

    # Test metrics module
    from pipeline.data_augmentation.block1.metrics import (
        compute_per_key_metrics,
        compute_failure_analysis,
        compute_strategy_per_key,
    )
    key_metrics = compute_per_key_metrics(results)
    failures = compute_failure_analysis(results)
    strategies = compute_strategy_per_key(results)
    print(f"  Metrics: {len(key_metrics)} keys analyzed, {len(failures)} failures")

    print("  BLOCK 1: PASSED\n")
    return b1_output / "block1_results.json"


def _run_block2(block1_results_path: Path) -> Path:
    print("=" * 60)
    print("BLOCK 2: Template Hardening")
    print("=" * 60)

    from pipeline.data_augmentation.block2.contracts import Block1Record, Block2Config
    from pipeline.data_augmentation.block2.pipeline import run_block2

    # Load Block 1 results
    data = json.loads(block1_results_path.read_text(encoding="utf-8"))
    raw_results = data.get("results", [])

    records = []
    for r in raw_results:
        records.append(Block1Record(
            doc_id=r.get("doc_id", "unknown"),
            corpus_name="test",
            raw_text=r.get("raw_text", ""),
            gt=r.get("gt", {}),
            block1_template_text=r.get("reconstructed_text", ""),
            manual_template_text=r.get("template_text", ""),
            block1_unmatched_keys=r.get("unmatched_keys", []),
            block1_unmatched_reasons=r.get("unmatched_reasons", {}),
            block1_validation=r.get("validation", {}),
            source_record=r,
        ))

    assert len(records) > 0, "No records loaded from Block 1 results"
    print(f"  Loaded {len(records)} records from Block 1")

    config = Block2Config(
        corpora=("test",),
        no_llm=True,  # no LLM calls for testing
        use_cloud_review=False,
        use_structured_extra_sweep=True,
        use_local_extra_inference=False,
        output_dir=str(OUTPUT_DIR / "block2"),
    )

    result = run_block2(config, {"test": records})

    assert "run_dir" in result, "No run_dir in block2 result"
    assert "summary" in result, "No summary in block2 result"
    print(f"  Run saved to {result['run_dir']}")

    for corpus, summary in result["summary"].items():
        print(f"  {corpus}: GT recall {summary['gt_recall_pct']}%, "
              f"extras {summary['avg_extra_placeholders']}")

    # Verify artifacts written
    run_dir = Path(result["run_dir"])
    manifest = run_dir / "run_manifest.json"
    assert manifest.is_file(), f"Missing manifest: {manifest}"

    # Check per-doc artifacts
    for corpus_results in result["results"].values():
        for doc_result in corpus_results:
            doc_id = doc_result["doc_id"]
            doc_dir = run_dir / "test" / doc_id
            assert doc_dir.is_dir(), f"Missing doc dir: {doc_dir}"
            assert (doc_dir / "template_v4.md").is_file(), f"Missing template_v4: {doc_dir}"
            assert (doc_dir / "placeholder_map.json").is_file(), f"Missing pmap: {doc_dir}"
            pmap = json.loads((doc_dir / "placeholder_map.json").read_text(encoding="utf-8"))
            gt_count = len(pmap.get("gt_placeholders", {}))
            non_gt_count = len(pmap.get("non_gt_placeholders", {}))
            print(f"  Doc {doc_id}: {gt_count} GT + {non_gt_count} non-GT placeholders")
            template_v4 = (doc_dir / "template_v4.md").read_text(encoding="utf-8")
            placeholder_names = set(__import__("re").findall(r"\{\{([A-Za-z0-9_]+)\}\}", template_v4))
            mapped_names = set(pmap.get("gt_placeholders", {})) | set(pmap.get("non_gt_placeholders", {}))
            assert placeholder_names == mapped_names, (
                f"Template/map mismatch for {doc_id}: "
                f"template_only={sorted(placeholder_names - mapped_names)}, "
                f"map_only={sorted(mapped_names - placeholder_names)}"
            )

    print("  BLOCK 2: PASSED\n")
    return run_dir


def _run_block3(block2_run_dir: Path) -> Path:
    print("=" * 60)
    print("BLOCK 3: Factory Generation & Filling")
    print("=" * 60)

    from pipeline.data_augmentation.block3.contracts import Block3Config
    from pipeline.data_augmentation.block3.pipeline import run_block3

    config = Block3Config(
        corpora=("test",),
        block2_run_dir=str(block2_run_dir),
        samples_per_skeleton=5,
        no_llm=True,  # no LLM calls for testing
        cache_enabled=False,
        seed=42,
        output_dir=str(OUTPUT_DIR / "block3"),
    )

    result = run_block3(config)

    assert "run_dir" in result, "No run_dir in block3 result"
    assert "summary" in result, "No summary in block3 result"
    print(f"  Run saved to {result['run_dir']}")

    summary = result["summary"]
    print(f"  Skeletons: {summary['total_skeletons']}")
    print(f"  Valid samples: {summary['total_valid']}")
    print(f"  Quarantined: {summary['total_quarantined']}")
    print(f"  Dataset rows: {summary['dataset_rows']}")

    assert summary["total_skeletons"] > 0, "No skeletons processed"
    assert summary["dataset_rows"] > 0, "Expected at least one valid dataset row"

    # Verify artifacts
    run_dir = Path(result["run_dir"])
    assert (run_dir / "run_manifest.json").is_file(), "Missing manifest"
    assert (run_dir / "summary.json").is_file(), "Missing summary"

    # Check dataset.jsonl
    dataset_path = run_dir / "dataset.jsonl"
    if summary["dataset_rows"] > 0:
        assert dataset_path.is_file(), "Missing dataset.jsonl"
        rows = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").strip().splitlines()]
        print(f"  dataset.jsonl: {len(rows)} rows")
        # Validate row structure
        for row in rows[:2]:
            assert "input" in row, "Row missing 'input' field"
            assert "output" in row, "Row missing 'output' field"
            assert "_meta" in row, "Row missing '_meta' field"
            gt = json.loads(row["output"])
            print(f"    Sample GT keys: {list(gt.keys())[:5]}...")
    else:
        print("  No valid samples (all quarantined) - checking quarantine artifacts...")

    # Check per-doc artifacts
    for corpus_results in result["results"].values():
        for doc_result in corpus_results:
            doc_id = doc_result["doc_id"]
            source = doc_result["skeleton_source"]
            source_label = f"{doc_id}_{source}"
            doc_dir = run_dir / "test" / source_label
            assert doc_dir.is_dir(), f"Missing doc dir: {doc_dir}"
            assert (doc_dir / "factories.json").is_file(), f"Missing factories: {doc_dir}"
            assert (doc_dir / "tier_assignments.json").is_file(), f"Missing tiers: {doc_dir}"

            tiers = json.loads((doc_dir / "tier_assignments.json").read_text(encoding="utf-8"))
            tier_counts = {}
            for t in tiers.values():
                tier_counts[t] = tier_counts.get(t, 0) + 1
            print(f"  Doc {doc_id}: tiers={tier_counts}, "
                  f"valid={doc_result['valid_samples']}, quarantined={doc_result['quarantined_samples']}")

            # Verify sidecar files
            for i in range(min(2, doc_result["total_samples"])):
                filled_path = doc_dir / f"sample_{i}_filled.md"
                gt_path = doc_dir / f"sample_{i}_gt.json"
                meta_path = doc_dir / f"sample_{i}_meta.json"
                assert filled_path.is_file(), f"Missing filled: {filled_path}"
                assert gt_path.is_file(), f"Missing GT: {gt_path}"
                assert meta_path.is_file(), f"Missing meta: {meta_path}"
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if not meta.get("quarantined"):
                    filled_text = filled_path.read_text(encoding="utf-8")
                    assert "{{" not in filled_text, f"Accepted sample still has placeholders: {filled_path}"

    print("  BLOCK 3: PASSED\n")
    return run_dir


def test_block1():
    """Test Block 1: GT reverse matching."""
    _run_block1()


def test_block2(block1_results_path: Path):
    """Test Block 2: Template hardening."""
    _run_block2(block1_results_path)


def test_block3(block2_run_dir: Path):
    """Test Block 3: Factory generation and filling."""
    _run_block3(block2_run_dir)


def test_individual_modules():
    """Test individual module functionality."""
    print("=" * 60)
    print("MODULE TESTS")
    print("=" * 60)

    # Test normalization
    from pipeline.data_augmentation.block1.normalization import (
        date_variants, numeric_variants, normalize_for_fuzzy,
        boundary_ok, parse_date, placeholder_for,
    )
    assert len(date_variants("15/03/2025")) > 5, "date_variants too few"
    assert len(numeric_variants(8551.50)) > 3, "numeric_variants too few"
    assert normalize_for_fuzzy("SOCIÉTÉ ATLAS") == "societe atlas"
    assert boundary_ok("hello world", 6, 11) is True
    assert parse_date("15/03/2025") is not None
    assert placeholder_for("test_key") == "{{test_key}}"
    print("  Normalization: OK")

    # Test strict matching
    from pipeline.data_augmentation.block1.strict_matching import (
        search_exact_candidates, search_date_candidates, search_numeric_candidates,
    )
    text = "Invoice date: 15/03/2025 total: 8551.50 MAD"
    exact = search_exact_candidates(text, "15/03/2025", [])
    assert len(exact) > 0, "Exact match failed"
    date = search_date_candidates(text, "15/03/2025", [])
    assert len(date) > 0, "Date match failed"
    numeric = search_numeric_candidates(text, 8551.50, [])
    assert len(numeric) > 0, "Numeric match failed"
    print("  Strict matching: OK")

    # Test fuzzy matching
    from pipeline.data_augmentation.block1.fuzzy_matching import search_fuzzy_candidates
    fuzzy = search_fuzzy_candidates(text, "Invoice date", [])
    assert len(fuzzy) > 0, "Fuzzy match produced no candidates"
    print("  Fuzzy matching: OK")

    # Test Block 2 obfuscation
    from pipeline.data_augmentation.block2.obfuscation import obfuscate_gt_values
    gt = {"name": "Mohamed BENNANI", "date": "15/03/2025"}
    raw = "Client: Mohamed BENNANI\nDate: 15/03/2025"
    result = obfuscate_gt_values(raw, gt)
    assert "{{name}}" in result.text, f"Obfuscation failed: {result.text}"
    assert "{{date}}" in result.text, f"Date obfuscation failed: {result.text}"
    assert len(result.records) == 2, f"Expected 2 records, got {len(result.records)}"
    print("  Block 2 obfuscation: OK")

    # Test Block 2 structured extras
    from pipeline.data_augmentation.block2.structured_extras import infer_structured_extra_placeholders
    template = "Date: {{date}}\nPhone: 06 12 34 56 78\nEmail: test@example.com"
    extras, meta = infer_structured_extra_placeholders(template, gt_keys=["date"])
    print(f"  Block 2 structured extras: {len(extras)} detected")

    # Test Block 3 triage
    from pipeline.data_augmentation.block3.contracts import PlaceholderEntry, GenerationTier
    from pipeline.data_augmentation.block3.triage import classify_placeholder
    date_entry = PlaceholderEntry(name="invoice_date", source="gt", value_type="date",
                                  description="Invoice date", consistent=False, confidence=1.0, occurrences=1)
    assert classify_placeholder(date_entry) == GenerationTier.HARDCODED
    org_entry = PlaceholderEntry(name="company_name", source="gt", value_type="organization",
                                 description="Company", consistent=True, confidence=1.0, occurrences=1)
    assert classify_placeholder(org_entry) == GenerationTier.BAG_OF_WORDS
    print("  Block 3 triage: OK")

    # Test Block 3 hardcoded factories
    from pipeline.data_augmentation.block3.hardcoded_factories import build_hardcoded_factory
    factory = build_hardcoded_factory(date_entry)
    assert factory is not None, "Date factory returned None"
    assert len(factory.values) > 0, "Date factory has no values"
    print(f"  Block 3 hardcoded factory: {len(factory.values)} date values generated")

    # Test Block 3 validation
    from pipeline.data_augmentation.block3.validation import validate_text_quality, sanitize_known_placeholder_residue
    clean_text = "This is clean text with no placeholders."
    quality = validate_text_quality(clean_text)
    assert quality["valid"], f"Clean text failed validation: {quality}"

    dirty_text = "Leftover {{placeholder}} and orphan }}"
    quality2 = validate_text_quality(dirty_text)
    assert not quality2["valid"], "Dirty text passed validation"
    assert quality2["leftover_placeholder_count"] == 1
    print("  Block 3 validation: OK")

    # Test Block 3 filler
    from pipeline.data_augmentation.block3.contracts import SkeletonRecord, FactorySpec
    from pipeline.data_augmentation.block3.filler import fill_template
    skeleton = SkeletonRecord(
        doc_id="test", corpus_name="test", skeleton_source="block2",
        template_text="Invoice {{invoice_number}} dated {{invoice_date}}",
        placeholder_map={},
        gt_placeholders={
            "invoice_number": PlaceholderEntry(name="invoice_number", source="gt", value_type="code",
                                                description="", consistent=False, confidence=1.0,
                                                occurrences=1, is_gt=True),
            "invoice_date": PlaceholderEntry(name="invoice_date", source="gt", value_type="date",
                                              description="", consistent=False, confidence=1.0,
                                              occurrences=1, is_gt=True),
        },
    )
    factories = {
        "invoice_number": FactorySpec(placeholder_name="invoice_number", tier=GenerationTier.HARDCODED,
                                       value_type="code", values=["FAC-001", "FAC-002", "FAC-003"]),
        "invoice_date": FactorySpec(placeholder_name="invoice_date", tier=GenerationTier.HARDCODED,
                                     value_type="date", values=["01/01/2025", "15/06/2025"]),
    }
    filled = fill_template(skeleton, factories, sample_id=0)
    assert "{{" not in filled.filled_text, f"Unfilled placeholders: {filled.filled_text}"
    assert len(filled.gt_json) == 2, f"GT JSON wrong: {filled.gt_json}"
    assert not filled.meta.get("quarantined"), f"Sample quarantined: {filled.meta}"
    print(f"  Block 3 filler: '{filled.filled_text}'")

    # Test LLM client loads env
    from pipeline.data_augmentation.llm_client import LLMClient, DEFAULT_API_URL, DEFAULT_AUTH_TOKEN
    assert DEFAULT_API_URL, "LLM_API_URL not loaded"
    assert DEFAULT_AUTH_TOKEN, "LLM_AUTH_TOKEN not loaded"
    client = LLMClient()
    assert client.api_url == DEFAULT_API_URL
    print(f"  LLM client: URL={client.api_url[:40]}..., token={'set' if client.auth_token else 'empty'}")

    # Test JSON utils
    from pipeline.data_augmentation.json_utils import parse_json_loose, extract_json_block
    assert parse_json_loose('{"a": 1}') == {"a": 1}
    assert parse_json_loose('```json\n[1,2]\n```') == [1, 2]
    assert parse_json_loose('invalid', fallback="fb") == "fb"
    print("  JSON utils: OK")

    # Test prompt utils
    from pipeline.data_augmentation.prompt_utils import load_prompt, sha256_text
    prompt_dir = Path(__file__).resolve().parents[1].parent / "pipeline" / "data_augmentation" / "block2" / "prompts"
    prompt = load_prompt(prompt_dir / "semantic_review_prompt.txt")
    assert len(prompt) > 50, f"Prompt too short: {len(prompt)}"
    assert sha256_text("test") == sha256_text("test")
    print("  Prompt utils: OK")

    print("  MODULE TESTS: ALL PASSED\n")


def main():
    print("\n" + "=" * 60)
    print("DATA AUGMENTATION PIPELINE - END-TO-END TEST")
    print("=" * 60 + "\n")

    errors = []

    # Module tests first
    try:
        test_individual_modules()
    except Exception as e:
        errors.append(("Module Tests", e, traceback.format_exc()))
        print(f"  MODULE TESTS: FAILED - {e}\n")

    # Block 1
    block1_results = None
    try:
        block1_results = _run_block1()
    except Exception as e:
        errors.append(("Block 1", e, traceback.format_exc()))
        print(f"  BLOCK 1: FAILED - {e}\n")

    # Block 2
    block2_run_dir = None
    if block1_results:
        try:
            block2_run_dir = _run_block2(block1_results)
        except Exception as e:
            errors.append(("Block 2", e, traceback.format_exc()))
            print(f"  BLOCK 2: FAILED - {e}\n")

    # Block 3
    if block2_run_dir:
        try:
            _run_block3(block2_run_dir)
        except Exception as e:
            errors.append(("Block 3", e, traceback.format_exc()))
            print(f"  BLOCK 3: FAILED - {e}\n")

    # Summary
    print("=" * 60)
    if errors:
        print(f"RESULT: {len(errors)} FAILURE(S)")
        for name, err, tb in errors:
            print(f"\n--- {name} ---")
            print(tb)
        sys.exit(1)
    else:
        print("RESULT: ALL TESTS PASSED")
        sys.exit(0)


if __name__ == "__main__":
    main()
