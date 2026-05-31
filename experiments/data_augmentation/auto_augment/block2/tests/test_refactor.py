from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from auto_augment.block2.step_pipeline.contracts import (
    Block1Record,
    Block2Config,
    MissingKeyInference,
    ReplacementRecord,
    SemanticReviewOutput,
)
from auto_augment.block2.step_pipeline.step03_ner import (
    _slice_template_window,
    apply_missing_gt_inferences,
)
from auto_augment.block2.step_pipeline.step03_structured_extras import (
    infer_structured_extra_placeholders,
)
from auto_augment.block2.step_pipeline.step04_semantic_review import (
    apply_semantic_review,
)
from auto_augment.block2.step_pipeline.step05_placeholder_map import build_placeholder_map
from auto_augment.block2.step_pipeline.step06_metrics import (
    evaluate_document_result,
    load_manual_vehicle_baseline,
    normalize_eval_exclusions,
)
from auto_augment.block2.step_pipeline.step08_pipeline import process_corpus


class Block2RefactorTests(unittest.TestCase):
    def test_gt_renames_are_ignored(self) -> None:
        text = "{{sender}} {{organization_extra_1}}"
        review = SemanticReviewOutput(
            renames={"sender": "client_name", "organization_extra_1": "buyer_company"}
        )
        updated, renames, _, _ = apply_semantic_review(
            text,
            review,
            gt_keys=["sender"],
        )
        self.assertIn("{{sender}}", updated)
        self.assertIn("{{buyer_company}}", updated)
        self.assertNotIn("{{client_name}}", updated)
        self.assertEqual(renames, {"organization_extra_1": "buyer_company"})

    def test_gt_recall_uses_final_template(self) -> None:
        evaluation = evaluate_document_result(
            {
                "doc_id": "doc1",
                "corpus_name": "order",
                "gt": {"sender": "A", "date_expedition": "01/01/2026"},
                "template_v1": "{{sender}} {{date_expedition}}",
                "template_v4": "{{client_name}} {{date_expedition}}",
                "template_path": "",
                "step04_review": {"ignored_gt_mutations": []},
                "renames_applied": {},
                "step04_extra_records": [],
            },
            exclusions=normalize_eval_exclusions(),
            manual_vehicle_extra_baseline=None,
        )
        self.assertEqual(evaluation["gt_matched"], 1)
        self.assertIn("sender", evaluation["gt_missing_keys"])

    def test_gt_recall_excludes_null_valued_targets(self) -> None:
        evaluation = evaluate_document_result(
            {
                "doc_id": "doc1",
                "corpus_name": "vehicle",
                "gt": {
                    "nom_proprietaire": "Samira Chana",
                    "num_chassis": None,
                    "category": "Carte_grise",
                },
                "template_v1": "{{nom_proprietaire}}",
                "template_v4": "{{nom_proprietaire}}",
                "template_path": "",
                "step04_review": {"ignored_gt_mutations": []},
                "renames_applied": {},
                "step04_extra_records": [],
            },
            exclusions=normalize_eval_exclusions(),
            manual_vehicle_extra_baseline=None,
        )
        self.assertEqual(evaluation["gt_total"], 1)
        self.assertEqual(evaluation["gt_total_including_nullables"], 2)
        self.assertEqual(evaluation["gt_nullable_excluded_count"], 1)
        self.assertEqual(evaluation["gt_nullable_excluded_keys"], ["num_chassis"])
        self.assertEqual(evaluation["gt_recall_pct"], 100.0)

    def test_manual_vehicle_baseline_reads_real_templates(self) -> None:
        roots = load_manual_vehicle_baseline(Path.cwd())
        self.assertTrue(roots)
        self.assertIn("date", roots)

    def test_result_artifact_contains_evaluation(self) -> None:
        sample = Block1Record(
            doc_id="doc1",
            corpus_name="order",
            raw_path=Path("raw.md"),
            gt_path=Path("gt.json"),
            template_path=None,
            raw_text="Hello {{sender}}",
            gt={"sender": "ACME"},
            block1_template_text="Hello {{sender}}",
            manual_template_text="Hello {{sender}}",
            block1_unmatched_keys=[],
            block1_unmatched_reasons={},
            block1_validation={},
            source_record={},
        )
        config = Block2Config(
            corpora=["order"],
            no_llm=True,
            use_cloud_review=False,
            write_artifacts=True,
            verbose=False,
        )
        with TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            results, _ = process_corpus(
                [sample],
                config=config,
                client=None,
                prompt_files={
                    "step03_missing_gt": Path("missing.txt"),
                    "step03_local_extras": Path("extras.txt"),
                    "step04_semantic_review": Path("review.txt"),
                },
                run_dir=run_dir,
                manual_vehicle_baseline=None,
                exclusions=normalize_eval_exclusions(),
            )
            self.assertIn("evaluation", results[0])
            result_path = run_dir / "order" / "doc1" / "result.json"
            self.assertTrue(result_path.exists())
            payload = result_path.read_text(encoding="utf-8")
            self.assertIn('"evaluation"', payload)

    def test_semantic_review_does_not_expand_extras_by_default(self) -> None:
        text = "{{organization_extra_1}} / Dhs"
        review = SemanticReviewOutput(
            renames={"organization_extra_1": "client_company"},
            extra_placeholders=[
                {
                    "text": "Dhs",
                    "name": "currency",
                    "type": "other",
                    "confidence": 0.99,
                    "description": "Currency code",
                }
            ],
        )
        updated, renames, extra_records, _ = apply_semantic_review(
            text,
            review,
            gt_keys=["sender"],
        )
        self.assertEqual(updated, "{{client_company}} / Dhs")
        self.assertEqual(renames, {"organization_extra_1": "client_company"})
        self.assertEqual(extra_records, [])

    def test_slice_template_window_uses_chunk_offset(self) -> None:
        template_text = "".join(str(i % 10) for i in range(5000))
        start, end, chunk = _slice_template_window(
            template_text,
            chunk_start=2600,
            chunk_len=200,
            margin=150,
        )
        self.assertEqual(start, 2450)
        self.assertEqual(end, 2950)
        self.assertEqual(chunk, template_text[2450:2950])

    def test_structured_sweep_skips_currency_and_html_attribute_values(self) -> None:
        template = (
            '<th rowspan="3" colspan="2"></th>\n'
            "<td>OF 50159</td>\n"
            "<td>DHS</td>\n"
            "<td>contact@acme.ma</td>\n"
        )
        inferences, _ = infer_structured_extra_placeholders(
            template,
            gt_keys=["sender"],
        )
        texts = {item.text for item in inferences}
        self.assertIn("50159", texts)
        self.assertIn("contact@acme.ma", texts)
        self.assertNotIn("3", texts)
        self.assertNotIn("2", texts)
        self.assertNotIn("DHS", texts)

    def test_structured_sweep_is_pruned_on_invoice3(self) -> None:
        template = (
            Path.cwd()
            / "datasets"
            / "source"
            / "invoice"
            / "3.md"
        ).read_text(encoding="utf-8")
        inferences, _ = infer_structured_extra_placeholders(
            template,
            gt_keys=[
                "date",
                "recipient",
                "sender",
                "document_id",
                "total_ht",
                "total_tax",
                "total_ttc",
            ],
        )
        names = {item.name for item in inferences}
        self.assertLess(len(inferences), 20)
        self.assertFalse(any("currency" in name for name in names))
        self.assertFalse(any("item_quantity" in name for name in names))

    def test_missing_gt_date_inference_handles_glued_prefix(self) -> None:
        updated, records, still_missing = apply_missing_gt_inferences(
            "Casablanca,le03/01/2025\n{{sender}}",
            [
                MissingKeyInference(
                    key="date",
                    proposed_text="03/01/2025",
                    confidence=0.91,
                    provider="test",
                )
            ],
        )
        self.assertEqual(updated, "Casablanca,le{{date}}\n{{sender}}")
        self.assertEqual(still_missing, [])
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].matched_text, "03/01/2025")
        self.assertEqual(records[0].strategy, "semantic_missing_gt")

    def test_placeholder_map_contains_additive_generation_fields(self) -> None:
        sample = Block1Record(
            doc_id="doc1",
            corpus_name="order",
            raw_path=Path("raw.md"),
            gt_path=Path("gt.json"),
            template_path=None,
            raw_text="Hello",
            gt={"sender": "ACME"},
            block1_template_text="{{sender}} {{code_extra_1}}",
            manual_template_text="{{sender}}",
            block1_unmatched_keys=[],
            block1_unmatched_reasons={},
            block1_validation={},
            source_record={},
        )
        gt_record = ReplacementRecord(
            key="sender",
            placeholder="{{sender}}",
            canonical_value="ACME",
            matched_text="ACME",
            strategy="block1_input",
            confidence=1.0,
            positions=[(0, 8)],
            source_step="block1_input",
        )
        extra_record = ReplacementRecord(
            key="code_extra_1",
            placeholder="{{code_extra_1}}",
            canonical_value="50159",
            matched_text="50159",
            strategy="structured_extra",
            confidence=0.86,
            positions=[(9, 23)],
            source_step="step03_structured",
        )
        placeholder_map = build_placeholder_map(
            sample,
            gt_records=[gt_record],
            extra_records=[extra_record],
            extra_detail_hints=[
                {
                    "name": "code_extra_1",
                    "type": "code",
                    "description": "Manufacturing order id",
                    "source": "step03_structured",
                    "generation_policy": "generate",
                    "variability_class": "single_occurrence_variable",
                    "utility_score": 0.86,
                    "keep_static": False,
                    "risk_flags": [],
                }
            ],
            missing_gt_keys=[],
            renames_applied={},
            global_rules=[],
        )
        detail = placeholder_map["non_gt_keys"]["code_extra_1"]
        self.assertEqual(detail["generation_policy"], "generate")
        self.assertEqual(detail["variability_class"], "single_occurrence_variable")
        self.assertEqual(detail["utility_score"], 0.86)
        self.assertIn("keep_static", detail)
        self.assertIn("risk_flags", detail)


if __name__ == "__main__":
    unittest.main()
