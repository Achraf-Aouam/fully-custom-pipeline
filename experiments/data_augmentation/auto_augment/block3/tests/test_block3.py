"""Block 3 unit tests — triage, factories, sandbox, filler, and E2E."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict

from auto_augment.block3.step_pipeline.contracts import (
    Block3Config,
    FactorySpec,
    GenerationTier,
    PlaceholderEntry,
    SandboxPolicy,
    SkeletonRecord,
)
from auto_augment.block3.step_pipeline.step01_io import load_block1_skeletons
from auto_augment.block3.step_pipeline.step02_triage import (
    classify_placeholder,
    triage_skeleton,
)
from auto_augment.block3.step_pipeline.step03_hardcoded_factories import (
    build_hardcoded_factory,
)
from auto_augment.block3.step_pipeline.step05_code_gen import (
    SandboxError,
    execute_in_sandbox,
    validate_sandbox_output,
)
from auto_augment.block3.step_pipeline.step06_factory_cache import (
    CacheContext,
    FactoryCache,
)
from auto_augment.block3.step_pipeline.step07_filler import (
    fill_template,
    fill_template_batch,
)
from auto_augment.block3.step_pipeline.step08_pipeline import (
    process_corpus,
    process_skeleton,
)


# ═══════════════════════════════════════════════════════════════════════════
#  Helpers
# ═══════════════════════════════════════════════════════════════════════════


def _make_entry(
    name: str,
    value_type: str = "other",
    rules: list[str] | None = None,
    canonical_value: str | None = None,
    is_gt: bool = False,
    description: str = "",
    consistent: bool = False,
) -> PlaceholderEntry:
    return PlaceholderEntry(
        name=name,
        source="test",
        value_type=value_type,
        description=description or f"Test placeholder {name}",
        consistent=consistent,
        confidence=0.9,
        occurrences=1,
        canonical_value=canonical_value,
        rules=rules or [],
        is_gt=is_gt,
    )


def _make_skeleton(
    template: str,
    gt_entries: dict[str, PlaceholderEntry] | None = None,
    non_gt_entries: dict[str, PlaceholderEntry] | None = None,
) -> SkeletonRecord:
    return SkeletonRecord(
        doc_id="test_doc",
        corpus_name="test",
        skeleton_source="block2",
        template_text=template,
        placeholder_map={},
        gt_placeholders=gt_entries or {},
        non_gt_placeholders=non_gt_entries or {},
    )


def _write_block2_fixture_run(root: Path) -> Path:
    run_dir = root / "block2_fixture"
    doc_dir = run_dir / "order" / "doc1"
    doc_dir.mkdir(parents=True, exist_ok=True)
    (doc_dir / "template_v4.md").write_text(
        "Invoice from {{sender}}\n",
        encoding="utf-8",
    )
    (doc_dir / "placeholder_map.json").write_text(
        json.dumps(
            {
                "gt_keys": {
                    "sender": {
                        "name": "sender",
                        "source": "gt",
                        "type": "organization",
                        "description": "Sender organization",
                        "consistent": True,
                        "confidence": 1.0,
                        "occurrences": 1,
                        "canonical_value": "ALUMINIUM DU MAROC",
                        "surface_examples": ["ALUMINIUM DU MAROC"],
                        "nullable": False,
                        "rules": [],
                        "provenance": {},
                    }
                },
                "non_gt_keys": {},
                "missing_target_keys": {},
                "rules": [],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return run_dir


# ═══════════════════════════════════════════════════════════════════════════
#  Triage tests
# ═══════════════════════════════════════════════════════════════════════════


class TestTriage(unittest.TestCase):
    def test_date_type_classified_as_hardcoded(self):
        entry = _make_entry("invoice_date", value_type="date")
        self.assertEqual(classify_placeholder(entry), GenerationTier.HARDCODED)

    def test_phone_type_classified_as_hardcoded(self):
        entry = _make_entry("company_phone", value_type="phone")
        self.assertEqual(classify_placeholder(entry), GenerationTier.HARDCODED)

    def test_numeric_type_classified_as_hardcoded(self):
        entry = _make_entry("item_quantity", value_type="numeric")
        self.assertEqual(classify_placeholder(entry), GenerationTier.HARDCODED)

    def test_organization_classified_as_bow(self):
        entry = _make_entry("client_company", value_type="organization")
        self.assertEqual(classify_placeholder(entry), GenerationTier.BAG_OF_WORDS)

    def test_free_text_classified_as_bow(self):
        entry = _make_entry("project_name", value_type="free_text")
        self.assertEqual(classify_placeholder(entry), GenerationTier.BAG_OF_WORDS)

    def test_rules_with_constraints_classified_as_codegen(self):
        entry = _make_entry(
            "order_date",
            value_type="date",
            rules=["must be before delivery_date"],
        )
        self.assertEqual(classify_placeholder(entry), GenerationTier.CODE_GEN)

    def test_code_name_pattern_classified_as_hardcoded(self):
        entry = _make_entry("sender_tax_id", value_type="code")
        self.assertEqual(classify_placeholder(entry), GenerationTier.HARDCODED)

    def test_identifier_family_wins_over_numeric_name_substrings(self):
        entry = _make_entry("registration_number_rc", value_type="other")
        self.assertEqual(classify_placeholder(entry), GenerationTier.HARDCODED)

    def test_amount_literal_classified_as_passthrough(self):
        entry = _make_entry(
            "total_amount_literal",
            value_type="free_text",
            canonical_value="Cent quatre vingt quatorze dhs et 40 Cts.",
        )
        self.assertEqual(classify_placeholder(entry), GenerationTier.PASSTHROUGH)

    def test_monetary_amount_classified_as_hardcoded(self):
        entry = _make_entry("total_ht", value_type="monetary_amount")
        self.assertEqual(classify_placeholder(entry), GenerationTier.HARDCODED)

    def test_global_rules_promote_linked_placeholders_to_codegen(self):
        skeleton = _make_skeleton(
            "{{item_quantity}} x {{unit_price}} = {{total_ht}} / {{total_tax}} / {{total_ttc}}",
            gt_entries={
                "total_ht": _make_entry("total_ht", value_type="monetary_amount", is_gt=True),
                "total_tax": _make_entry("total_tax", value_type="monetary_amount", is_gt=True),
                "total_ttc": _make_entry("total_ttc", value_type="monetary_amount", is_gt=True),
            },
            non_gt_entries={
                "item_quantity": _make_entry("item_quantity", value_type="numeric"),
                "unit_price": _make_entry("unit_price", value_type="numeric"),
            },
        )
        skeleton.global_rules = [
            "item_quantity multiplied by unit_price must equal total_ht",
            "total_ht plus total_tax must equal total_ttc",
        ]

        assignments = triage_skeleton(skeleton)

        self.assertEqual(assignments["item_quantity"], GenerationTier.CODE_GEN)
        self.assertEqual(assignments["unit_price"], GenerationTier.CODE_GEN)
        self.assertEqual(assignments["total_ht"], GenerationTier.CODE_GEN)
        self.assertEqual(assignments["total_tax"], GenerationTier.CODE_GEN)
        self.assertEqual(assignments["total_ttc"], GenerationTier.CODE_GEN)


# ═══════════════════════════════════════════════════════════════════════════
#  Hardcoded factory tests
# ═══════════════════════════════════════════════════════════════════════════


class TestHardcodedFactories(unittest.TestCase):
    def test_date_factory_produces_valid_dates(self):
        entry = _make_entry("exp_date", value_type="date")
        factory = build_hardcoded_factory(entry, n_values=20)
        self.assertIsNotNone(factory)
        self.assertEqual(factory.tier, GenerationTier.HARDCODED)
        self.assertGreater(len(factory.values), 0)
        # Check format dd/mm/yyyy
        for val in factory.values[:5]:
            self.assertRegex(val, r"^\d{2}/\d{2}/\d{4}$")

    def test_phone_factory_produces_moroccan_phones(self):
        entry = _make_entry("contact_phone", value_type="phone")
        factory = build_hardcoded_factory(entry, n_values=20)
        self.assertIsNotNone(factory)
        for val in factory.values[:5]:
            # Should start with 05, 06, or 07
            self.assertTrue(
                val.startswith("05") or val.startswith("06") or val.startswith("07"),
                f"Phone {val} does not start with valid prefix",
            )

    def test_numeric_factory_with_canonical(self):
        entry = _make_entry(
            "item_quantity",
            value_type="numeric",
            canonical_value="200",
        )
        factory = build_hardcoded_factory(entry, n_values=20)
        self.assertIsNotNone(factory)
        for val in factory.values[:5]:
            self.assertTrue(val.isdigit(), f"Value '{val}' is not purely numeric")

    def test_code_factory_preserves_pattern(self):
        entry = _make_entry(
            "product_ref",
            value_type="code",
            canonical_value="KCL109",
        )
        factory = build_hardcoded_factory(entry, n_values=20)
        self.assertIsNotNone(factory)
        # Values should be 6 characters like the canonical
        for val in factory.values[:5]:
            self.assertEqual(
                len(val), 6, f"Code '{val}' length differs from canonical"
            )

    def test_email_factory(self):
        entry = _make_entry("contact_email", value_type="email")
        factory = build_hardcoded_factory(entry, n_values=10)
        self.assertIsNotNone(factory)
        for val in factory.values[:5]:
            self.assertIn("@", val)

    def test_address_factory(self):
        entry = _make_entry("delivery_address", value_type="address")
        factory = build_hardcoded_factory(entry, n_values=10)
        self.assertIsNotNone(factory)
        self.assertGreater(len(factory.values), 0)

    def test_tax_rate_uses_percentage_factory(self):
        entry = _make_entry("tax_rate", value_type="numeric", canonical_value="20")
        factory = build_hardcoded_factory(entry, n_values=10)
        self.assertIsNotNone(factory)
        self.assertTrue(all("." not in str(val) for val in factory.values))
        self.assertTrue(all(str(val).isdigit() for val in factory.values))

    def test_amount_literal_factory_passthrough(self):
        entry = _make_entry(
            "total_amount_literal",
            value_type="free_text",
            canonical_value="Cent quatre vingt quatorze dhs et 40 Cts.",
            description="Amount in words",
        )
        factory = build_hardcoded_factory(entry, n_values=10)
        self.assertIsNotNone(factory)
        self.assertEqual(factory.tier, GenerationTier.PASSTHROUGH)
        self.assertEqual(factory.values, ["Cent quatre vingt quatorze dhs et 40 Cts."])


# ═══════════════════════════════════════════════════════════════════════════
#  Sandbox tests
# ═══════════════════════════════════════════════════════════════════════════


class TestSandbox(unittest.TestCase):
    def test_simple_code_executes(self):
        code = "def generate():\n    return {'x': '42'}"
        result = execute_in_sandbox(code, timeout_s=3)
        self.assertEqual(result, {"x": "42"})

    def test_allowed_imports_work(self):
        code = (
            "def generate():\n"
            "    import random\n"
            "    return str(random.randint(1, 100))\n"
        )
        result = execute_in_sandbox(code, timeout_s=3)
        self.assertIsInstance(result, str)

    def test_dangerous_import_blocked(self):
        code = "def generate():\n    import os\n    return os.getcwd()"
        with self.assertRaises(SandboxError):
            execute_in_sandbox(code, timeout_s=3)

    def test_open_blocked(self):
        code = "def generate():\n    return open('/etc/passwd').read()"
        with self.assertRaises(SandboxError):
            execute_in_sandbox(code, timeout_s=3)

    def test_no_generate_function_fails(self):
        code = "x = 42"
        with self.assertRaises(SandboxError):
            execute_in_sandbox(code, timeout_s=3)

    def test_timeout_enforced(self):
        code = (
            "def generate():\n"
            "    import time\n"
            "    time.sleep(10)\n"
            "    return 'done'\n"
        )
        # time is not in allowed imports, but even if it were, timeout should catch it
        with self.assertRaises(SandboxError):
            execute_in_sandbox(code, timeout_s=1)

    def test_validate_output_dict(self):
        self.assertTrue(
            validate_sandbox_output(
                {"a": "1", "b": "2"},
                expected_keys=["a", "b"],
            )
        )

    def test_validate_output_missing_key(self):
        self.assertFalse(
            validate_sandbox_output(
                {"a": "1"},
                expected_keys=["a", "b"],
            )
        )

    def test_mostly_open_allows_stdlib_imports(self):
        code = (
            "def generate():\n"
            "    import statistics\n"
            "    return {'avg': str(int(statistics.mean([1, 2, 3])))}\n"
        )
        result = execute_in_sandbox(
            code,
            timeout_s=3,
            sandbox_policy=SandboxPolicy.MOSTLY_OPEN.value,
        )
        self.assertEqual(result, {"avg": "2"})

    def test_mostly_open_still_blocks_network_modules(self):
        code = "def generate():\n    import requests\n    return {'x': '1'}"
        with self.assertRaises(SandboxError):
            execute_in_sandbox(
                code,
                timeout_s=3,
                sandbox_policy=SandboxPolicy.MOSTLY_OPEN.value,
            )


# ═══════════════════════════════════════════════════════════════════════════
#  Filler tests
# ═══════════════════════════════════════════════════════════════════════════


class TestFiller(unittest.TestCase):
    def test_basic_fill(self):
        template = "Hello {{name}}, your order {{order_id}} is ready."
        skeleton = _make_skeleton(
            template,
            gt_entries={
                "name": _make_entry("name", is_gt=True, canonical_value="Ali"),
                "order_id": _make_entry("order_id", is_gt=True, canonical_value="123"),
            },
        )
        factories = {
            "name": FactorySpec(
                placeholder_name="name",
                tier=GenerationTier.HARDCODED,
                value_type="person_name",
                values=["Mohamed", "Fatima", "Ahmed"],
            ),
            "order_id": FactorySpec(
                placeholder_name="order_id",
                tier=GenerationTier.HARDCODED,
                value_type="code",
                values=["001", "002", "003"],
            ),
        }
        sample = fill_template(skeleton, factories, sample_id=0)
        self.assertNotIn("{{", sample.filled_text)
        self.assertIn("name", sample.gt_json)
        self.assertIn("order_id", sample.gt_json)

    def test_gt_only_in_gt_json(self):
        template = "{{gt_key}} and {{extra_key}}"
        skeleton = _make_skeleton(
            template,
            gt_entries={"gt_key": _make_entry("gt_key", is_gt=True, canonical_value="A")},
            non_gt_entries={"extra_key": _make_entry("extra_key", canonical_value="B")},
        )
        factories = {
            "gt_key": FactorySpec(
                placeholder_name="gt_key",
                tier=GenerationTier.HARDCODED,
                value_type="other",
                values=["val1"],
            ),
            "extra_key": FactorySpec(
                placeholder_name="extra_key",
                tier=GenerationTier.HARDCODED,
                value_type="other",
                values=["val2"],
            ),
        }
        sample = fill_template(skeleton, factories)
        # GT key should be in gt_json
        self.assertIn("gt_key", sample.gt_json)
        # Non-GT key should NOT be in gt_json
        self.assertNotIn("extra_key", sample.gt_json)
        # But should be in non_gt_values
        self.assertIn("extra_key", sample.non_gt_values)

    def test_missing_target_keys_are_null(self):
        template = "{{present_key}}"
        skeleton = _make_skeleton(
            template,
            gt_entries={"present_key": _make_entry("present_key", is_gt=True, canonical_value="X")},
        )
        skeleton.missing_target_keys = {"absent_key": {"nullable": True}}
        factories = {
            "present_key": FactorySpec(
                placeholder_name="present_key",
                tier=GenerationTier.HARDCODED,
                value_type="other",
                values=["Y"],
            ),
        }
        sample = fill_template(skeleton, factories)
        self.assertIn("absent_key", sample.gt_json)
        self.assertIsNone(sample.gt_json["absent_key"])

    def test_batch_generates_multiple_samples(self):
        template = "{{key}}"
        skeleton = _make_skeleton(
            template,
            gt_entries={"key": _make_entry("key", is_gt=True, canonical_value="V")},
        )
        factories = {
            "key": FactorySpec(
                placeholder_name="key",
                tier=GenerationTier.HARDCODED,
                value_type="other",
                values=["a", "b", "c", "d", "e"],
            ),
        }
        samples = fill_template_batch(skeleton, factories, n_samples=5)
        self.assertEqual(len(samples), 5)
        # Check that different samples have different ids
        ids = [s.sample_id for s in samples]
        self.assertEqual(ids, [0, 1, 2, 3, 4])

    def test_consistent_placeholder_same_value(self):
        template = "{{company}} is great. Contact {{company}} today."
        skeleton = _make_skeleton(
            template,
            gt_entries={
                "company": _make_entry(
                    "company", is_gt=True, canonical_value="ACME",
                    consistent=True,
                ),
            },
        )
        factories = {
            "company": FactorySpec(
                placeholder_name="company",
                tier=GenerationTier.HARDCODED,
                value_type="organization",
                values=["ATLAS SA"],
            ),
        }
        sample = fill_template(skeleton, factories)
        # Both occurrences should have the same value
        parts = sample.filled_text.split("ATLAS SA")
        self.assertEqual(
            len(parts), 3,
            "Consistent placeholder should be replaced in both locations",
        )

    def test_single_placeholder_codegen_dict_is_unwrapped(self):
        template = "Quantity: {{item_quantity}}"
        skeleton = _make_skeleton(
            template,
            non_gt_entries={
                "item_quantity": _make_entry("item_quantity", value_type="numeric"),
            },
        )
        factories = {
            "item_quantity_group": FactorySpec(
                placeholder_name="item_quantity",
                tier=GenerationTier.CODE_GEN,
                value_type="numeric",
                values=[{"item_quantity": "609"}],
                linked_placeholders=["item_quantity"],
                linked_group_name="item_quantity_group",
            )
        }

        sample = fill_template(skeleton, factories)

        self.assertIn("Quantity: 609", sample.filled_text)
        self.assertNotIn("{'item_quantity'", sample.filled_text)

    def test_linked_codegen_group_populates_all_members(self):
        template = "{{item_quantity}} * {{unit_price}} = {{total_ht}} and {{total_tax}} => {{total_ttc}}"
        skeleton = _make_skeleton(
            template,
            gt_entries={
                "total_ht": _make_entry("total_ht", is_gt=True, value_type="monetary_amount"),
                "total_tax": _make_entry("total_tax", is_gt=True, value_type="monetary_amount"),
                "total_ttc": _make_entry("total_ttc", is_gt=True, value_type="monetary_amount"),
            },
            non_gt_entries={
                "item_quantity": _make_entry("item_quantity", value_type="numeric"),
                "unit_price": _make_entry("unit_price", value_type="numeric"),
            },
        )
        factories = {
            "invoice_amounts": FactorySpec(
                placeholder_name="item_quantity",
                tier=GenerationTier.CODE_GEN,
                value_type="numeric",
                values=[
                    {
                        "item_quantity": "2",
                        "unit_price": "10.00",
                        "total_ht": "20.00",
                        "total_tax": "4.00",
                        "total_ttc": "24.00",
                    }
                ],
                linked_placeholders=[
                    "item_quantity",
                    "unit_price",
                    "total_ht",
                    "total_tax",
                    "total_ttc",
                ],
                linked_group_name="invoice_amounts",
            )
        }

        sample = fill_template(skeleton, factories)

        self.assertIn("2 * 10.00 = 20.00", sample.filled_text)
        self.assertEqual(sample.gt_json["total_ht"], "20.00")
        self.assertEqual(sample.gt_json["total_tax"], "4.00")
        self.assertEqual(sample.gt_json["total_ttc"], "24.00")


class TestBlock1Loading(unittest.TestCase):
    def _write_block1_results(self, tmpdir: str, payload: Any) -> Path:
        root = Path(tmpdir)
        run_dir = (
            root
            / "auto_augment"
            / "block1"
            / "artifacts"
            / "runs"
            / "block1_20260331T000000Z"
        )
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "block1_results.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return root

    def test_load_block1_skeletons_accepts_legacy_list_payload(self):
        payload = [
            {
                "corpus_name": "order",
                "doc_id": "doc1",
                "template_text": "Hello {{sender}}",
                "gt": {"sender": "ALUMINIUM DU MAROC"},
            }
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            root = self._write_block1_results(tmpdir, payload)
            loaded = load_block1_skeletons(root, corpora=("order",), max_docs_per_corpus=1)

        self.assertIn("order", loaded)
        self.assertEqual(len(loaded["order"]), 1)

    def test_load_block1_skeletons_accepts_results_dict_payload(self):
        payload = {
            "results": [
                {
                    "corpus_name": "order",
                    "doc_id": "doc1",
                    "template_text": "Hello {{sender}}",
                    "gt": {"sender": "ALUMINIUM DU MAROC"},
                }
            ]
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            root = self._write_block1_results(tmpdir, payload)
            loaded = load_block1_skeletons(root, corpora=("order",), max_docs_per_corpus=1)

        self.assertIn("order", loaded)
        self.assertEqual(loaded["order"][0].doc_id, "doc1")


class TestFactoryCache(unittest.TestCase):
    def test_cache_isolates_by_model_no_llm_and_prompt_version(self):
        factory = FactorySpec(
            placeholder_name="client_company",
            tier=GenerationTier.BAG_OF_WORDS,
            value_type="organization",
            values=["Atlas SARL"],
            provenance={"source": "llm_bag_of_words"},
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = FactoryCache(Path(tmpdir))
            ctx_gpt = CacheContext(
                requested_model="lightning-ai/gpt-oss-20b",
                no_llm=False,
                generation_tier=GenerationTier.BAG_OF_WORDS.value,
                group_signature="client_company",
                prompt_version="prompt_a",
                sandbox_policy="mostly_open",
            )
            ctx_flash = CacheContext(
                requested_model="google/gemini-3-flash-preview",
                no_llm=False,
                generation_tier=GenerationTier.BAG_OF_WORDS.value,
                group_signature="client_company",
                prompt_version="prompt_a",
                sandbox_policy="mostly_open",
            )
            ctx_no_llm = CacheContext(
                requested_model="no_llm",
                no_llm=True,
                generation_tier=GenerationTier.BAG_OF_WORDS.value,
                group_signature="client_company",
                prompt_version="prompt_a",
                sandbox_policy="mostly_open",
            )
            ctx_prompt_b = CacheContext(
                requested_model="lightning-ai/gpt-oss-20b",
                no_llm=False,
                generation_tier=GenerationTier.BAG_OF_WORDS.value,
                group_signature="client_company",
                prompt_version="prompt_b",
                sandbox_policy="mostly_open",
            )

            cache.put(
                factory,
                value_type="organization",
                rules=[],
                description="Client company",
                context=ctx_gpt,
            )

            self.assertIsNotNone(
                cache.get(
                    "client_company",
                    "organization",
                    [],
                    "Client company",
                    ctx_gpt,
                )
            )
            self.assertIsNone(
                cache.get(
                    "client_company",
                    "organization",
                    [],
                    "Client company",
                    ctx_flash,
                )
            )
            self.assertIsNone(
                cache.get(
                    "client_company",
                    "organization",
                    [],
                    "Client company",
                    ctx_no_llm,
                )
            )
            self.assertIsNone(
                cache.get(
                    "client_company",
                    "organization",
                    [],
                    "Client company",
                    ctx_prompt_b,
                )
            )

    def test_cache_hit_marks_provenance(self):
        factory = FactorySpec(
            placeholder_name="client_company",
            tier=GenerationTier.BAG_OF_WORDS,
            value_type="organization",
            values=["Atlas SARL"],
            provenance={"source": "llm_bag_of_words"},
        )
        context = CacheContext(
            requested_model="lightning-ai/gpt-oss-20b",
            no_llm=False,
            generation_tier=GenerationTier.BAG_OF_WORDS.value,
            group_signature="client_company",
            prompt_version="prompt_a",
            sandbox_policy="mostly_open",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = FactoryCache(Path(tmpdir))
            cache.put(
                factory,
                value_type="organization",
                rules=[],
                description="Client company",
                context=context,
            )
            cached = cache.get(
                "client_company",
                "organization",
                [],
                "Client company",
                context,
            )

        self.assertIsNotNone(cached)
        self.assertEqual(cached.provenance["source"], "cache")
        self.assertEqual(cached.provenance["cache"]["status"], "hit")


# ═══════════════════════════════════════════════════════════════════════════
#  E2E test (no LLM)
# ═══════════════════════════════════════════════════════════════════════════


class TestE2ENoLLM(unittest.TestCase):
    def test_e2e_pipeline_no_llm(self):
        """Run a minimal E2E pipeline with no LLM calls."""
        from auto_augment.block3.step_pipeline.step02_triage import triage_skeleton
        from auto_augment.block3.step_pipeline.step03_hardcoded_factories import (
            build_hardcoded_factory,
        )

        template = (
            "Invoice from {{sender}}\n"
            "Date: {{date_expedition}}\n"
            "Client: {{client_company}}\n"
            "Total: {{total_ht}} DH\n"
            "Phone: {{contact_phone}}\n"
        )
        skeleton = _make_skeleton(
            template,
            gt_entries={
                "sender": _make_entry(
                    "sender", value_type="organization", is_gt=True,
                    canonical_value="ALUMINIUM DU MAROC",
                ),
                "date_expedition": _make_entry(
                    "date_expedition", value_type="date", is_gt=True,
                    canonical_value="30/10/2025",
                ),
            },
            non_gt_entries={
                "client_company": _make_entry(
                    "client_company", value_type="organization",
                    canonical_value="SOCOTEC",
                ),
                "total_ht": _make_entry(
                    "total_ht", value_type="monetary_amount",
                    canonical_value="5944.05",
                ),
                "contact_phone": _make_entry(
                    "contact_phone", value_type="phone",
                    canonical_value="05 39 32 99 50",
                ),
            },
        )

        # Triage
        tiers = triage_skeleton(skeleton)
        self.assertIn("date_expedition", tiers)
        self.assertEqual(tiers["date_expedition"], GenerationTier.HARDCODED)
        self.assertEqual(tiers["contact_phone"], GenerationTier.HARDCODED)

        # Build factories
        factories = {}
        for name, entry in skeleton.all_placeholders.items():
            factory = build_hardcoded_factory(entry)
            if factory:
                factories[name] = factory

        # Should have factories for all hardcoded-eligible placeholders
        self.assertIn("date_expedition", factories)
        self.assertIn("total_ht", factories)
        self.assertIn("contact_phone", factories)

        # Fill
        samples = fill_template_batch(skeleton, factories, n_samples=3)
        self.assertEqual(len(samples), 3)

        for sample in samples:
            # No unfilled placeholders
            self.assertNotIn("{{", sample.filled_text)
            # GT keys in output
            self.assertIn("sender", sample.gt_json)
            self.assertIn("date_expedition", sample.gt_json)
            # Non-GT not in GT JSON
            self.assertNotIn("client_company", sample.gt_json)
            self.assertNotIn("total_ht", sample.gt_json)


class TestPipelineHardening(unittest.TestCase):
    def test_process_skeleton_repairs_known_placeholder_residue(self):
        skeleton = _make_skeleton(
            "Owner: {{nom_proprietaire}}ire}}",
            gt_entries={
                "nom_proprietaire": _make_entry(
                    "nom_proprietaire",
                    value_type="person_name",
                    is_gt=True,
                    canonical_value="Samira Chana",
                )
            },
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = FactoryCache(Path(tmpdir) / "cache")
            result = process_skeleton(
                skeleton,
                config=Block3Config(
                    corpora=("test",),
                    samples_per_skeleton=1,
                    no_llm=True,
                    write_artifacts=False,
                    verbose=False,
                ),
                client=None,
                prompt_files={},
                prompt_versions={},
                cache=cache,
                verbose=False,
            )

        self.assertTrue(result["prefill_sanitation"]["changed"])
        self.assertEqual(result["samples_quarantined_count"], 0)
        self.assertFalse(result["sample_records"][0]["quarantined"])

    def test_process_skeleton_quarantines_unrepaired_orphan_braces(self):
        skeleton = _make_skeleton(
            "Hello {{name}} }}",
            gt_entries={
                "name": _make_entry(
                    "name",
                    value_type="person_name",
                    is_gt=True,
                    canonical_value="Ali",
                )
            },
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = FactoryCache(Path(tmpdir) / "cache")
            result = process_skeleton(
                skeleton,
                config=Block3Config(
                    corpora=("test",),
                    samples_per_skeleton=1,
                    no_llm=True,
                    write_artifacts=False,
                    verbose=False,
                ),
                client=None,
                prompt_files={},
                prompt_versions={},
                cache=cache,
                verbose=False,
            )

        self.assertFalse(result["prefill_validation"]["valid"])
        self.assertEqual(result["samples_count"], 0)
        self.assertEqual(result["samples_quarantined_count"], 1)
        self.assertTrue(result["sample_records"][0]["quarantined"])
        self.assertEqual(
            result["sample_records"][0]["quarantine_reason"],
            "prefill_template_invalid",
        )

    def test_process_corpus_writes_all_sample_sidecars(self):
        skeleton = _make_skeleton(
            "Invoice {{document_id}} for {{sender}}",
            gt_entries={
                "sender": _make_entry(
                    "sender",
                    value_type="organization",
                    is_gt=True,
                    canonical_value="ACME",
                )
            },
            non_gt_entries={
                "document_id": _make_entry(
                    "document_id",
                    value_type="code",
                    canonical_value="INV-001",
                )
            },
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir) / "run"
            cache = FactoryCache(Path(tmpdir) / "cache")
            results = process_corpus(
                [skeleton],
                config=Block3Config(
                    corpora=("test",),
                    samples_per_skeleton=3,
                    no_llm=True,
                    write_artifacts=True,
                    verbose=False,
                ),
                client=None,
                prompt_files={},
                prompt_versions={},
                cache=cache,
                run_dir=run_dir,
            )

            doc_dir = run_dir / "test" / "test_doc_block2"
            self.assertTrue((doc_dir / "sample_0_filled.md").exists())
            self.assertTrue((doc_dir / "sample_1_filled.md").exists())
            self.assertTrue((doc_dir / "sample_2_filled.md").exists())
            self.assertTrue((doc_dir / "sample_0_gt.json").exists())
            self.assertTrue((doc_dir / "sample_1_gt.json").exists())
            self.assertTrue((doc_dir / "sample_2_gt.json").exists())
            self.assertTrue((doc_dir / "sample_0_meta.json").exists())
            self.assertEqual(results[0]["samples_count"], 3)


class TestCliEncodingRegression(unittest.TestCase):
    def test_verbose_cli_runs_under_cp1252(self):
        repo_root = Path(__file__).resolve().parents[3]
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "cp1252"

        with tempfile.TemporaryDirectory() as tmpdir:
            block2_run_dir = _write_block2_fixture_run(Path(tmpdir))
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "auto_augment.block3",
                    "--corpora",
                    "order",
                    "--block2-run-dir",
                    str(block2_run_dir),
                    "--max-docs-per-corpus",
                    "1",
                    "--samples-per-skeleton",
                    "1",
                    "--no-llm",
                    "--no-write-artifacts",
                ],
                cwd=repo_root,
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
            )

        combined_output = result.stdout + result.stderr
        self.assertEqual(
            result.returncode,
            0,
            msg=f"CLI failed under cp1252:\n{combined_output}",
        )
        self.assertNotIn("UnicodeEncodeError", combined_output)


if __name__ == "__main__":
    unittest.main()
