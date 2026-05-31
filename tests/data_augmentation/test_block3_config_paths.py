from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments.data_augmentation.run_ws2_experiments import _build_block3_config
from pipeline.data_augmentation.block1.contracts import SamplePaths
from pipeline.data_augmentation.block1.pipeline import dump_json, process_corpus
from pipeline.data_augmentation.block2.__main__ import load_block1_records
from pipeline.data_augmentation.block2.contracts import Block2Config
from pipeline.data_augmentation.block2.pipeline import run_block2
from pipeline.data_augmentation.block3 import filler as block3_filler
from pipeline.data_augmentation.block3.__main__ import (
    build_config_from_args,
    build_parser,
)
from pipeline.data_augmentation.block3.contracts import (
    Block3Config,
    FactorySpec,
    GenerationTier,
    PlaceholderEntry,
    SkeletonRecord,
)
from pipeline.data_augmentation.block3.pipeline import run_block3


FIXTURES = Path(__file__).parent / "fixtures"


def _build_block2_run(tmp_path: Path) -> Path:
    sample = SamplePaths(
        doc_id="doc_001",
        raw_path=FIXTURES / "raw" / "doc_001.md",
        gt_path=FIXTURES / "gt" / "doc_001.json",
        template_path=FIXTURES / "templates" / "doc_001.md",
        corpus_name="test",
    )
    block1_dir = tmp_path / "block1"
    results, summary = process_corpus([sample], output_dir=block1_dir)
    dump_json(
        block1_dir / "block1_results.json",
        {"corpus": "test", "results": results, "summary": summary},
    )
    records_by_corpus = load_block1_records(block1_dir / "block1_results.json")
    block2 = run_block2(
        Block2Config(
            corpora=("test",),
            no_llm=True,
            use_cloud_review=False,
            use_structured_extra_sweep=True,
            output_dir=str(tmp_path / "block2"),
        ),
        records_by_corpus,
    )
    return Path(block2["run_dir"])


def test_ws2_runner_preserves_block3_defaults_when_variant_omits_flags() -> None:
    defaults = Block3Config()
    config = _build_block3_config(
        {},
        corpora=("test",),
        block2_run_dir=Path("block2"),
        output_dir=Path("block3"),
    )

    assert config.render_surface_forms is defaults.render_surface_forms
    assert config.per_occurrence_variation is defaults.per_occurrence_variation
    assert config.llm_max_workers == defaults.llm_max_workers
    assert config.apply_layout_perturbation is defaults.apply_layout_perturbation
    assert config.field_aware_ocr_noise is defaults.field_aware_ocr_noise
    assert config.batch_bow_calls is defaults.batch_bow_calls


def test_block3_cli_preserves_defaults_and_supports_explicit_toggles(
    tmp_path: Path,
) -> None:
    defaults = Block3Config()
    parser = build_parser()

    config = build_config_from_args(
        parser.parse_args(["--block2-run-dir", str(tmp_path)])
    )
    assert config.render_surface_forms is defaults.render_surface_forms
    assert config.per_occurrence_variation is defaults.per_occurrence_variation
    assert config.apply_layout_perturbation is defaults.apply_layout_perturbation
    assert config.field_aware_ocr_noise is defaults.field_aware_ocr_noise
    assert config.batch_bow_calls is defaults.batch_bow_calls

    toggled = build_config_from_args(
        parser.parse_args(
            [
                "--block2-run-dir",
                str(tmp_path),
                "--no-render-surface-forms",
                "--no-per-occurrence-variation",
                "--apply-layout-perturbation",
                "--field-aware-ocr-noise",
                "--batch-bow-calls",
            ]
        )
    )
    assert toggled.render_surface_forms is False
    assert toggled.per_occurrence_variation is False
    assert toggled.apply_layout_perturbation is True
    assert toggled.field_aware_ocr_noise is True
    assert toggled.batch_bow_calls is True


def test_block3_manifest_records_extended_runtime_config(tmp_path: Path) -> None:
    block2_run_dir = _build_block2_run(tmp_path)
    result = run_block3(
        Block3Config(
            corpora=("test",),
            block2_run_dir=str(block2_run_dir),
            samples_per_skeleton=1,
            no_llm=True,
            cache_enabled=False,
            render_surface_forms=True,
            per_occurrence_variation=True,
            apply_layout_perturbation=True,
            field_aware_ocr_noise=True,
            batch_bow_calls=True,
            llm_max_workers=3,
            output_dir=str(tmp_path / "block3"),
        )
    )

    manifest = json.loads(
        (Path(result["run_dir"]) / "run_manifest.json").read_text(encoding="utf-8")
    )
    config = manifest["config"]

    assert config["cache_enabled"] is False
    assert config["render_surface_forms"] is True
    assert config["per_occurrence_variation"] is True
    assert config["llm_max_workers"] == 3
    assert config["apply_layout_perturbation"] is True
    assert config["field_aware_ocr_noise"] is True
    assert config["batch_bow_calls"] is True


def test_fill_template_applies_field_aware_noise_to_rendered_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entry = PlaceholderEntry(
        name="invoice_date",
        source="gt",
        value_type="date",
        description="Invoice date",
        consistent=True,
        confidence=1.0,
        occurrences=1,
        is_gt=True,
    )
    skeleton = SkeletonRecord(
        doc_id="doc-1",
        corpus_name="test",
        skeleton_source="block2",
        template_text="Date: {{invoice_date}}",
        placeholder_map={},
        gt_placeholders={"invoice_date": entry},
    )
    factories = {
        "invoice_date": FactorySpec(
            placeholder_name="invoice_date",
            tier=GenerationTier.HARDCODED,
            value_type="date",
            values=["2025-01-03"],
        )
    }

    def fake_render_value(
        _entry: PlaceholderEntry | None,
        _value: object,
        *,
        rng: object,
        render_surface_forms: bool,
    ) -> str:
        assert render_surface_forms is True
        return "03/01/2025"

    def fake_field_aware_noise(
        text: str,
        _entry: PlaceholderEntry | None,
        *,
        rng: object,
        rate: float = 0.12,
    ) -> str:
        assert text == "03/01/2025"
        return "O3-Ol-2O25"

    monkeypatch.setattr(block3_filler, "_render_value", fake_render_value)
    monkeypatch.setattr(
        block3_filler,
        "apply_field_aware_ocr_noise_to_value",
        fake_field_aware_noise,
    )

    filled = block3_filler.fill_template(
        skeleton,
        factories,
        sample_id=0,
        render_surface_forms=True,
        field_aware_ocr_noise=True,
    )

    assert filled.filled_text == "Date: O3-Ol-2O25"
    assert filled.gt_json == {"invoice_date": "2025-01-03"}
    assert filled.meta["field_aware_ocr_noise"] is True
