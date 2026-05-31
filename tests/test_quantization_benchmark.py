from __future__ import annotations

from pathlib import Path

from experiments.quantization_benchmark import (
    FieldEvaluation,
    RequestRecord,
    aggregate_status_counts,
    build_variant_delta,
    compare_variants,
    evaluate_expected_fields,
    lenient_text_match,
    strict_text_match,
    summarize_variant,
    values_match,
)


def make_record(
    *,
    corpus: str = "order",
    sample_id: int = 0,
    expected_output: dict | None = None,
    parsed_output: dict | None = None,
    strict_counts: dict | None = None,
    lenient_counts: dict | None = None,
    field_evaluations: dict[str, FieldEvaluation] | None = None,
    parsed_ok: bool = True,
    elapsed_s: float = 1.0,
    tokens_per_s: float | None = 10.0,
) -> RequestRecord:
    expected_output = expected_output or {"sender": "ALUMINIUM DU MAROC"}
    field_evaluations = field_evaluations or {
        "sender": FieldEvaluation(
            strict_status="correct",
            lenient_status="correct",
            expected_value=expected_output["sender"],
            predicted_value=(parsed_output or expected_output).get("sender"),
            strict_correct=True,
            lenient_correct=True,
        )
    }
    strict_counts = strict_counts or {
        "correct": 1,
        "incorrect": 0,
        "missing_pred": 0,
        "hallucination": 0,
        "total_fields": len(expected_output),
    }
    lenient_counts = lenient_counts or {
        "correct": 1,
        "incorrect": 0,
        "missing_pred": 0,
        "hallucination": 0,
    }
    return RequestRecord(
        corpus=corpus,
        sample_id=sample_id,
        document_name=str(sample_id),
        prompt_chars=100,
        response_chars=50,
        elapsed_s=elapsed_s,
        prompt_tokens=10,
        completion_tokens=10,
        total_tokens=20,
        tokens_per_s=tokens_per_s,
        parsed_ok=parsed_ok,
        raw_text="{}",
        parsed_output=parsed_output or expected_output,
        expected_output=expected_output,
        strict_counts=strict_counts,
        lenient_counts=lenient_counts,
        field_evaluations=field_evaluations,
    )


def test_strict_text_match_allows_case_whitespace_and_ratio():
    assert strict_text_match("ALUMINIUM DU MAROC", "aluminium   du   maroc")
    assert strict_text_match("Samira Chana", "samira  chana")
    assert not strict_text_match("ALUMINIUM DU MAROC", "ALUMINIUM MAROC")


def test_lenient_text_match_allows_accents_and_business_suffixes():
    assert lenient_text_match("AMINOS S.A.R.L", "Aminos")
    assert lenient_text_match("Société Générale", "societe generale")
    assert not lenient_text_match("FAST PRO", "ACME RETAIL")


def test_values_match_handles_dates_and_numeric_amounts():
    assert values_match("date", "15/03/25", "2025-03-15", mode="strict")
    assert values_match("total_ttc", "7 132,86", 7132.86, mode="lenient")
    assert not values_match("document_id", "04.008314", "4008314", mode="lenient")


def test_missing_and_hallucination_lenient_denominator_behavior():
    expected = {
        "sender": "ALUMINIUM DU MAROC",
        "document_id": None,
        "date": "2025-01-03",
    }
    predicted = {
        "sender": "ALUMINIUM DU MAROC",
        "document_id": "X-001",
        "extra_key": "hallucinated",
    }
    evaluations = evaluate_expected_fields(expected, predicted)
    counts = aggregate_status_counts(
        evaluations,
        mode="lenient",
        predicted=predicted,
        expected=expected,
    )
    assert counts == {
        "correct": 1,
        "incorrect": 0,
        "missing_pred": 1,
        "hallucination": 2,
    }
    denominator = counts["correct"] + counts["incorrect"] + counts["hallucination"]
    assert denominator == 3


def test_compare_variants_counts_disagreement():
    reference = [
        make_record(
            parsed_output={"sender": "AMINOS S.A.R.L", "date": "2025-01-03"},
            expected_output={"sender": "AMINOS S.A.R.L", "date": "2025-01-03"},
            field_evaluations={
                "sender": FieldEvaluation(
                    strict_status="correct",
                    lenient_status="correct",
                    expected_value="AMINOS S.A.R.L",
                    predicted_value="AMINOS S.A.R.L",
                    strict_correct=True,
                    lenient_correct=True,
                ),
                "date": FieldEvaluation(
                    strict_status="correct",
                    lenient_status="correct",
                    expected_value="2025-01-03",
                    predicted_value="2025-01-03",
                    strict_correct=True,
                    lenient_correct=True,
                ),
            },
            strict_counts={"correct": 2, "incorrect": 0, "missing_pred": 0, "hallucination": 0, "total_fields": 2},
            lenient_counts={"correct": 2, "incorrect": 0, "missing_pred": 0, "hallucination": 0},
        )
    ]
    variant = [
        make_record(
            parsed_output={"sender": "AMINOS", "date": "03/01/2025", "extra_key": "x"},
            expected_output={"sender": "AMINOS S.A.R.L", "date": "2025-01-03"},
            field_evaluations={
                "sender": FieldEvaluation(
                    strict_status="incorrect",
                    lenient_status="correct",
                    expected_value="AMINOS S.A.R.L",
                    predicted_value="AMINOS",
                    strict_correct=False,
                    lenient_correct=True,
                ),
                "date": FieldEvaluation(
                    strict_status="correct",
                    lenient_status="correct",
                    expected_value="2025-01-03",
                    predicted_value="03/01/2025",
                    strict_correct=True,
                    lenient_correct=True,
                ),
            },
            strict_counts={"correct": 1, "incorrect": 1, "missing_pred": 0, "hallucination": 0, "total_fields": 2},
            lenient_counts={"correct": 2, "incorrect": 0, "missing_pred": 0, "hallucination": 1},
        )
    ]
    summary = compare_variants(reference, variant, label="Q8_0_vs_F16")
    assert summary["docs_compared"] == 1
    assert summary["doc_json_difference_count"] == 1
    assert summary["field_disagreement_count"] >= 1
    assert summary["strict_correctness_disagreement_count"] == 1
    assert summary["lenient_correctness_disagreement_count"] == 0


def test_summarize_variant_and_delta_from_mocked_records(tmp_path: Path):
    records_f16 = [
        make_record(corpus="order", sample_id=0, elapsed_s=1.0, tokens_per_s=10.0),
        make_record(corpus="vehicle", sample_id=1, elapsed_s=1.2, tokens_per_s=9.0),
        make_record(corpus="invoice", sample_id=2, elapsed_s=1.4, tokens_per_s=8.0),
    ]
    records_q8 = [
        make_record(corpus="order", sample_id=0, elapsed_s=0.8, tokens_per_s=13.0),
        make_record(corpus="vehicle", sample_id=1, elapsed_s=1.0, tokens_per_s=11.0),
        make_record(corpus="invoice", sample_id=2, elapsed_s=1.1, tokens_per_s=10.0),
    ]
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"0" * 10)

    summary_f16 = summarize_variant(
        "F16",
        records_f16,
        model_path,
        {"peak_rss_bytes": 1024 * 1024 * 512, "avg_rss_bytes": 1024 * 1024 * 500},
        {"request_wall_time_s": 3.6, "parallel_slots": 1},
    )
    summary_q8 = summarize_variant(
        "Q8_0",
        records_q8,
        model_path,
        {"peak_rss_bytes": 1024 * 1024 * 400, "avg_rss_bytes": 1024 * 1024 * 390},
        {"request_wall_time_s": 2.1, "parallel_slots": 4},
    )
    delta = build_variant_delta(summary_f16, summary_q8)

    assert summary_f16["overall"]["strict_accuracy_pct"] == 100.0
    assert summary_f16["aggregate_completion_tokens_per_s"] == 8.333
    assert summary_q8["parallel_slots"] == 4
    assert summary_q8["avg_tokens_per_s"] > summary_f16["avg_tokens_per_s"]
    assert summary_q8["aggregate_completion_tokens_per_s"] > summary_f16["aggregate_completion_tokens_per_s"]
    assert delta["tokens_per_s_speedup_pct"] > 0
    assert delta["aggregate_tokens_per_s_speedup_pct"] > 0
    assert delta["docs_per_s_delta"] > 0
    assert delta["latency_delta_s"] < 0
