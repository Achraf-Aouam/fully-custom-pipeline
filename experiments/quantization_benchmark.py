#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import subprocess
import threading
import time
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime
from decimal import Decimal, InvalidOperation
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence

import psutil
import requests


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVAL_ROOT = Path(r"D:\CS\CBI\data_augmentation\datasets\eval")
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "output" / "quantization_benchmark"
DEFAULT_LLAMACPP_HOST = "127.0.0.1"
DEFAULT_PORT = 8080
DEFAULT_THREADS = 8
DEFAULT_CONTEXT = 16384
DEFAULT_PARALLEL_SLOTS = 1
DEFAULT_TIMEOUT_S = 180
DEFAULT_SAMPLE_INTERVAL_S = 0.2
REQUEST_HEADERS = {"Content-Type": "application/json"}
CORPUS_ORDER = ("order", "vehicle", "invoice")
MODEL_ORDER = ("F16", "Q8_0", "Q4_K_M")
NULLISH_STRINGS = {"", "null", "none", "n/a", "na"}
BUSINESS_SUFFIXES = {
    "sarl",
    "sarlau",
    "sarlaucap",
    "sa",
    "sasu",
    "sas",
    "inc",
    "llc",
    "ltd",
    "limited",
    "corp",
    "company",
}
AMOUNT_KEY_HINTS = {
    "total_ht",
    "total_tax",
    "total_ttc",
    "amount",
    "montant",
    "prix",
    "price",
    "tax",
    "tva",
}
DATE_REGEXES = (
    re.compile(r"^\d{4}-\d{2}-\d{2}$"),
    re.compile(r"^\d{2}/\d{2}/\d{2,4}$"),
    re.compile(r"^\d{2}-\d{2}-\d{2,4}$"),
    re.compile(r"^\d{4}/\d{2}/\d{2}$"),
)


@dataclass(frozen=True)
class EvalSample:
    corpus: str
    sample_id: int
    instruction: str
    user_input: str
    expected: Dict[str, Any]
    meta: Dict[str, Any]


@dataclass
class FieldEvaluation:
    strict_status: str
    lenient_status: str
    expected_value: Any
    predicted_value: Any
    strict_correct: bool
    lenient_correct: bool


@dataclass
class RequestRecord:
    corpus: str
    sample_id: int
    document_name: str
    prompt_chars: int
    response_chars: int
    elapsed_s: float
    prompt_tokens: Optional[int]
    completion_tokens: Optional[int]
    total_tokens: Optional[int]
    tokens_per_s: Optional[float]
    parsed_ok: bool
    raw_text: str
    parsed_output: Optional[Dict[str, Any]]
    expected_output: Dict[str, Any]
    strict_counts: Dict[str, int]
    lenient_counts: Dict[str, int]
    field_evaluations: Dict[str, FieldEvaluation]

    def to_record(self) -> Dict[str, Any]:
        data = asdict(self)
        data["field_evaluations"] = {
            key: asdict(value) for key, value in self.field_evaluations.items()
        }
        return data


@dataclass
class MemorySampler:
    pid: int
    sample_interval_s: float = DEFAULT_SAMPLE_INTERVAL_S
    _samples_rss: List[int] = field(default_factory=list, init=False)
    _thread: Optional[threading.Thread] = field(default=None, init=False)
    _stop_event: threading.Event = field(default_factory=threading.Event, init=False)

    def start(self) -> None:
        process = psutil.Process(self.pid)

        def _poll() -> None:
            while not self._stop_event.is_set():
                try:
                    rss = process.memory_info().rss
                    self._samples_rss.append(rss)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    break
                self._stop_event.wait(self.sample_interval_s)

        self._thread = threading.Thread(target=_poll, daemon=True)
        self._thread.start()

    def stop(self) -> Dict[str, Any]:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        samples = self._samples_rss[:]
        if not samples:
            return {
                "samples": 0,
                "peak_rss_bytes": None,
                "avg_rss_bytes": None,
            }
        return {
            "samples": len(samples),
            "peak_rss_bytes": max(samples),
            "avg_rss_bytes": int(sum(samples) / len(samples)),
        }


class LlamaServerProcess:
    def __init__(
        self,
        *,
        model_path: Path,
        alias: str,
        host: str,
        port: int,
        threads: int,
        context: int,
        parallel_slots: int,
        timeout_s: int,
    ) -> None:
        self.model_path = model_path
        self.alias = alias
        self.host = host
        self.port = port
        self.threads = threads
        self.context = context
        self.parallel_slots = parallel_slots
        self.timeout_s = timeout_s
        self.process: Optional[subprocess.Popen[str]] = None
        self.memory_sampler: Optional[MemorySampler] = None
        self.memory_summary: Optional[Dict[str, Any]] = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def chat_url(self) -> str:
        return f"{self.base_url}/v1/chat/completions"

    def start(self) -> None:
        command = [
            "llama-server",
            "-m",
            str(self.model_path),
            "-a",
            self.alias,
            "-c",
            str(self.context),
            "-t",
            str(self.threads),
            "-np",
            str(self.parallel_slots),
            "-ngl",
            "0",
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--reasoning",
            "off",
            "--no-webui",
        ]
        self.process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        self.memory_sampler = MemorySampler(self.process.pid)
        self.memory_sampler.start()
        self._wait_until_ready()

    def _wait_until_ready(self) -> None:
        assert self.process is not None
        started = time.monotonic()
        last_error: Optional[Exception] = None
        while time.monotonic() - started < self.timeout_s:
            if self.process.poll() is not None:
                raise RuntimeError(
                    f"llama-server exited early for {self.model_path} "
                    f"with code {self.process.returncode}"
                )
            try:
                response = requests.get(
                    f"{self.base_url}/v1/models",
                    timeout=2,
                )
                if response.ok:
                    return
            except requests.RequestException as exc:
                last_error = exc
            time.sleep(0.5)
        raise RuntimeError(
            f"Timed out waiting for llama-server on {self.base_url}. "
            f"Last error: {last_error}"
        )

    def stop(self) -> None:
        if self.process is None:
            return
        if self.memory_sampler is not None:
            self.memory_summary = self.memory_sampler.stop()
        try:
            self.process.terminate()
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=10)
        finally:
            self.process = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark F16/Q8/Q4 quantization variants for V1.1 Qwen 0.5B."
    )
    parser.add_argument(
        "--eval-root",
        type=Path,
        default=DEFAULT_EVAL_ROOT,
        help="Held-out evaluation root directory.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Directory where benchmark artifacts are written.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help="Port used for the sequential llama.cpp server.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=DEFAULT_THREADS,
        help="CPU thread count passed to llama-server.",
    )
    parser.add_argument(
        "--context",
        type=int,
        default=DEFAULT_CONTEXT,
        help="Context window passed to llama-server.",
    )
    parser.add_argument(
        "--timeout-s",
        type=int,
        default=DEFAULT_TIMEOUT_S,
        help="HTTP timeout and server readiness timeout.",
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_LLAMACPP_HOST,
        help="Host used for the local llama.cpp server.",
    )
    parser.add_argument(
        "--parallel-slots",
        type=int,
        default=DEFAULT_PARALLEL_SLOTS,
        help="llama.cpp slot count (-np) and client-side request concurrency.",
    )
    parser.add_argument(
        "--limit-per-corpus",
        type=int,
        default=None,
        help="Optional per-corpus cap for smoke runs.",
    )
    parser.add_argument(
        "--skip-quantize",
        action="store_true",
        help="Skip Q4 quantization even if the Q4 model is missing.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_id = datetime.utcnow().strftime("run_%Y%m%dT%H%M%SZ")
    run_dir = args.output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    models = build_model_paths()
    if not args.skip_quantize:
        ensure_q4_model(models["F16"], models["Q4_K_M"])

    samples = load_eval_samples(args.eval_root, limit_per_corpus=args.limit_per_corpus)
    if not samples:
        raise SystemExit("No evaluation samples found.")

    benchmark = run_benchmark(
        samples=samples,
        run_dir=run_dir,
        model_paths=models,
        eval_root=args.eval_root,
        host=args.host,
        port=args.port,
        threads=args.threads,
        context=args.context,
        parallel_slots=args.parallel_slots,
        timeout_s=args.timeout_s,
    )
    summary_path = run_dir / "summary.json"
    summary_md_path = run_dir / "summary.md"
    summary_path.write_text(
        json.dumps(benchmark, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary_md_path.write_text(build_summary_markdown(benchmark), encoding="utf-8")

    print(f"Benchmark complete: {run_dir}")
    print(json.dumps(benchmark["variants"], ensure_ascii=False, indent=2))


def build_model_paths() -> Dict[str, Path]:
    v11_dir = PROJECT_ROOT / "llms" / "V1.1"
    return {
        "F16": v11_dir / "qwen0.5b-instruct.F16.gguf",
        "Q8_0": v11_dir / "qwenQ8_0.gguf",
        "Q4_K_M": v11_dir / "qwenQ4_K_M.gguf",
    }


def ensure_q4_model(f16_path: Path, q4_path: Path) -> None:
    if q4_path.exists():
        return
    q4_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "llama-quantize",
        str(f16_path),
        str(q4_path),
        "Q4_K_M",
    ]
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def load_eval_samples(
    eval_root: Path,
    *,
    limit_per_corpus: Optional[int] = None,
) -> List[EvalSample]:
    samples: List[EvalSample] = []
    json_dir = eval_root / "json"
    for corpus in CORPUS_ORDER:
        path = json_dir / f"eval_{corpus}.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        corpus_samples = [
            EvalSample(
                corpus=corpus,
                sample_id=int(item.get("_meta", {}).get("sample_id", idx)),
                instruction=str(item["instruction"]),
                user_input=str(item["input"]),
                expected=json.loads(item["output"]),
                meta=dict(item.get("_meta", {})),
            )
            for idx, item in enumerate(payload)
        ]
        corpus_samples.sort(key=lambda item: item.sample_id)
        if limit_per_corpus is not None:
            corpus_samples = corpus_samples[:limit_per_corpus]
        samples.extend(corpus_samples)
    return samples


def run_benchmark(
    *,
    samples: Sequence[EvalSample],
    run_dir: Path,
    model_paths: Mapping[str, Path],
    eval_root: Path,
    host: str,
    port: int,
    threads: int,
    context: int,
    parallel_slots: int,
    timeout_s: int,
) -> Dict[str, Any]:
    per_variant_records: Dict[str, List[RequestRecord]] = {}
    per_variant_memory: Dict[str, Dict[str, Any]] = {}
    per_variant_runtime: Dict[str, Dict[str, Any]] = {}

    for variant in MODEL_ORDER:
        variant_dir = run_dir / variant
        variant_dir.mkdir(parents=True, exist_ok=True)
        server = LlamaServerProcess(
            model_path=model_paths[variant],
            alias=variant,
            host=host,
            port=port,
            threads=threads,
            context=context,
            parallel_slots=parallel_slots,
            timeout_s=timeout_s,
        )
        server.start()
        try:
            warmup_sample = samples[0]
            _ = run_request(server.chat_url, warmup_sample, timeout_s=timeout_s)
            benchmark_started = time.perf_counter()
            records = run_requests(
                server.chat_url,
                samples,
                timeout_s=timeout_s,
                parallel_slots=parallel_slots,
            )
            benchmark_wall_time_s = round(time.perf_counter() - benchmark_started, 6)
            per_variant_records[variant] = records
            per_variant_runtime[variant] = {
                "request_wall_time_s": benchmark_wall_time_s,
                "parallel_slots": parallel_slots,
            }
            write_variant_artifacts(variant_dir, records)
        finally:
            server.stop()
            per_variant_memory[variant] = server.memory_summary or {}

    summary = summarize_benchmark(
        samples=samples,
        eval_root=eval_root,
        model_paths=model_paths,
        per_variant_records=per_variant_records,
        per_variant_memory=per_variant_memory,
        per_variant_runtime=per_variant_runtime,
        parallel_slots=parallel_slots,
        run_dir=run_dir,
    )
    return summary


def run_requests(
    chat_url: str,
    samples: Sequence[EvalSample],
    *,
    timeout_s: int,
    parallel_slots: int,
) -> List[RequestRecord]:
    if parallel_slots <= 1:
        return [run_request(chat_url, sample, timeout_s=timeout_s) for sample in samples]

    ordered_records: List[Optional[RequestRecord]] = [None] * len(samples)
    with ThreadPoolExecutor(max_workers=parallel_slots) as executor:
        future_to_index = {
            executor.submit(run_request, chat_url, sample, timeout_s=timeout_s): index
            for index, sample in enumerate(samples)
        }
        for future in as_completed(future_to_index):
            index = future_to_index[future]
            ordered_records[index] = future.result()

    return [record for record in ordered_records if record is not None]


def run_request(chat_url: str, sample: EvalSample, *, timeout_s: int) -> RequestRecord:
    payload = {
        "messages": [
            {"role": "system", "content": sample.instruction},
            {"role": "user", "content": sample.user_input},
        ],
        "max_tokens": 1500,
        "temperature": 0,
        "top_k": 1,
        "top_p": 0.9,
        "stream": False,
    }
    prompt_chars = len(sample.instruction) + len(sample.user_input)
    started = time.perf_counter()
    response = requests.post(
        chat_url,
        headers=REQUEST_HEADERS,
        json=payload,
        timeout=timeout_s,
    )
    response.raise_for_status()
    elapsed_s = time.perf_counter() - started

    payload_json = response.json()
    message = payload_json["choices"][0]["message"]
    raw_text = extract_response_text(message)
    parsed_output = parse_json_object(raw_text)
    usage = payload_json.get("usage", {})
    prompt_tokens = coerce_int(usage.get("prompt_tokens"))
    completion_tokens = coerce_int(usage.get("completion_tokens"))
    total_tokens = coerce_int(usage.get("total_tokens"))
    tokens_per_s = (
        round(completion_tokens / elapsed_s, 3)
        if completion_tokens is not None and elapsed_s > 0
        else None
    )

    field_evaluations = evaluate_expected_fields(sample.expected, parsed_output or {})
    strict_counts = aggregate_status_counts(field_evaluations, mode="strict")
    strict_counts["total_fields"] = len(sample.expected)
    lenient_counts = aggregate_status_counts(
        field_evaluations,
        mode="lenient",
        predicted=parsed_output or {},
        expected=sample.expected,
    )

    return RequestRecord(
        corpus=sample.corpus,
        sample_id=sample.sample_id,
        document_name=sample.meta.get("document_name", str(sample.sample_id)),
        prompt_chars=prompt_chars,
        response_chars=len(raw_text),
        elapsed_s=round(elapsed_s, 6),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        tokens_per_s=tokens_per_s,
        parsed_ok=parsed_output is not None,
        raw_text=raw_text,
        parsed_output=parsed_output,
        expected_output=sample.expected,
        strict_counts=strict_counts,
        lenient_counts=lenient_counts,
        field_evaluations=field_evaluations,
    )


def extract_response_text(message: Mapping[str, Any]) -> str:
    content = message.get("content", "")
    if isinstance(content, list):
        text_chunks = [
            str(item.get("text", ""))
            for item in content
            if isinstance(item, Mapping)
        ]
        return "\n".join(text_chunks)
    return str(content)


def parse_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    text = raw_text.strip()
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    brace_match = re.search(r"\{.*\}", text, re.DOTALL)
    if brace_match:
        text = brace_match.group(0)
    text = text.strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def aggregate_status_counts(
    field_evaluations: Mapping[str, FieldEvaluation],
    *,
    mode: str,
    predicted: Optional[Mapping[str, Any]] = None,
    expected: Optional[Mapping[str, Any]] = None,
) -> Dict[str, int]:
    counter: Counter[str] = Counter()
    for evaluation in field_evaluations.values():
        status = evaluation.strict_status if mode == "strict" else evaluation.lenient_status
        counter[status] += 1

    if mode == "lenient" and predicted is not None and expected is not None:
        for key, value in predicted.items():
            if key in expected:
                continue
            if is_nullish(value):
                continue
            counter["hallucination"] += 1

    return {
        "correct": counter.get("correct", 0),
        "incorrect": counter.get("incorrect", 0),
        "missing_pred": counter.get("missing_pred", 0),
        "hallucination": counter.get("hallucination", 0),
    }


def evaluate_expected_fields(
    expected: Mapping[str, Any],
    predicted: Mapping[str, Any],
) -> Dict[str, FieldEvaluation]:
    evaluations: Dict[str, FieldEvaluation] = {}
    for key, expected_value in expected.items():
        predicted_value = predicted.get(key)
        strict_status, strict_correct = classify_field_status(
            key,
            expected_value,
            predicted_value,
            mode="strict",
        )
        lenient_status, lenient_correct = classify_field_status(
            key,
            expected_value,
            predicted_value,
            mode="lenient",
        )
        evaluations[key] = FieldEvaluation(
            strict_status=strict_status,
            lenient_status=lenient_status,
            expected_value=expected_value,
            predicted_value=predicted_value,
            strict_correct=strict_correct,
            lenient_correct=lenient_correct,
        )
    return evaluations


def classify_field_status(
    key: str,
    expected_value: Any,
    predicted_value: Any,
    *,
    mode: str,
) -> tuple[str, bool]:
    expected_null = is_nullish(expected_value)
    predicted_null = is_nullish(predicted_value)

    if expected_null:
        if predicted_null:
            return "correct", True
        return "hallucination", False

    if predicted_null:
        return "missing_pred", False

    if values_match(key, expected_value, predicted_value, mode=mode):
        return "correct", True
    return "incorrect", False


def values_match(key: str, expected_value: Any, predicted_value: Any, *, mode: str) -> bool:
    if expected_value == predicted_value:
        return True

    if dates_match(expected_value, predicted_value):
        return True

    if numbers_match(key, expected_value, predicted_value):
        return True

    expected_text = stringify_value(expected_value)
    predicted_text = stringify_value(predicted_value)
    if mode == "strict":
        return strict_text_match(expected_text, predicted_text)
    return lenient_text_match(expected_text, predicted_text)


def strict_text_match(expected_text: str, predicted_text: str) -> bool:
    if expected_text == predicted_text:
        return True
    if normalize_strict_text(expected_text) == normalize_strict_text(predicted_text):
        return True
    ratio = SequenceMatcher(
        None,
        normalize_strict_text(expected_text),
        normalize_strict_text(predicted_text),
    ).ratio()
    return ratio >= 0.96


def lenient_text_match(expected_text: str, predicted_text: str) -> bool:
    expected_norm = normalize_lenient_text(expected_text)
    predicted_norm = normalize_lenient_text(predicted_text)
    if expected_norm == predicted_norm:
        return True
    if strip_business_suffixes(expected_norm) == strip_business_suffixes(predicted_norm):
        return True
    return False


def normalize_strict_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().casefold()


def normalize_lenient_text(value: str) -> str:
    folded = strip_accents(value).casefold()
    folded = re.sub(r"[^\w\s./:-]", " ", folded)
    folded = re.sub(r"\s+", " ", folded).strip()
    return folded


def strip_business_suffixes(value: str) -> str:
    tokens = []
    for token in value.split():
        normalized = re.sub(r"[^a-z0-9]", "", token)
        if normalized in BUSINESS_SUFFIXES:
            continue
        tokens.append(token)
    return " ".join(tokens)


def strip_accents(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def dates_match(expected_value: Any, predicted_value: Any) -> bool:
    expected_date = parse_date_value(expected_value)
    predicted_date = parse_date_value(predicted_value)
    return expected_date is not None and expected_date == predicted_date


def parse_date_value(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = stringify_value(value)
    if not any(regex.match(text) for regex in DATE_REGEXES):
        return None

    separators = ("-", "/")
    for separator in separators:
        if separator not in text:
            continue
        parts = text.split(separator)
        if len(parts) != 3:
            continue
        try:
            first, second, third = [int(part) for part in parts]
        except ValueError:
            continue

        if len(parts[0]) == 4:
            year, month, day = first, second, third
        elif len(parts[2]) == 4:
            day, month, year = first, second, third
        else:
            day, month, year = first, second, 2000 + third if third < 100 else third
        try:
            return datetime(year, month, day).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def numbers_match(key: str, expected_value: Any, predicted_value: Any) -> bool:
    expected_number = parse_number_value(key, expected_value)
    predicted_number = parse_number_value(key, predicted_value)
    return (
        expected_number is not None
        and predicted_number is not None
        and expected_number == predicted_number
    )


def parse_number_value(key: str, value: Any) -> Optional[Decimal]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        try:
            return Decimal(str(value)).normalize()
        except InvalidOperation:
            return None

    text = stringify_value(value)
    if not text:
        return None

    if not should_try_numeric_parse(key, text):
        return None

    cleaned = text.casefold()
    cleaned = cleaned.replace("mad", "").replace("dhs", "").replace("dh", "")
    cleaned = cleaned.replace(" ", "")
    cleaned = re.sub(r"[^0-9,.\-+]", "", cleaned)
    if not cleaned or cleaned in {"+", "-", ".", ","}:
        return None

    if "," in cleaned and "." in cleaned:
        if cleaned.rfind(",") > cleaned.rfind("."):
            cleaned = cleaned.replace(".", "").replace(",", ".")
        else:
            cleaned = cleaned.replace(",", "")
    elif cleaned.count(",") == 1 and cleaned.count(".") == 0:
        left, right = cleaned.split(",")
        if 0 < len(right) <= 2:
            cleaned = f"{left}.{right}"
        else:
            cleaned = cleaned.replace(",", "")
    elif cleaned.count(".") > 1:
        parts = cleaned.split(".")
        cleaned = "".join(parts[:-1]) + "." + parts[-1]

    try:
        return Decimal(cleaned).normalize()
    except InvalidOperation:
        return None


def should_try_numeric_parse(key: str, text: str) -> bool:
    key_lower = key.casefold()
    if any(hint in key_lower for hint in AMOUNT_KEY_HINTS):
        return True
    if isinstance(text, str) and re.search(r"(mad|dhs|dh|€|\$)", text, re.IGNORECASE):
        return True
    if re.fullmatch(r"[-+]?\d+(?:[.,]\d{1,2})?", text.strip()):
        return True
    return False


def stringify_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def is_nullish(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().casefold() in NULLISH_STRINGS
    return False


def coerce_int(value: Any) -> Optional[int]:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def write_variant_artifacts(variant_dir: Path, records: Sequence[RequestRecord]) -> None:
    predictions_path = variant_dir / "predictions.jsonl"
    timings_path = variant_dir / "timings.jsonl"
    with predictions_path.open("w", encoding="utf-8") as predictions_file:
        for record in records:
            predictions_file.write(
                json.dumps(
                    {
                        "corpus": record.corpus,
                        "sample_id": record.sample_id,
                        "document_name": record.document_name,
                        "parsed_ok": record.parsed_ok,
                        "parsed_output": record.parsed_output,
                        "expected_output": record.expected_output,
                        "raw_text": record.raw_text,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    with timings_path.open("w", encoding="utf-8") as timings_file:
        for record in records:
            timings_file.write(
                json.dumps(
                    {
                        "corpus": record.corpus,
                        "sample_id": record.sample_id,
                        "elapsed_s": record.elapsed_s,
                        "prompt_tokens": record.prompt_tokens,
                        "completion_tokens": record.completion_tokens,
                        "total_tokens": record.total_tokens,
                        "tokens_per_s": record.tokens_per_s,
                        "parsed_ok": record.parsed_ok,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def summarize_benchmark(
    *,
    samples: Sequence[EvalSample],
    eval_root: Path,
    model_paths: Mapping[str, Path],
    per_variant_records: Mapping[str, Sequence[RequestRecord]],
    per_variant_memory: Mapping[str, Mapping[str, Any]],
    per_variant_runtime: Mapping[str, Mapping[str, Any]],
    parallel_slots: int,
    run_dir: Path,
) -> Dict[str, Any]:
    dataset_summary = {
        "eval_root": str(eval_root),
        "docs_total": len(samples),
        "docs_by_corpus": {
            corpus: sum(1 for sample in samples if sample.corpus == corpus)
            for corpus in CORPUS_ORDER
        },
    }

    variants_summary: Dict[str, Any] = {}
    for variant, records in per_variant_records.items():
        variants_summary[variant] = summarize_variant(
            variant,
            records,
            model_paths[variant],
            per_variant_memory.get(variant, {}),
            per_variant_runtime.get(variant, {}),
        )

    pairwise = {
        "Q8_0_vs_F16": compare_variants(
            per_variant_records["F16"],
            per_variant_records["Q8_0"],
            label="Q8_0_vs_F16",
        ),
        "Q4_K_M_vs_F16": compare_variants(
            per_variant_records["F16"],
            per_variant_records["Q4_K_M"],
            label="Q4_K_M_vs_F16",
        ),
        "Q4_K_M_vs_Q8_0": compare_variants(
            per_variant_records["Q8_0"],
            per_variant_records["Q4_K_M"],
            label="Q4_K_M_vs_Q8_0",
        ),
    }

    deltas_vs_f16 = {
        "Q8_0": build_variant_delta(variants_summary["F16"], variants_summary["Q8_0"]),
        "Q4_K_M": build_variant_delta(
            variants_summary["F16"],
            variants_summary["Q4_K_M"],
        ),
    }

    return {
        "run_dir": str(run_dir),
        "run_id": run_dir.name,
        "created_at_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "benchmark_config": {
            "parallel_slots": parallel_slots,
            "client_concurrency": parallel_slots,
            "llama_ngl": 0,
        },
        "dataset": dataset_summary,
        "variants": variants_summary,
        "pairwise": pairwise,
        "deltas_vs_f16": deltas_vs_f16,
    }


def summarize_variant(
    variant: str,
    records: Sequence[RequestRecord],
    model_path: Path,
    memory_summary: Mapping[str, Any],
    runtime_summary: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    corpora: Dict[str, Any] = {}
    strict_correct_total = 0
    strict_total_fields = 0
    lenient_correct_total = 0
    lenient_denominator_total = 0
    parsed_ok = 0
    latencies = [record.elapsed_s for record in records]
    tokens_per_s = [record.tokens_per_s for record in records if record.tokens_per_s is not None]

    for corpus in CORPUS_ORDER:
        corpus_records = [record for record in records if record.corpus == corpus]
        corpora[corpus] = summarize_variant_corpus(corpus_records)
        strict_correct_total += corpora[corpus]["strict"]["correct"]
        strict_total_fields += corpora[corpus]["strict"]["total_fields"]
        lenient_correct_total += corpora[corpus]["lenient"]["correct"]
        lenient_denominator_total += corpora[corpus]["lenient"]["denominator"]
        parsed_ok += corpora[corpus]["parse"]["parsed_ok"]

    strict_accuracy_pct = pct(strict_correct_total, strict_total_fields)
    lenient_accuracy_pct = pct(lenient_correct_total, lenient_denominator_total)
    macro_strict_accuracy_pct = round(
        statistics.mean(corpora[corpus]["strict"]["accuracy_pct"] for corpus in CORPUS_ORDER),
        3,
    )
    macro_lenient_accuracy_pct = round(
        statistics.mean(corpora[corpus]["lenient"]["accuracy_pct"] for corpus in CORPUS_ORDER),
        3,
    )

    peak_rss_bytes = memory_summary.get("peak_rss_bytes")
    avg_rss_bytes = memory_summary.get("avg_rss_bytes")
    request_wall_time_s = (
        float(runtime_summary["request_wall_time_s"])
        if runtime_summary and runtime_summary.get("request_wall_time_s") is not None
        else None
    )
    parallel_slots = (
        int(runtime_summary["parallel_slots"])
        if runtime_summary and runtime_summary.get("parallel_slots") is not None
        else 1
    )
    completion_tokens = [record.completion_tokens for record in records if record.completion_tokens is not None]
    total_completion_tokens = (
        sum(completion_tokens) if len(completion_tokens) == len(records) else None
    )
    return {
        "variant": variant,
        "model_path": str(model_path),
        "model_size_bytes": model_path.stat().st_size,
        "records": len(records),
        "parallel_slots": parallel_slots,
        "parse_rate_pct": pct(parsed_ok, len(records)),
        "avg_latency_s": round(statistics.mean(latencies), 6),
        "median_latency_s": round(statistics.median(latencies), 6),
        "avg_tokens_per_s": round(statistics.mean(tokens_per_s), 3) if tokens_per_s else None,
        "request_wall_time_s": request_wall_time_s,
        "throughput_docs_per_s": round(len(records) / request_wall_time_s, 3)
        if request_wall_time_s
        else None,
        "aggregate_completion_tokens_per_s": round(
            total_completion_tokens / request_wall_time_s,
            3,
        )
        if request_wall_time_s and total_completion_tokens is not None
        else None,
        "peak_ram_bytes": peak_rss_bytes,
        "peak_ram_mib": bytes_to_mib(peak_rss_bytes),
        "avg_ram_bytes": avg_rss_bytes,
        "avg_ram_mib": bytes_to_mib(avg_rss_bytes),
        "overall": {
            "strict_accuracy_pct": strict_accuracy_pct,
            "lenient_accuracy_pct": lenient_accuracy_pct,
            "macro_strict_accuracy_pct": macro_strict_accuracy_pct,
            "macro_lenient_accuracy_pct": macro_lenient_accuracy_pct,
        },
        "corpora": corpora,
    }


def summarize_variant_corpus(records: Sequence[RequestRecord]) -> Dict[str, Any]:
    strict_correct = sum(record.strict_counts["correct"] for record in records)
    strict_total_fields = sum(record.strict_counts["total_fields"] for record in records)
    lenient_correct = sum(record.lenient_counts["correct"] for record in records)
    lenient_denominator = sum(
        record.lenient_counts["correct"]
        + record.lenient_counts["incorrect"]
        + record.lenient_counts["hallucination"]
        for record in records
    )
    return {
        "docs": len(records),
        "strict": {
            "correct": strict_correct,
            "total_fields": strict_total_fields,
            "accuracy_pct": pct(strict_correct, strict_total_fields),
        },
        "lenient": {
            "correct": lenient_correct,
            "denominator": lenient_denominator,
            "accuracy_pct": pct(lenient_correct, lenient_denominator),
            "missing_pred": sum(record.lenient_counts["missing_pred"] for record in records),
            "hallucination": sum(record.lenient_counts["hallucination"] for record in records),
        },
        "parse": {
            "parsed_ok": sum(1 for record in records if record.parsed_ok),
            "parse_rate_pct": pct(sum(1 for record in records if record.parsed_ok), len(records)),
        },
    }


def compare_variants(
    reference_records: Sequence[RequestRecord],
    variant_records: Sequence[RequestRecord],
    *,
    label: str,
) -> Dict[str, Any]:
    ref_by_key = {(record.corpus, record.sample_id): record for record in reference_records}
    var_by_key = {(record.corpus, record.sample_id): record for record in variant_records}

    doc_json_diff = 0
    field_disagreement = 0
    strict_correctness_disagreement = 0
    lenient_correctness_disagreement = 0
    docs_compared = 0

    for key, ref_record in ref_by_key.items():
        var_record = var_by_key[key]
        docs_compared += 1
        if canonical_json(ref_record.parsed_output) != canonical_json(var_record.parsed_output):
            doc_json_diff += 1

        union_keys = set(ref_record.expected_output) | set(var_record.expected_output)
        if ref_record.parsed_output:
            union_keys |= set(ref_record.parsed_output)
        if var_record.parsed_output:
            union_keys |= set(var_record.parsed_output)

        for field_key in union_keys:
            ref_pred = (ref_record.parsed_output or {}).get(field_key)
            var_pred = (var_record.parsed_output or {}).get(field_key)
            if canonical_scalar(ref_pred) != canonical_scalar(var_pred):
                field_disagreement += 1

        for field_key, ref_eval in ref_record.field_evaluations.items():
            var_eval = var_record.field_evaluations[field_key]
            if ref_eval.strict_correct != var_eval.strict_correct:
                strict_correctness_disagreement += 1
            if ref_eval.lenient_correct != var_eval.lenient_correct:
                lenient_correctness_disagreement += 1

    total_expected_fields = sum(len(record.expected_output) for record in reference_records)
    return {
        "label": label,
        "docs_compared": docs_compared,
        "doc_json_difference_count": doc_json_diff,
        "doc_json_difference_rate_pct": pct(doc_json_diff, docs_compared),
        "field_disagreement_count": field_disagreement,
        "field_disagreement_rate_pct": pct(field_disagreement, total_expected_fields),
        "strict_correctness_disagreement_count": strict_correctness_disagreement,
        "strict_correctness_disagreement_rate_pct": pct(
            strict_correctness_disagreement,
            total_expected_fields,
        ),
        "lenient_correctness_disagreement_count": lenient_correctness_disagreement,
        "lenient_correctness_disagreement_rate_pct": pct(
            lenient_correctness_disagreement,
            total_expected_fields,
        ),
    }


def canonical_json(payload: Optional[Mapping[str, Any]]) -> str:
    if payload is None:
        return "__PARSE_FAIL__"
    normalized = {
        key: canonical_scalar(value)
        for key, value in sorted(payload.items())
        if not is_nullish(value)
    }
    return json.dumps(normalized, ensure_ascii=False, sort_keys=True)


def canonical_scalar(value: Any) -> Any:
    if is_nullish(value):
        return None
    date_value = parse_date_value(value)
    if date_value is not None:
        return {"date": date_value}
    number_value = parse_number_value("amount", value)
    if number_value is not None:
        return {"number": format_decimal(number_value)}
    return {"text": strip_business_suffixes(normalize_lenient_text(stringify_value(value)))}


def format_decimal(value: Decimal) -> str:
    normalized = value.normalize()
    return format(normalized, "f").rstrip("0").rstrip(".") or "0"


def build_variant_delta(reference: Mapping[str, Any], variant: Mapping[str, Any]) -> Dict[str, Any]:
    reference_tps = reference.get("avg_tokens_per_s")
    variant_tps = variant.get("avg_tokens_per_s")
    reference_agg_tps = reference.get("aggregate_completion_tokens_per_s")
    variant_agg_tps = variant.get("aggregate_completion_tokens_per_s")
    reference_docs_per_s = reference.get("throughput_docs_per_s")
    variant_docs_per_s = variant.get("throughput_docs_per_s")
    return {
        "strict_accuracy_delta_pp": round(
            variant["overall"]["strict_accuracy_pct"] - reference["overall"]["strict_accuracy_pct"],
            3,
        ),
        "lenient_accuracy_delta_pp": round(
            variant["overall"]["lenient_accuracy_pct"] - reference["overall"]["lenient_accuracy_pct"],
            3,
        ),
        "parse_rate_delta_pp": round(
            variant["parse_rate_pct"] - reference["parse_rate_pct"],
            3,
        ),
        "tokens_per_s_delta": round((variant_tps or 0) - (reference_tps or 0), 3)
        if reference_tps is not None and variant_tps is not None
        else None,
        "tokens_per_s_speedup_pct": round(((variant_tps / reference_tps) - 1) * 100, 3)
        if reference_tps not in (None, 0) and variant_tps is not None
        else None,
        "aggregate_tokens_per_s_delta": round(
            (variant_agg_tps or 0) - (reference_agg_tps or 0),
            3,
        )
        if reference_agg_tps is not None and variant_agg_tps is not None
        else None,
        "aggregate_tokens_per_s_speedup_pct": round(
            ((variant_agg_tps / reference_agg_tps) - 1) * 100,
            3,
        )
        if reference_agg_tps not in (None, 0) and variant_agg_tps is not None
        else None,
        "docs_per_s_delta": round(
            (variant_docs_per_s or 0) - (reference_docs_per_s or 0),
            3,
        )
        if reference_docs_per_s is not None and variant_docs_per_s is not None
        else None,
        "latency_delta_s": round(
            variant["avg_latency_s"] - reference["avg_latency_s"],
            6,
        ),
    }


def pct(numerator: int | float, denominator: int | float) -> float:
    if not denominator:
        return 0.0
    return round((numerator / denominator) * 100, 3)


def bytes_to_mib(value: Optional[int]) -> Optional[float]:
    if value is None:
        return None
    return round(value / (1024 * 1024), 3)


def build_summary_markdown(summary: Mapping[str, Any]) -> str:
    lines = [
        "# Quantization Benchmark Summary",
        "",
        f"- Run: `{summary['run_id']}`",
        f"- Output: `{summary['run_dir']}`",
        f"- Docs: `{summary['dataset']['docs_total']}`",
        f"- Parallel slots: `{summary['benchmark_config']['parallel_slots']}`",
        f"- Client concurrency: `{summary['benchmark_config']['client_concurrency']}`",
        "",
        "## Accuracy and Speed",
        "",
        "| Variant | Strict % | Lenient % | Parse % | Avg latency (s) | Avg req tok/s | Agg tok/s | Docs/s | Peak RAM (MiB) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for variant in MODEL_ORDER:
        variant_summary = summary["variants"][variant]
        lines.append(
            "| "
            + " | ".join(
                [
                    variant,
                    f"{variant_summary['overall']['strict_accuracy_pct']:.3f}",
                    f"{variant_summary['overall']['lenient_accuracy_pct']:.3f}",
                    f"{variant_summary['parse_rate_pct']:.3f}",
                    f"{variant_summary['avg_latency_s']:.6f}",
                    format_optional_number(variant_summary["avg_tokens_per_s"]),
                    format_optional_number(variant_summary["aggregate_completion_tokens_per_s"]),
                    format_optional_number(variant_summary["throughput_docs_per_s"]),
                    format_optional_number(variant_summary["peak_ram_mib"]),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Delta vs F16",
            "",
            "| Variant | Strict delta (pp) | Lenient delta (pp) | Parse delta (pp) | Avg tok/s delta | Agg tok/s delta | Agg tok/s speedup % | Docs/s delta | Latency delta (s) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for variant in ("Q8_0", "Q4_K_M"):
        delta = summary["deltas_vs_f16"][variant]
        lines.append(
            "| "
            + " | ".join(
                [
                    variant,
                    f"{delta['strict_accuracy_delta_pp']:.3f}",
                    f"{delta['lenient_accuracy_delta_pp']:.3f}",
                    f"{delta['parse_rate_delta_pp']:.3f}",
                    format_optional_number(delta["tokens_per_s_delta"]),
                    format_optional_number(delta["aggregate_tokens_per_s_delta"]),
                    format_optional_number(delta["aggregate_tokens_per_s_speedup_pct"]),
                    format_optional_number(delta["docs_per_s_delta"]),
                    f"{delta['latency_delta_s']:.6f}",
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Pairwise Disagreement",
            "",
            "| Pair | Doc JSON diff % | Field disagreement % | Strict correctness disagreement % | Lenient correctness disagreement % |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for pair in ("Q8_0_vs_F16", "Q4_K_M_vs_F16", "Q4_K_M_vs_Q8_0"):
        pair_summary = summary["pairwise"][pair]
        lines.append(
            "| "
            + " | ".join(
                [
                    pair,
                    f"{pair_summary['doc_json_difference_rate_pct']:.3f}",
                    f"{pair_summary['field_disagreement_rate_pct']:.3f}",
                    f"{pair_summary['strict_correctness_disagreement_rate_pct']:.3f}",
                    f"{pair_summary['lenient_correctness_disagreement_rate_pct']:.3f}",
                ]
            )
            + " |"
        )

    return "\n".join(lines) + "\n"


def format_optional_number(value: Optional[float]) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{value:.3f}"


if __name__ == "__main__":
    main()
