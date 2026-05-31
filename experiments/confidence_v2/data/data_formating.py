import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Format raw llama.cpp responses into file/result/tokens records."
    )
    parser.add_argument(
        "--input-file",
        type=Path,
        default=script_dir / "initial_dataset_raw_responses.json",
        help="Path to raw responses JSON file.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=script_dir / "data.json",
        help="Path to formatted output JSON file.",
    )
    parser.add_argument(
        "--annotate",
        action="store_true",
        help="Run interactive is_correct annotation on --output-file.",
    )
    return parser.parse_args()


def _safe_top2(top_logprobs: Any) -> tuple:
    if not isinstance(top_logprobs, list) or len(top_logprobs) < 2:
        return None, None

    second = top_logprobs[1]
    if not isinstance(second, dict):
        return None, None

    return second.get("token"), second.get("logprob")


def extract_tokens(raw_response: Dict[str, Any]) -> List[List[Any]]:
    choices = raw_response.get("choices")
    if not isinstance(choices, list) or not choices:
        return []

    first_choice = choices[0] if isinstance(choices[0], dict) else {}
    logprobs = first_choice.get("logprobs", {})
    content = logprobs.get("content", []) if isinstance(logprobs, dict) else []

    output: List[List[Any]] = []
    for token_info in content:
        if not isinstance(token_info, dict):
            continue

        chosen_token = token_info.get("token")
        chosen_logprob = token_info.get("logprob")
        top2_token, top2_logprob = _safe_top2(token_info.get("top_logprobs"))

        output.append([chosen_token, chosen_logprob, top2_token, top2_logprob])

    return output


def extract_result(raw_response: Dict[str, Any]) -> str:
    choices = raw_response.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""

    first_choice = choices[0] if isinstance(choices[0], dict) else {}
    message = first_choice.get("message", {})
    if not isinstance(message, dict):
        return ""

    content = message.get("content")
    return content if isinstance(content, str) else ""


def format_entries(raw_entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    formatted: List[Dict[str, Any]] = []

    for entry in raw_entries:
        if not isinstance(entry, dict):
            continue

        file_name = entry.get("file")
        raw_response = entry.get("raw_response")

        if isinstance(raw_response, dict):
            result = extract_result(raw_response)
            tokens = extract_tokens(raw_response)
        else:
            result = ""
            tokens = []

        formatted.append(
            {
                "file": file_name,
                "result": result,
                "tokens": tokens,
            }
        )

    return formatted


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _print_result_as_kv(result: Any) -> None:
    if not isinstance(result, str):
        print("result:")
        print(f"  {result}")
        return

    try:
        parsed = json.loads(result)
    except json.JSONDecodeError:
        print("result (raw):")
        print(result)
        return

    if isinstance(parsed, dict):
        print("result (KV):")
        for key, value in parsed.items():
            if isinstance(value, (dict, list)):
                value_text = json.dumps(value, ensure_ascii=False)
            else:
                value_text = str(value)
            print(f"  {key}: {value_text}")
        return

    print("result:")
    print(result)


def annotate_is_correct(data_path: Path) -> None:
    entries = json.loads(data_path.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise ValueError("Annotation input must be a JSON list.")

    total = len(entries)
    remaining = sum(
        1
        for entry in entries
        if not (isinstance(entry, dict) and isinstance(entry.get("is_correct"), bool))
    )
    print(f"Loaded {total} entries from: {data_path}")
    print(f"Entries pending annotation: {remaining}")
    print("Controls: y = correct, n = incorrect, s = skip, q = save and quit")

    for index, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict):
            continue
        if isinstance(entry.get("is_correct"), bool):
            continue

        print("\n" + "=" * 60)
        print(f"[{index}/{total}] file: {entry.get('file')}")
        _print_result_as_kv(entry.get("result", ""))

        while True:
            decision = input("is_correct? [y/n/s/q]: ").strip().lower()
            if decision == "y":
                entry["is_correct"] = True
                _write_json(data_path, entries)
                break
            if decision == "n":
                entry["is_correct"] = False
                _write_json(data_path, entries)
                break
            if decision == "s":
                break
            if decision == "q":
                _write_json(data_path, entries)
                labeled = sum(
                    1
                    for item in entries
                    if isinstance(item, dict) and isinstance(item.get("is_correct"), bool)
                )
                print(f"Progress saved. Labeled: {labeled}/{total}")
                return
            print("Invalid input. Use y, n, s, or q.")

    _write_json(data_path, entries)
    labeled = sum(
        1
        for item in entries
        if isinstance(item, dict) and isinstance(item.get("is_correct"), bool)
    )
    print(f"Annotation complete. Labeled: {labeled}/{total}")


def main() -> None:
    args = parse_args()
    output_path = args.output_file.resolve()

    if args.annotate:
        if not output_path.exists():
            raise FileNotFoundError(
                f"Annotation file not found: {output_path}. Run formatting first."
            )
        annotate_is_correct(output_path)
        return

    input_path = args.input_file.resolve()
    raw_entries = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(raw_entries, list):
        raise ValueError("Input JSON must be a list of entries.")

    formatted = format_entries(raw_entries)

    _write_json(output_path, formatted)

    print(f"Formatted {len(formatted)} entries.")
    print(f"Output written to: {output_path}")


if __name__ == "__main__":
    main()
