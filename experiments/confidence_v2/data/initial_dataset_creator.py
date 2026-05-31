import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import requests


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    default_input_dir = script_dir / "kie_payload_messages"
    default_output_file = script_dir / "initial_dataset_raw_responses.json"

    parser = argparse.ArgumentParser(
        description="Batch-call llama.cpp using payload files and export raw responses."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=default_input_dir,
        help="Directory containing payload .txt files.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=default_output_file,
        help="Output aggregate JSON file.",
    )
    parser.add_argument(
        "--url",
        type=str,
        default="http://localhost:8080/v1/chat/completions",
        help="llama.cpp OpenAI-compatible chat completions URL.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="HTTP timeout in seconds for each request.",
    )
    return parser.parse_args()


def _validate_message(message: Any) -> bool:
    if not isinstance(message, dict):
        return False
    role = message.get("role")
    content = message.get("content")
    return isinstance(role, str) and isinstance(content, str)


def parse_messages_from_payload(payload_text: str) -> List[Dict[str, str]]:
    parsed = json.loads(payload_text)

    # Shape A: list of messages [{role, content}, ...]
    if isinstance(parsed, list):
        if not parsed or not all(_validate_message(msg) for msg in parsed):
            raise ValueError("Message list payload must contain {role, content} objects")
        return parsed

    # Shape B: {"instruction": "...", "input": "..."}
    if isinstance(parsed, dict):
        instruction = parsed.get("instruction")
        user_input = parsed.get("input")
        if isinstance(instruction, str) and isinstance(user_input, str):
            return [
                {"role": "system", "content": instruction},
                {"role": "user", "content": user_input},
            ]
        raise ValueError("Dict payload must contain string keys: instruction, input")

    raise ValueError("Unsupported payload JSON type")


def file_key_from_path(payload_path: Path, input_dir: Path) -> str:
    relative = payload_path.relative_to(input_dir)
    if relative.suffix.lower() == ".txt":
        relative = relative.with_suffix("")
    return relative.as_posix()


def build_request_payload(messages: List[Dict[str, str]]) -> Dict[str, Any]:
    return {
        "messages": messages,
        "max_tokens": 1024,
        "temperature": 1.0,
        "top_k": 1,
        "top_p": 1.0,
        "stream": False,
        "logprobs": True,
        "top_logprobs": 2,
    }


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    output_file = args.output_file.resolve()

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {input_dir}")

    payload_files = sorted(
        input_dir.rglob("*.txt"),
        key=lambda p: p.relative_to(input_dir).as_posix().casefold(),
    )

    total = len(payload_files)
    print(f"Discovered {total} payload files in: {input_dir}")

    results: List[Dict[str, Any]] = []
    success_count = 0
    failure_count = 0

    with requests.Session() as session:
        for index, payload_path in enumerate(payload_files, start=1):
            file_key = file_key_from_path(payload_path, input_dir)
            print(f"[{index}/{total}] Processing: {file_key}")

            try:
                payload_text = payload_path.read_text(encoding="utf-8")
                messages = parse_messages_from_payload(payload_text)
                request_payload = build_request_payload(messages)

                response = session.post(args.url, json=request_payload, timeout=args.timeout)
                response.raise_for_status()

                try:
                    raw_response = response.json()
                except ValueError as exc:
                    raise ValueError(f"Response is not valid JSON: {exc}") from exc

                results.append({"file": file_key, "raw_response": raw_response})
                success_count += 1

            except Exception as exc:  # noqa: BLE001 - we intentionally record all per-file failures
                failure_count += 1
                results.append(
                    {
                        "file": file_key,
                        "raw_response": None,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )

    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nFinished.")
    print(f"Total files: {total}")
    print(f"Successes:   {success_count}")
    print(f"Failures:    {failure_count}")
    print(f"Output:      {output_file}")


if __name__ == "__main__":
    main()
