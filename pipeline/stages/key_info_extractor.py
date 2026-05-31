"""
Key Information Extractor Component

Modular, reusable key information extraction from markdown content using LLM.
Supports regex-based candidate extraction and flexible prompt generation.
"""

import json
import builtins
import re
import random
import sys
import ollama
import requests
from dataclasses import dataclass
from typing import Dict, Any, List, Optional, Union
import unicodedata
import difflib

from .confidence_class import classify_confidence


@dataclass
class KIEResult:
    """Result of a KIE extraction, carrying both the parsed output and training data."""
    key_info: Dict[str, Any]
    system_prompt: str
    full_user_prompt: str
    raw_llm_response: Optional[Dict] = None
    confidence_score: Optional[float] = None
    confidence_label: Optional[str] = None


def _parse_confidence(confidence_str: str):
    """Parse '87.42% - correct' into (87.42, 'correct'). Returns (None, None) on failure."""
    if not confidence_str or confidence_str == "unknown":
        return None, None
    try:
        parts = confidence_str.split(" - ", 1)
        score = float(parts[0].rstrip("%"))
        label = parts[1] if len(parts) > 1 else None
        return score, label
    except (ValueError, IndexError):
        return None, None


def _safe_print(*args, sep=" ", end="\n", file=None, flush=False):
    """Print using a best-effort fallback when the active console can't encode Unicode."""
    stream = file or sys.stdout
    try:
        builtins.print(*args, sep=sep, end=end, file=stream, flush=flush)
    except UnicodeEncodeError:
        encoding = getattr(stream, "encoding", None) or "utf-8"
        text = sep.join(str(arg) for arg in args)
        fallback = text.encode(encoding, errors="replace").decode(
            encoding,
            errors="replace",
        )
        builtins.print(fallback, end=end, file=stream, flush=flush)


print = _safe_print


class KeyInfoExtractor:
    """
    Component for extracting key information from document content.

    Features:
    - Flexible extraction: specify keys or let LLM decide
    - Regex candidate extraction per field
    - Modular prompt generation
    - Clean separation of concerns
    """

    def __init__(self, config=None):
        """
        Initialize the key info extractor.

        Args:
            config: KeyInfoConfig instance with extraction settings
        """
        if config is None:
            from ..pipeline.config import DEFAULT_CONFIG

            config = DEFAULT_CONFIG

        self.config = config
        self.llm_model = config.key_info_llm_model

    def extract_regex_candidates(self, markdown_content: str) -> Dict[str, List[str]]:
        """
        Extract candidate values using regex patterns from markdown content.

        Args:
            markdown_content: Markdown content to search

        Returns:
            Dictionary mapping field names to lists of candidate values
            Example: {"numero_de_chassis": ["VF1234...", "WVW567..."], "email": ["test@example.com"]}
        """
        if not self.config.regex_patterns or len(self.config.regex_patterns) == 0:
            return {}

        candidates = {}

        for field_name, pattern in self.config.regex_patterns.items():
            try:
                # Find all matches for this field
                matches = re.findall(pattern, markdown_content)

                # Remove duplicates while preserving order
                unique_matches = list(dict.fromkeys(matches))

                # Limit number of candidates
                limited_matches = unique_matches[
                    : self.config.regex_max_candidates_per_key
                ]

                if limited_matches:
                    candidates[field_name] = limited_matches
                    print(
                        f"  ✓ Found {len(limited_matches)} candidate(s) for '{field_name}': {limited_matches}"
                    )

            except re.error as e:
                print(f"  ✗ Invalid regex pattern for '{field_name}': {e}")
                continue

        if not candidates:
            print("  • No regex candidates found")

        return candidates

    def build_user_prompt(
        self, markdown_content: str, candidates: Optional[Dict[str, List[str]]] = None
    ) -> str:
        """
        Build the user prompt with conditional sections.

        Args:
            markdown_content: Document content in markdown format
            candidates: Optional dictionary of regex candidates per field

        Returns:
            Formatted user prompt string
        """
        prompt_parts = []

        # Header
        prompt_parts.append(
            "Analyze the following document content and extract structured information."
        )
        prompt_parts.append("")

        # Extraction instructions
        if self.config.extraction_keys and len(self.config.extraction_keys) > 0:
            # Specific keys requested
            keys_str = ", ".join(f'"{key}"' for key in self.config.extraction_keys)
            prompt_parts.append(f"**Extract the following keys:**")
            prompt_parts.append(keys_str)
            prompt_parts.append("")
        else:
            # Let LLM decide
            prompt_parts.append(
                "**Extract all important identifying keys and metadata:**"
            )
            prompt_parts.append(
                "Identify and extract key information that uniquely identifies this document and its important metadata."
            )
            prompt_parts.append(
                "Choose appropriate field names based on the document type."
            )
            prompt_parts.append("")

        # Validation rules (if provided)
        if self.config.validation_rules and len(self.config.validation_rules) > 0:
            prompt_parts.append("**Validation rules:**")
            for field, rule in self.config.validation_rules.items():
                prompt_parts.append(f"  - {field}: {rule}")
            prompt_parts.append("")

        # Candidates section (if candidates found)
        if candidates and len(candidates) > 0:
            prompt_parts.append("**Possible candidates found using pattern matching:**")

            # Add descriptions if available
            if self.config.regex_descriptions:
                for field, description in self.config.regex_descriptions.items():
                    if field in candidates:
                        prompt_parts.append(f"  - {field}: {description}")

            prompt_parts.append("")
            prompt_parts.append("Candidates:")

            # Format candidates nicely
            for field, values in candidates.items():
                values_str = ", ".join(f'"{v}"' for v in values)
                prompt_parts.append(f"  - {field}: [{values_str}]")

            prompt_parts.append("")
            prompt_parts.append(
                "Consider these candidates but validate them according to the rules above."
            )
            prompt_parts.append("")

        # Output format instructions
        prompt_parts.append("**Output format:**")
        prompt_parts.append("Return a valid JSON object with the extracted fields.")
        prompt_parts.append("Use minified format (no extra whitespace).")
        prompt_parts.append("")

        # Example output
        if self.config.extraction_keys and len(self.config.extraction_keys) > 0:
            example_fields = ", ".join(
                f'"{key}": "value or null"' for key in self.config.extraction_keys[:3]
            )
            prompt_parts.append(f"Example: {{{example_fields}}}")
        else:
            prompt_parts.append(
                'Example: {"field1": "value1", "field2": "value2", "field3": null}'
            )
        prompt_parts.append("")

        # Document content
        prompt_parts.append("**Document content:**")
        prompt_parts.append("---")
        prompt_parts.append(markdown_content)
        prompt_parts.append("---")

        return "\n".join(prompt_parts)

    @staticmethod
    def _render_user_prompt_template(template: str, markdown_content: str) -> str:
        placeholder = "{document_content}"
        if placeholder in template:
            return template.replace(placeholder, markdown_content)
        return f"{template}\n\n{markdown_content}"

    def _build_forced_user_prompt(self, markdown_content: str) -> Optional[str]:
        force_prompt = self.config.force_prompt
        if not force_prompt or not isinstance(force_prompt, dict):
            return None

        builder = force_prompt.get("user_prompt_builder")
        if callable(builder):
            return builder(markdown_content)

        template = force_prompt.get("user_prompt_template")
        if isinstance(template, str) and template.strip():
            return self._render_user_prompt_template(template, markdown_content)

        user_prompt = force_prompt.get("user_prompt")
        if isinstance(user_prompt, str) and user_prompt.strip():
            return self._render_user_prompt_template(user_prompt, markdown_content)

        return None

    def call_llm(self, user_prompt: str) -> tuple:
        """
        Call LLM with the generated prompts.

        Args:
            user_prompt: The user prompt to send

        Returns:
            Tuple of (response_content: str, raw_response: dict)
            raw_response contains the full API response including logprobs
        """
        print("🤖 Model is thinking...")
        print("-" * 50)

        response_content = ""
        raw_response = None

        # Prepare messages
        # Use force_prompt system_prompt if available, otherwise use default
        system_prompt = self.config.system_prompt
        if self.config.force_prompt and "system_prompt" in self.config.force_prompt:
            system_prompt = self.config.force_prompt["system_prompt"]
            print("  📌 Using forced system prompt for finetuned model")

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        thinking_mode = (
            self.config.thinking_mode
            if self.config.thinking_mode is not None
            else False
        )

        if self.config.llm_provider == "llamacpp":
            # Llama.cpp specific logic
            try:
                # Handle thinking toggle for Qwen3/llama.cpp
                if not thinking_mode:
                    # Prepend and append /no_think to user message if thinking is disabled
                    messages[1]["content"] = f"{user_prompt}"

                payload1 = {
                    "messages": messages,
                    "max_tokens": self.config.max_tokens,
                    "temperature": self.config.temperature,
                    "top_p": self.config.top_p,
                    "stream": False,
                }
                payload = {
                    "messages": messages,
                    "max_tokens": self.config.max_tokens,
                    "temperature": self.config.temperature,
                    "top_k": 1,
                    "top_p": self.config.top_p,
                    "stream": False,
                    "logprobs": True,
                    "top_logprobs": 2,
                }
                print(payload["messages"])
                # Use configured URL or default
                url = (
                    self.config.llm_base_url
                    or "http://localhost:8080/v1/chat/completions"
                )

                response = requests.post(url, json=payload, timeout=self.config.timeout)
                response.raise_for_status()

                result = response.json()
                raw_response = (
                    result  # Store raw response for confidence classification
                )
                print(result)
                # Extract content
                if "choices" in result and len(result["choices"]) > 0:
                    message = result["choices"][0]["message"]
                    response_content = message.get("content", "")

                    # Log reasoning if present (optional, but good for debugging)
                    if "reasoning_content" in message and message["reasoning_content"]:
                        # If content is empty, use reasoning_content as the main content
                        if not response_content.strip():
                            print(
                                "  ⚠️ Content is empty, using reasoning_content as fallback"
                            )
                            response_content = message["reasoning_content"]
                        else:
                            # We don't print it to keep logs clean as per request, but it's available
                            pass
                else:
                    raise ValueError("Invalid response format from llama.cpp server")

                print(response_content)

            except Exception as e:
                print(f"\n✗ Llama.cpp call failed: {e}")
                raise

        else:
            # Default to Ollama (existing logic)
            # Prepare options
            options = {
                "temperature": self.config.temperature,
                "top_p": self.config.top_p,
                "num_predict": self.config.max_tokens,
                "num_gpu": 0,
            }

            # Stream the response
            try:
                for chunk in ollama.chat(
                    model=self.llm_model,
                    messages=messages,
                    stream=True,
                    think=thinking_mode,
                    options=options,
                ):
                    if "message" in chunk and "content" in chunk["message"]:
                        content_chunk = chunk["message"]["content"]
                        print(content_chunk, end="", flush=True)
                        response_content += content_chunk

            except Exception as e:
                print(f"\n✗ LLM call failed: {e}")
                raise

        print("\n" + "-" * 50)
        print("🧠 Model finished thinking!")

        return response_content, raw_response

    def _build_json_retry_prompt(self, user_prompt: str) -> str:
        keys = self.config.extraction_keys or []
        if not keys:
            return (
                user_prompt
                + "\n\nReturn ONLY a valid minified JSON object. Do not add commentary or markdown."
            )
        schema_hint = ", ".join(f'"{key}"' for key in keys)
        return (
            user_prompt
            + "\n\nSTRICT RETRY:"
            + f"\nReturn ONLY one minified JSON object with exactly these keys: {schema_hint}."
            + "\nDo not include any extra keys, explanations, markdown fences, or prose."
        )

    def _run_extraction_attempt(
        self,
        user_prompt: str,
        *,
        step_offset: int,
    ) -> tuple[Dict[str, Any], Optional[Dict[str, Any]], str]:
        print(f"\n🤖 Step {step_offset}: LLM extraction")
        response_content, raw_response = self.call_llm(user_prompt)
        print(f"\n📦 Step {step_offset + 1}: Parsing response")
        key_info = self.parse_json_response(response_content)
        print(f"\n✨ Step {step_offset + 2}: Post-processing")
        key_info = self.post_process_json(key_info)
        return key_info, raw_response, response_content

    def parse_json_response(self, response_content: str) -> Dict[str, Any]:
        """
        Parse and clean JSON response from LLM.

        Args:
            response_content: Raw LLM response

        Returns:
            Parsed JSON dictionary
        """
        # Remove thinking tags if present
        content_to_parse = response_content
        if "</think>" in content_to_parse:
            content_to_parse = content_to_parse.split("</think>", 1)[1].lstrip()

        # Try to extract JSON from markdown code blocks
        json_match = re.search(
            r"```(?:json)?\s*(\{.*?\})\s*```", content_to_parse, re.DOTALL
        )
        if json_match:
            content_to_parse = json_match.group(1)

        # Find JSON object in response
        json_match = re.search(r"\{.*\}", content_to_parse, re.DOTALL)
        if json_match:
            content_to_parse = json_match.group(0)

        # Parse JSON
        try:
            key_info = json.loads(content_to_parse)
            return key_info
        except json.JSONDecodeError as e:
            print(f"✗ JSON parsing failed: {e}")
            print(f"Content to parse: {content_to_parse[:200]}...")

            # Try to fix common issues
            try:
                # Use the robust repair method
                print("  ⚠️ JSON parsing failed, attempting robust repair...")
                repaired_content = self.repair_json_string(content_to_parse)
                if repaired_content != content_to_parse:
                    key_info = json.loads(repaired_content)
                    print("  ✓ JSON fixed and parsed successfully")
                    return key_info
            except Exception as repair_error:
                print(f"  ✗ Repair failed: {repair_error}")

            # If all else fails, return a partial result with error info if possible,
            # or re-raise to be caught by the caller
            raise

    def repair_json_string(self, json_str: str) -> str:
        """
        Attempt to repair malformed JSON string.

        Handles:
        - Unterminated strings
        - Missing closing braces/brackets
        - Trailing commas
        - Truncated content
        - Bare control characters inside quoted strings
        """
        json_str = json_str.strip()

        # 1. Fix common trailing comma issues
        json_str = re.sub(r",\s*}", "}", json_str)
        json_str = re.sub(r",\s*]", "]", json_str)

        # 2. Escape bare control characters inside quoted strings so json.loads
        # can recover outputs that contain raw newlines in address-like fields.
        json_str = self._escape_control_chars_in_strings(json_str)

        # 3. Quote balancing
        # Count unescaped quotes
        quotes = re.findall(r'(?<!\\)"', json_str)
        if len(quotes) % 2 != 0:
            json_str += '"'

        # 4. Handle structure mismatches (User specific case: closing with ] instead of })
        # If we have excess ] and missing }, and it ends with ], swap it.
        open_braces = json_str.count("{")
        close_braces = json_str.count("}")
        open_brackets = json_str.count("[")
        close_brackets = json_str.count("]")

        if open_brackets < close_brackets and open_braces > close_braces:
            if json_str.endswith("]"):
                json_str = json_str[:-1] + "}"
                close_brackets -= 1
                close_braces += 1

        # 5. Standard balancing (add missing closures)
        if open_brackets > close_brackets:
            json_str += "]" * (open_brackets - close_brackets)

        if open_braces > close_braces:
            json_str += "}" * (open_braces - close_braces)

        return json_str

    @staticmethod
    def _escape_control_chars_in_strings(text: str) -> str:
        repaired: List[str] = []
        in_string = False
        escaped = False

        for char in text:
            if in_string:
                if escaped:
                    repaired.append(char)
                    escaped = False
                    continue

                if char == "\\":
                    repaired.append(char)
                    escaped = True
                    continue

                if char == '"':
                    repaired.append(char)
                    in_string = False
                    continue

                if char == "\n":
                    repaired.append("\\n")
                    continue
                if char == "\r":
                    repaired.append("\\r")
                    continue
                if char == "\t":
                    repaired.append("\\t")
                    continue
                if ord(char) < 0x20:
                    repaired.append(f"\\u{ord(char):04x}")
                    continue

                repaired.append(char)
                continue

            repaired.append(char)
            if char == '"':
                in_string = True

        return "".join(repaired)

    def _normalize_key(self, key: str) -> str:
        """
        Normalize a key for fuzzy matching.

        Args:
            key: Input key string

        Returns:
            Normalized key (lowercase, no accents, alphanumeric only)
        """
        # Lowercase
        key = key.lower()

        # Remove accents
        key = (
            unicodedata.normalize("NFKD", key).encode("ASCII", "ignore").decode("utf-8")
        )

        # Keep only alphanumeric
        key = re.sub(r"[^a-z0-9]", "", key)

        return key

    def post_process_json(self, key_info: Dict[str, Any]) -> Dict[str, Any]:
        """
        Clean and validate the extracted JSON.

        Handles:
        - Fuzzy key matching
        - Filtering unwanted keys (clean_json_output)
        - Filling missing keys with null (fill_missing_with_null)

        Args:
            key_info: Raw extracted JSON

        Returns:
            Processed JSON
        """
        # If no strict keys defined, return as is
        if not self.config.extraction_keys:
            return key_info

        processed_info = {}

        # Create a map of normalized target keys -> original target keys
        target_map = {self._normalize_key(k): k for k in self.config.extraction_keys}
        normalized_targets = list(target_map.keys())

        # 1. Fuzzy Matching and Filtering
        for key, value in key_info.items():
            normalized_key = self._normalize_key(key)

            # Check for exact normalized match first
            if normalized_key in target_map:
                canonical_key = target_map[normalized_key]
                processed_info[canonical_key] = value
                continue

            # If not exact match, try fuzzy match
            matches = difflib.get_close_matches(
                normalized_key, normalized_targets, n=1, cutoff=0.8
            )
            if matches:
                matched_normalized_key = matches[0]
                canonical_key = target_map[matched_normalized_key]
                print(
                    f"  ✓ Fuzzy match: '{key}' -> '{canonical_key}' (score: {difflib.SequenceMatcher(None, normalized_key, matched_normalized_key).ratio():.2f})"
                )
                processed_info[canonical_key] = value
                continue

            if not self.config.clean_json_output:
                # Keep unwanted keys if cleaning is disabled
                processed_info[key] = value

        # 2. Fill missing keys
        if self.config.fill_missing_with_null:
            for key in self.config.extraction_keys:
                if key not in processed_info:
                    print(f"  ⚠️ Key '{key}' missing, filling with null")
                    processed_info[key] = None

        return processed_info

    def process(self, markdown_content: str) -> KIEResult:
        """
        Process markdown content to extract key information.

        Args:
            markdown_content: Markdown content from the document

        Returns:
            KIEResult containing extraction result and training data
        """
        print(f"Extracting key information from document content...")

        # Track variables for error-path capture
        user_prompt = ""
        system_prompt = self.config.system_prompt or ""
        raw_response = None

        try:
            forced_user_prompt = self._build_forced_user_prompt(markdown_content)
            if forced_user_prompt is not None:
                print("\n📌 Using forced prompts for finetuned model")
                print("  • Skipping regex candidate extraction")
                print("  • Skipping dynamic prompt generation")

                # Step 1: Build user prompt using forced template/builder
                print("\n📝 Step 1: Building prompt (forced)")
                user_prompt = forced_user_prompt

                # Resolve system prompt (force_prompt may override)
                if self.config.force_prompt and "system_prompt" in self.config.force_prompt:
                    system_prompt = self.config.force_prompt["system_prompt"]

                attempts = max(1, int(self.config.max_retries) + 1)
                last_error = None
                key_info = None
                response_content = ""
                for attempt in range(attempts):
                    attempt_prompt = user_prompt
                    if attempt > 0:
                        print(
                            f"\n  ⚠️ Forced-prompt retry {attempt}/{attempts - 1} with strict JSON guard"
                        )
                        attempt_prompt = self._build_json_retry_prompt(user_prompt)
                    try:
                        key_info, raw_response, response_content = self._run_extraction_attempt(
                            attempt_prompt, step_offset=2
                        )
                        user_prompt = attempt_prompt
                        break
                    except Exception as exc:
                        last_error = exc
                        raw_response = raw_response
                        if attempt == attempts - 1:
                            raise
                if key_info is None and last_error is not None:
                    raise last_error

                # Step 5: Confidence classification
                print("\n🎯 Step 5: Confidence classification")
                confidence = (
                    classify_confidence(raw_response) if raw_response else "unknown"
                )
                key_info["confidence"] = confidence
                print(f"  • Confidence: {confidence}")

                conf_score, conf_label = _parse_confidence(confidence)

                print(f"✓ Extracted {len(key_info) - 1} fields successfully")
                return KIEResult(
                    key_info=key_info,
                    system_prompt=system_prompt,
                    full_user_prompt=user_prompt,
                    raw_llm_response=raw_response,
                    confidence_score=conf_score,
                    confidence_label=conf_label,
                )

            # Standard dynamic prompt flow
            # Step 1: Extract regex candidates (if patterns configured)
            print("\n📍 Step 1: Regex candidate extraction")
            candidates = self.extract_regex_candidates(markdown_content)

            # Step 2: Build user prompt
            print("\n📝 Step 2: Building prompt")
            user_prompt = self.build_user_prompt(markdown_content, candidates)

            # Step 3: Call LLM
            print("\n🤖 Step 3: LLM extraction")
            response_content, raw_response = self.call_llm(user_prompt)

            # Step 4: Parse response
            print("\n📦 Step 4: Parsing response")
            key_info = self.parse_json_response(response_content)

            # Step 5: Post-processing (Cleaning & Validation)
            print("\n✨ Step 5: Post-processing")
            key_info = self.post_process_json(key_info)

            # Step 6: Confidence classification
            print("\n🎯 Step 6: Confidence classification")
            confidence = (
                classify_confidence(raw_response) if raw_response else "unknown"
            )
            key_info["confidence"] = confidence
            print(f"  • Confidence: {confidence}")

            conf_score, conf_label = _parse_confidence(confidence)

            print(f"✓ Extracted {len(key_info) - 1} fields successfully")
            return KIEResult(
                key_info=key_info,
                system_prompt=system_prompt,
                full_user_prompt=user_prompt,
                raw_llm_response=raw_response,
                confidence_score=conf_score,
                confidence_label=conf_label,
            )

        except Exception as e:
            print(f"✗ Error extracting key information: {e}")
            return KIEResult(
                key_info={"error": str(e), "extraction_status": "failed"},
                system_prompt=system_prompt,
                full_user_prompt=user_prompt,
                raw_llm_response=raw_response,
            )
