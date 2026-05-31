from __future__ import annotations

import datetime
import importlib
import math
import random
import re
import string
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from auto_augment.block3.step_pipeline.contracts import (
    FactorySpec,
    GenerationTier,
    PlaceholderEntry,
    SandboxPolicy,
)
from auto_augment.block3.step_pipeline.json_parsing import extract_code_block
from auto_augment.block3.step_pipeline.llm_clients import LightningChatClient, LLMCallMeta
from auto_augment.block3.step_pipeline.prompting import load_prompt


STRICT_ALLOWED_MODULES = {
    "random": random,
    "datetime": datetime,
    "string": string,
    "math": math,
    "re": re,
}

DIRECT_IMPORT_DENYLIST = {
    "os",
    "pathlib",
    "subprocess",
    "shutil",
    "socket",
    "requests",
    "urllib",
    "http",
    "ftplib",
    "webbrowser",
    "tempfile",
    "glob",
    "aiohttp",
    "asyncio.subprocess",
}

BLOCKED_GLOBAL_NAMES = {
    "open",
    "input",
    "eval",
    "exec",
    "compile",
    "__import__",
    "globals",
    "locals",
    "help",
    "breakpoint",
}

SANDBOX_SAFE_BUILTINS = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "chr": chr,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "Exception": Exception,
    "filter": filter,
    "float": float,
    "format": format,
    "frozenset": frozenset,
    "hasattr": hasattr,
    "hash": hash,
    "hex": hex,
    "int": int,
    "isinstance": isinstance,
    "issubclass": issubclass,
    "iter": iter,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "next": next,
    "oct": oct,
    "ord": ord,
    "pow": pow,
    "print": print,
    "range": range,
    "repr": repr,
    "reversed": reversed,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "type": type,
    "ValueError": ValueError,
    "zip": zip,
}


class SandboxError(Exception):
    """Raised when sandbox execution fails."""


def _is_denied_import(name: str) -> bool:
    top_level = name.split(".", 1)[0]
    return name in DIRECT_IMPORT_DENYLIST or top_level in DIRECT_IMPORT_DENYLIST


def _restricted_import(
    name: str,
    globals_dict: Optional[Dict[str, Any]] = None,
    locals_dict: Optional[Dict[str, Any]] = None,
    fromlist: tuple[Any, ...] = (),
    level: int = 0,
    *,
    sandbox_policy: str,
):
    """Import hook for sandbox code."""
    if sandbox_policy == SandboxPolicy.STRICT.value:
        if name in STRICT_ALLOWED_MODULES:
            return STRICT_ALLOWED_MODULES[name]
        raise ImportError(f"Import of '{name}' is not allowed in strict sandbox")

    caller_name = (globals_dict or {}).get("__name__", "__sandbox__")
    if caller_name == "__sandbox__" and _is_denied_import(name):
        raise ImportError(f"Import of '{name}' is not allowed in sandbox")
    return importlib.__import__(name, globals_dict, locals_dict, fromlist, level)


def _make_sandbox_namespace(*, sandbox_policy: str) -> Dict[str, Any]:
    """Create a restricted namespace for code execution."""
    builtins = dict(SANDBOX_SAFE_BUILTINS)
    builtins["__import__"] = (
        lambda name, globals=None, locals=None, fromlist=(), level=0: _restricted_import(
            name,
            globals,
            locals,
            fromlist,
            level,
            sandbox_policy=sandbox_policy,
        )
    )
    namespace: Dict[str, Any] = {
        "__builtins__": builtins,
        "__name__": "__sandbox__",
    }
    if sandbox_policy == SandboxPolicy.STRICT.value:
        namespace.update(STRICT_ALLOWED_MODULES)
    return namespace


def _validate_code_safety(code: str) -> None:
    dangerous_patterns = [
        r"\bopen\s*\(",
        r"\beval\s*\(",
        r"\bexec\s*\(",
        r"\bcompile\s*\(",
        r"\bglobals\s*\(",
        r"\blocals\s*\(",
        r"\bbreakpoint\s*\(",
        r"\binput\s*\(",
    ]
    for pattern in dangerous_patterns:
        if re.search(pattern, code):
            raise SandboxError(
                f"Dangerous pattern detected in generated code: {pattern}"
            )

    for blocked_name in BLOCKED_GLOBAL_NAMES:
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(blocked_name)}(?![A-Za-z0-9_])", code):
            if blocked_name == "__import__":
                raise SandboxError("Direct __import__ usage is not allowed in sandbox")


def execute_in_sandbox(
    code: str,
    *,
    timeout_s: int = 5,
    sandbox_policy: str = SandboxPolicy.MOSTLY_OPEN.value,
) -> Any:
    """Execute LLM-generated Python code in a restricted sandbox."""
    _validate_code_safety(code)
    namespace = _make_sandbox_namespace(sandbox_policy=sandbox_policy)
    result_container: Dict[str, Any] = {"result": None, "error": None}

    def _run() -> None:
        try:
            exec(code, namespace)  # noqa: S102
            if "generate" not in namespace:
                result_container["error"] = SandboxError(
                    "Generated code must define a 'generate()' function"
                )
                return
            result_container["result"] = namespace["generate"]()
        except Exception as exc:
            result_container["error"] = SandboxError(
                f"Sandbox execution failed: {type(exc).__name__}: {exc}"
            )

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    thread.join(timeout=timeout_s)

    if thread.is_alive():
        raise SandboxError(f"Sandbox execution timed out after {timeout_s}s")

    if result_container["error"] is not None:
        raise result_container["error"]

    return result_container["result"]


def validate_sandbox_output(
    result: Any,
    *,
    expected_keys: Optional[List[str]] = None,
) -> bool:
    """Validate that the sandbox output is usable."""
    if result is None:
        return False
    if expected_keys:
        if not isinstance(result, dict):
            return False
        return all(key in result for key in expected_keys)
    return isinstance(result, (str, int, float, dict, list))


def build_code_gen_prompt(
    entries: Dict[str, PlaceholderEntry],
    *,
    prompt_template: str,
    group_rules: Optional[List[str]] = None,
    sandbox_policy: str = SandboxPolicy.MOSTLY_OPEN.value,
) -> str:
    """Build a prompt asking the LLM to generate a Python factory function."""
    placeholders_desc = []
    for name, entry in entries.items():
        desc = (
            f"  - name: {name}\n"
            f"    type: {entry.value_type}\n"
            f"    description: {entry.description}\n"
            f"    canonical_value: {entry.canonical_value}\n"
            f"    placeholder_rules: {entry.rules}\n"
        )
        placeholders_desc.append(desc)

    all_names = list(entries.keys())
    shared_rules = group_rules or []
    group_block = "\n".join(placeholders_desc)
    if shared_rules:
        group_block += "\nShared group rules:\n" + "\n".join(
            f"  - {rule}" for rule in shared_rules
        )

    if sandbox_policy == SandboxPolicy.STRICT.value:
        allowed_imports = ", ".join(sorted(STRICT_ALLOWED_MODULES.keys()))
    else:
        allowed_imports = (
            "Any import available in the local .venv except blocked filesystem, "
            "process, or network modules"
        )

    return (
        prompt_template
        .replace("{{PLACEHOLDER_GROUP}}", group_block)
        .replace("{{PLACEHOLDER_NAMES}}", str(all_names))
        .replace("{{ALLOWED_IMPORTS}}", allowed_imports)
    )


def generate_code_factory(
    entries: Dict[str, PlaceholderEntry],
    *,
    client: LightningChatClient,
    model: str,
    prompt_path: Path,
    sandbox_policy: str = SandboxPolicy.MOSTLY_OPEN.value,
    group_rules: Optional[List[str]] = None,
    linked_group_name: Optional[str] = None,
    sandbox_timeout_s: int = 5,
    max_retries: int = 2,
    n_samples: int = 50,
) -> tuple[FactorySpec, Optional[LLMCallMeta]]:
    """Generate a Python factory function via LLM and validate in sandbox."""
    prompt_template = load_prompt(prompt_path)
    prompt = build_code_gen_prompt(
        entries,
        prompt_template=prompt_template,
        group_rules=group_rules,
        sandbox_policy=sandbox_policy,
    )

    primary_name = list(entries.keys())[0]
    linked_names = list(entries.keys())

    response_text, meta = client.chat_with_model(model, prompt)
    code = extract_code_block(response_text)

    if not code:
        return _create_fallback_factory(
            entries,
            linked_group_name=linked_group_name,
        ), meta

    for attempt in range(max_retries + 1):
        try:
            result = execute_in_sandbox(
                code,
                timeout_s=sandbox_timeout_s,
                sandbox_policy=sandbox_policy,
            )
            valid = validate_sandbox_output(result, expected_keys=linked_names)
            if valid:
                values = []
                for _ in range(n_samples):
                    sample = execute_in_sandbox(
                        code,
                        timeout_s=sandbox_timeout_s,
                        sandbox_policy=sandbox_policy,
                    )
                    values.append(sample)

                factory = FactorySpec(
                    placeholder_name=primary_name,
                    tier=GenerationTier.CODE_GEN,
                    value_type=entries[primary_name].value_type,
                    values=values,
                    code=code,
                    linked_placeholders=linked_names,
                    linked_group_name=linked_group_name,
                    model_used=model,
                    generation_note=(
                        f"LLM-generated Python factory via {model} "
                        f"({n_samples} pre-generated samples)"
                    ),
                )
                return factory, meta
        except SandboxError:
            if attempt < max_retries:
                continue

    return _create_fallback_factory(
        entries,
        linked_group_name=linked_group_name,
    ), meta


def _create_fallback_factory(
    entries: Dict[str, PlaceholderEntry],
    *,
    linked_group_name: Optional[str] = None,
) -> FactorySpec:
    """Create a minimal fallback factory using canonical values."""
    primary_name = list(entries.keys())[0]
    values = []
    sample = {
        name: (
            str(entry.canonical_value)
            if entry.canonical_value is not None
            else name
        )
        for name, entry in entries.items()
    }
    if sample:
        values = [sample]

    return FactorySpec(
        placeholder_name=primary_name,
        tier=GenerationTier.CODE_GEN,
        value_type=entries[primary_name].value_type,
        values=values,
        linked_placeholders=list(entries.keys()),
        linked_group_name=linked_group_name,
        generation_note="Fallback factory (sandbox execution failed)",
        fallback_used=True,
    )


def generate_code_factories_batch(
    groups: Dict[str, Dict[str, Any]],
    *,
    client: LightningChatClient,
    model: str,
    prompt_path: Path,
    sandbox_policy: str = SandboxPolicy.MOSTLY_OPEN.value,
    sandbox_timeout_s: int = 5,
    max_retries: int = 2,
    verbose: bool = True,
) -> tuple[Dict[str, FactorySpec], list[LLMCallMeta]]:
    """Generate code factories for multiple linked placeholder groups."""
    factories: Dict[str, FactorySpec] = {}
    metas: list[LLMCallMeta] = []

    for group_name, group_data in groups.items():
        entries = group_data["entries"]
        group_rules = group_data.get("rules", [])
        if verbose:
            names = list(entries.keys())
            print(
                f"  [codegen] generating Python factory for group "
                f"'{group_name}' (placeholders: {names})",
                flush=True,
            )
        try:
            factory, meta = generate_code_factory(
                entries,
                client=client,
                model=model,
                prompt_path=prompt_path,
                sandbox_policy=sandbox_policy,
                group_rules=group_rules,
                linked_group_name=group_name,
                sandbox_timeout_s=sandbox_timeout_s,
                max_retries=max_retries,
            )
            factories[group_name] = factory
            if meta:
                metas.append(meta)
            if verbose:
                status = "OK" if not factory.fallback_used else "FALLBACK"
                print(
                    f"  [codegen] '{group_name}' -> {status} "
                    f"({len(factory.values)} samples)",
                    flush=True,
                )
        except Exception as exc:
            if verbose:
                print(f"  [codegen] '{group_name}' FAILED: {exc}", flush=True)
            factories[group_name] = _create_fallback_factory(
                entries,
                linked_group_name=group_name,
            )

    return factories, metas
