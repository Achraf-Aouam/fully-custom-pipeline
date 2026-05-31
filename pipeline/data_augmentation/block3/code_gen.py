from __future__ import annotations

import multiprocessing
import multiprocessing.queues
import queue as _stdqueue
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pipeline.data_augmentation.block3.contracts import (
    FactorySpec,
    GenerationTier,
    PlaceholderEntry,
    SandboxPolicy,
)
from pipeline.data_augmentation.llm_client import LLMClient
from pipeline.data_augmentation.json_utils import extract_code_block
from pipeline.data_augmentation.prompt_utils import load_prompt


# Modules allowed in STRICT mode
STRICT_ALLOWED = {"random", "datetime", "string", "math", "re"}

# Modules blocked in MOSTLY_OPEN mode
MOSTLY_OPEN_BLOCKED = {
    "os", "pathlib", "subprocess", "socket", "requests", "urllib",
    "http", "ftplib", "smtplib", "shutil", "tempfile", "glob",
    "signal", "ctypes", "multiprocessing", "threading",
}

DANGEROUS_BUILTINS = {"open", "eval", "exec", "compile", "input", "__import__"}


def _validate_code_safety(code: str) -> Optional[str]:
    for pattern in DANGEROUS_BUILTINS:
        if re.search(rf"\b{pattern}\s*\(", code):
            return f"Blocked: code uses dangerous builtin '{pattern}'"
    return None


def _restricted_import(name: str, policy: SandboxPolicy, *args, **kwargs):
    if policy == SandboxPolicy.STRICT:
        if name.split(".")[0] not in STRICT_ALLOWED:
            raise ImportError(f"Module '{name}' is not allowed in strict sandbox")
    else:
        if name.split(".")[0] in MOSTLY_OPEN_BLOCKED:
            raise ImportError(f"Module '{name}' is blocked in sandbox")
    return __builtins__["__import__"](name, *args, **kwargs) if isinstance(__builtins__, dict) else __import__(name, *args, **kwargs)


def _make_sandbox_namespace(policy: SandboxPolicy) -> Dict[str, Any]:
    import builtins
    safe_builtins = {
        k: v for k, v in vars(builtins).items()
        if k not in DANGEROUS_BUILTINS and not k.startswith("_")
    }
    safe_builtins["__import__"] = lambda name, *a, **kw: _restricted_import(name, policy, *a, **kw)
    safe_builtins["__builtins__"] = safe_builtins
    return {"__builtins__": safe_builtins}


def _sandbox_worker(
    code: str,
    policy_value: str,
    n_samples: int,
    out_q: "multiprocessing.Queue",
) -> None:
    """Module-level worker for the subprocess sandbox. Must stay at module scope for pickling."""
    try:
        from pipeline.data_augmentation.block3.contracts import SandboxPolicy
        policy = SandboxPolicy(policy_value)
        namespace = _make_sandbox_namespace(policy)
        exec(code, namespace)

        # Extract only serializable data — function/module objects cannot
        # cross the Queue (pickling silently fails in the feeder thread).
        if "generate" in namespace and callable(namespace["generate"]):
            samples = [namespace["generate"]() for _ in range(n_samples)]
            out_q.put(("ok", {"kind": "generate_fn", "samples": samples}))
        elif "values" in namespace:
            out_q.put(("ok", {"kind": "values_list", "values": namespace["values"]}))
        else:
            public = [k for k in namespace if not k.startswith("_") and k != "__builtins__"]
            out_q.put(("ok", {"kind": "unrecognized", "keys": public}))
    except Exception as exc:
        out_q.put(("err", repr(exc)))


def execute_in_sandbox(
    code: str,
    *,
    policy: SandboxPolicy = SandboxPolicy.MOSTLY_OPEN,
    timeout_s: int = 10,
    n_samples: int = 20,
) -> Dict[str, Any]:
    safety_issue = _validate_code_safety(code)
    if safety_issue:
        raise RuntimeError(safety_issue)

    ctx = multiprocessing.get_context("spawn")
    out_q: multiprocessing.Queue = ctx.Queue()

    process = ctx.Process(
        target=_sandbox_worker,
        args=(code, policy.value, n_samples, out_q),
    )
    process.start()

    # Drain the queue FIRST, then join. If we joined first, the child's Queue
    # feeder thread would keep the child alive until the parent consumed the
    # pipe — a classic Windows spawn deadlock.
    try:
        tag, payload = out_q.get(timeout=timeout_s)
    except _stdqueue.Empty:
        if process.is_alive():
            process.terminate()
        process.join()
        raise TimeoutError(f"Code execution exceeded {timeout_s}s timeout")

    process.join(timeout=5)
    if process.is_alive():
        process.terminate()
        process.join()

    if tag == "ok":
        return payload
    raise RuntimeError(f"Sandbox execution failed: {payload}")


def build_code_gen_prompt(
    linked_entries: Dict[str, PlaceholderEntry],
    *,
    prompt_template: str,
    global_rules: List[str],
    n_samples: int = 50,
) -> str:
    placeholders_desc = []
    for name, entry in linked_entries.items():
        placeholders_desc.append(
            f"- {name}: type={entry.value_type}, "
            f'description="{entry.description}", '
            f"canonical_value=\"{entry.canonical_value}\", "
            f"rules={entry.rules}"
        )

    prompt = prompt_template.replace("{{PLACEHOLDERS}}", "\n".join(placeholders_desc))
    prompt = prompt.replace("{{GLOBAL_RULES}}", "\n".join(global_rules) if global_rules else "None")
    prompt = prompt.replace("{{N_SAMPLES}}", str(n_samples))
    return prompt


def generate_code_factory(
    linked_entries: Dict[str, PlaceholderEntry],
    *,
    group_name: str,
    client: LLMClient,
    model: str,
    prompt_path: Path,
    global_rules: List[str],
    sandbox_policy: SandboxPolicy = SandboxPolicy.MOSTLY_OPEN,
    sandbox_timeout_s: int = 10,
    max_retries: int = 2,
    debug_dir: Optional[Path] = None,
    n_samples: int = 50,
) -> Tuple[Dict[str, FactorySpec], Dict[str, Any]]:
    prompt_template = load_prompt(prompt_path)
    prompt = build_code_gen_prompt(
        linked_entries, prompt_template=prompt_template, global_rules=global_rules,
        n_samples=n_samples,
    )

    names = list(linked_entries.keys())
    print(
        f"           CodeGen [{group_name}]  placeholders: {names}",
        flush=True,
    )

    attempt_records: List[Dict[str, Any]] = []
    last_error = ""

    for attempt in range(max_retries + 1):
        attempt_record: Dict[str, Any] = {"attempt": attempt + 1}
        try:
            response_text, meta = client.chat_with_model(model, prompt)
            code = extract_code_block(response_text)
            code_preview = "\n".join(f"             | {l}" for l in code.strip().splitlines()[:5])
            print(f"             code ({len(code.splitlines())} lines):\n{code_preview}", flush=True)
            attempt_record.update({
                "elapsed_s": round(meta.elapsed_s, 3),
                "prompt_chars": meta.prompt_chars,
                "response_chars": meta.response_chars,
            })

            # Save generated code for debugging
            if debug_dir:
                debug_dir.mkdir(parents=True, exist_ok=True)
                code_file = debug_dir / f"{group_name}_attempt{attempt + 1}.py"
                code_file.write_text(code, encoding="utf-8")
                print(f"             [debug] code saved to {code_file}", flush=True)

            result = execute_in_sandbox(
                code, policy=sandbox_policy, timeout_s=sandbox_timeout_s,
                n_samples=n_samples,
            )

            kind = result.get("kind")

            if kind == "generate_fn":
                samples = result["samples"]
                factories: Dict[str, FactorySpec] = {}
                for name in names:
                    values = [s.get(name, "") if isinstance(s, dict) else s for s in samples]
                    factories[name] = FactorySpec(
                        placeholder_name=name,
                        tier=GenerationTier.CODE_GEN,
                        value_type=linked_entries[name].value_type,
                        values=values,
                        code=code,
                        linked_placeholders=names,
                        linked_group_name=group_name,
                        model_used=model,
                        generation_note=f"Code-gen linked factory (attempt {attempt + 1})",
                    )
                attempt_record["result_kind"] = "generate_fn"
                attempt_records.append(attempt_record)
                for name, factory in factories.items():
                    print(
                        f"             -> [{name}] sandbox OK (generate_fn)"
                        f"  {len(factory.values)} samples"
                        f"  preview: {factory.values[:3]}",
                        flush=True,
                    )
                return factories, {
                    "attempt_count": len(attempt_records),
                    "attempts": attempt_records,
                    "fallback_reason": None,
                }

            if kind == "values_list":
                raw_values = result["values"]
                if isinstance(raw_values, list):
                    factories = {}
                    for name in names:
                        values = [
                            v.get(name, "") if isinstance(v, dict) else v
                            for v in raw_values
                        ]
                        factories[name] = FactorySpec(
                            placeholder_name=name,
                            tier=GenerationTier.CODE_GEN,
                            value_type=linked_entries[name].value_type,
                            values=values,
                            code=code,
                            linked_placeholders=names,
                            linked_group_name=group_name,
                            model_used=model,
                            generation_note=f"Code-gen linked factory (attempt {attempt + 1})",
                        )
                    attempt_record["result_kind"] = "values_list"
                    attempt_records.append(attempt_record)
                    for name, factory in factories.items():
                        print(
                            f"             -> [{name}] sandbox OK (values_list)"
                            f"  {len(factory.values)} samples"
                            f"  preview: {factory.values[:3]}",
                            flush=True,
                        )
                    return factories, {
                        "attempt_count": len(attempt_records),
                        "attempts": attempt_records,
                        "fallback_reason": None,
                    }

            # Sandbox returned neither generate_fn nor values_list
            rejection_reason = (
                "result has 'values' key but it is not a list"
                if kind == "values_list"
                else f"unrecognized sandbox output kind: {kind}, keys: {result.get('keys', [])}"
            )
            attempt_record["result_kind"] = "unrecognized_output"
            attempt_record["rejection_reason"] = rejection_reason
            attempt_records.append(attempt_record)
            last_error = rejection_reason

        except Exception as exc:
            last_error = str(exc)
            attempt_record["error"] = last_error
            attempt_records.append(attempt_record)
            print(
                f"             ! attempt {attempt + 1} failed: {last_error[:160]}",
                flush=True,
            )
            if attempt >= max_retries:
                break

    # Fallback: return passthrough factories using canonical values
    print(f"             ! codegen fallback (canonical values): {last_error[:120]}", flush=True)
    factories = {}
    for name, entry in linked_entries.items():
        factories[name] = FactorySpec(
            placeholder_name=name,
            tier=GenerationTier.CODE_GEN,
            value_type=entry.value_type,
            values=[entry.canonical_value or name],
            linked_placeholders=names,
            linked_group_name=group_name,
            model_used=model,
            generation_note="Code-gen fallback: using canonical values",
            fallback_used=True,
        )
    return factories, {
        "attempt_count": len(attempt_records),
        "attempts": attempt_records,
        "fallback_reason": last_error or "codegen_fallback",
    }
