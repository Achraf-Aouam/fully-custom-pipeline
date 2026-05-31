# Block 3 - Factory Generation, Filling, and Validation

Block 3 turns Block 1 or Block 2 skeletons into filled synthetic training examples.

Current jobs:

- classify placeholders into generation tiers
- build hardcoded, bag-of-words, codegen, or passthrough factories
- fill templates repeatedly
- sanitize known malformed template residue before fill
- validate final rendered text after fill
- quarantine bad samples
- emit per-doc artifacts and run-level `dataset.jsonl`

## Inputs and Outputs

### Inputs

Primary input is Block 2:

- `template_v4.md`
- `placeholder_map.json`

Optional input is Block 1:

- `block1_results.json`

Block 2 skeletons contain:

- GT placeholders
- non-GT placeholders
- placeholder rules
- global skeleton rules

Block 1 skeletons are GT-only and are loaded into a simpler compatibility shape when `--include-block1-skeletons` is used.

### Outputs

Each run writes a timestamped directory under:

```text
auto_augment/block3/artifacts/runs/block3_<timestamp>_<millis>/
```

Typical contents:

```text
run_manifest.json
summary.json
dataset.jsonl
<corpus>/
  <doc_id>_<source>/
    factories.json
    tier_assignments.json
    samples.jsonl
    sample_0_filled.md
    sample_0_gt.json
    sample_0_meta.json
    sample_1_filled.md
    sample_1_gt.json
    sample_1_meta.json
    result.json
```

Important current behavior:

- all configured samples now get sidecar files
- quarantined samples are excluded from `samples.jsonl` and `dataset.jsonl`
- per-sample metadata includes validation and quarantine details

## Quick Start

Standard run:

```powershell
.\.venv\Scripts\python -m auto_augment.block3 `
  --corpora order,invoice,vehicle `
  --samples-per-skeleton 10
```

Fast smoke run:

```powershell
.\.venv\Scripts\python -m auto_augment.block3 `
  --corpora order `
  --max-docs-per-corpus 1 `
  --samples-per-skeleton 2
```

No-LLM run:

```powershell
.\.venv\Scripts\python -m auto_augment.block3 `
  --corpora order,invoice,vehicle `
  --samples-per-skeleton 5 `
  --no-llm
```

Include Block 1 skeletons too:

```powershell
.\.venv\Scripts\python -m auto_augment.block3 `
  --include-block1-skeletons `
  --samples-per-skeleton 5
```

Use Gemini Flash for bag-of-words:

```powershell
.\.venv\Scripts\python -m auto_augment.block3 `
  --bow-model google/gemini-3-flash-preview
```

## CLI Defaults

Current defaults from code:

- bag-of-words model: `lightning-ai/gpt-oss-20b`
- codegen model: `google/gemini-3.1-pro-preview`
- sandbox policy: `mostly_open`

Useful flags:

| Flag | Meaning |
| --- | --- |
| `--corpora` | comma-separated corpus list |
| `--block2-run-dir` | explicit Block 2 run directory |
| `--block1-run-dir` | explicit Block 1 run directory |
| `--include-block1-skeletons` | also consume Block 1 skeletons |
| `--samples-per-skeleton` | number of samples per skeleton |
| `--max-docs-per-corpus` | cap loaded docs |
| `--bow-model` | bag-of-words model |
| `--codegen-model` | codegen model |
| `--sandbox-policy` | `mostly_open` or `strict` |
| `--no-llm` | disable live model calls |
| `--no-cache` | disable factory cache |
| `--no-write-artifacts` | run without artifact output |

## Mental Model

Think of Block 3 as:

`load skeletons -> triage -> build factories -> fill -> validate -> quarantine if needed -> emit`

The important design choice is still factory-first generation. Block 3 does not normally call a model per placeholder occurrence during filling. It builds reusable factories first, then samples from them.

## Generation Tiers

### `hardcoded`

Used for structured values that are cheap and reliable to generate locally.

Common examples:

- dates
- phones
- emails
- postal-like values
- many code-like identifiers
- numeric/monetary fields

### `bag_of_words`

Used for semantically rich values where a generated list is enough.

Common examples:

- organizations
- person-like names
- brands
- products
- locations
- addresses
- generic free-text fields

### `code_gen`

Used for linked or constrained groups.

Common examples:

- arithmetic relationships
- before/after temporal relationships
- equality or coupled field logic

### `passthrough`

Used for fields that should currently keep canonical values directly.

This is now used for amount-in-words / literal-amount style families rather than routing them through a bad generator.

## Current Triage Behavior

Main tiering is still heuristic-first.

Recent hardening improvements include:

- ID/admin-code families now route before generic money-like heuristics
- percentage families have dedicated precedence
- amount-in-words families now route to passthrough
- linked placeholders are promoted to codegen through placeholder rules and global rules

The optional LLM re-router still exists in code, but the main pipeline remains heuristic-led.

## Sandbox Model

Sandbox execution lives in `step05_code_gen.py`.

### `mostly_open`

Default policy.

Allows:

- normal stdlib imports
- local `.venv` imports

Blocks:

- `os`
- `pathlib`
- `subprocess`
- `socket`
- `requests`
- `urllib`
- several other filesystem/process/network modules
- dangerous builtins like `open`, `eval`, `exec`, `compile`, `input`, and direct `__import__`

### `strict`

Allows only:

- `random`
- `datetime`
- `string`
- `math`
- `re`

### Important limitation

The codegen prompt does not get full document context. It gets placeholder names, types, descriptions, canonical values, and rules for the linked group. That is enough for arithmetic and constrained logic, but not full semantic grounding.

## Validation and Quarantine

This is the biggest practical change from the older documented state.

Current pipeline behavior:

1. sanitize known malformed duplicated placeholder suffixes before fill
2. validate the sanitized template before fill
3. fill the template
4. validate final rendered text for:
   - brace residue
   - leftover placeholders
   - known text-quality warnings
5. quarantine samples that fail validation

Per-sample metadata now includes:

- `brace_residue_count`
- `leftover_placeholder_count`
- `text_quality_warnings`
- `render_validation`
- `prefill_template_valid`
- `prefill_repair_count`
- `quarantined`
- `quarantine_reason`

Quarantined samples are still inspectable in sidecars, but they are not included in emitted dataset rows.

## Fill Behavior

Current fill order:

1. resolve linked codegen groups
2. resolve remaining placeholders
3. replace placeholders in template text
4. build GT JSON from GT placeholders only
5. add `missing_target_keys` as `null`

Important current limitations:

- `consistent=false` still means one random value per sample, not true per-occurrence variation
- there is still no canonical-to-surface renderer layer
- there is still no OCR noise layer in the current Block 3 implementation

## Artifact Layout and Debugging

Most useful files during debugging:

- `run_manifest.json`
- `summary.json`
- `factories.json`
- `tier_assignments.json`
- `result.json`
- `sample_i_filled.md`
- `sample_i_gt.json`
- `sample_i_meta.json`

`factories.json` provenance now helps answer:

- which tier built this factory
- which model was requested
- whether cache was used
- whether fallback was used
- which linked group/rules shaped the factory

## Current Spec Drift

The pipeline is cleaner now, but still not fully aligned with the long spec.

Still missing:

- canonical-to-surface rendering
- OCR noise application after rendering
- true per-occurrence variation for variable placeholders

So Block 3 is now much better hardened, but still not yet the full spec-described realism layer.

## Testing

Run the checked-in suite with:

```powershell
.\.venv\Scripts\python -m unittest auto_augment.block3.tests.test_block3 -v
```

The suite now covers clean-workspace behavior better than before and no longer depends on historical artifact directories for the core CLI regression path.

## Practical Extension Guide

To add or improve a local structured family:

- update `step02_triage.py`
- update `step03_hardcoded_factories.py`
- add tests

To improve bag-of-words quality:

- update prompts in `auto_augment/block3/prompts/`
- update `step04_bag_of_words.py`
- consider improving upstream typing in Block 2

To improve linked generation:

- update placeholder reference extraction in `step02_triage.py`
- update group construction in `step08_pipeline.py`
- update prompt design in `step05_code_gen.py`

To improve emitted quality gates:

- update `step07_validation.py`
- update `step08_pipeline.py`

## Bottom Line

Current Block 3 is best described as:

- factory-first
- validation-aware
- quarantine-capable
- still heuristic-heavy
- much safer than the older April 1 state
- not yet the final spec-complete realism engine
