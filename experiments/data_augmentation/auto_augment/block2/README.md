# Block 2 - Template Hardening and Semantic Review

Block 2 takes Block 1 output and upgrades templates into a cleaner downstream contract for Block 3.

Current responsibilities:

- recover GT placeholders still missing after Block 1
- add conservative non-GT placeholders through a deterministic structured sweep
- run cloud semantic review on obfuscated text
- rename and classify extras while protecting GT placeholders
- emit `template_v4.md`, `placeholder_map.json`, and audit artifacts

## Current Promoted Path

The current promoted MVP path is prune-first, not expansion-first.

Current defaults in code:

- `use_structured_extra_sweep = true`
- `use_local_extra_inference = false`
- `allow_review_extra_placeholders = false`
- `use_cloud_review = true`

So in the default flow:

1. Block 2 starts from Block 1 template output.
2. It tries to recover any missing GT placeholders.
3. It runs a deterministic structured extra sweep for dates, phones, emails, and anchored codes.
4. It runs cloud semantic review mainly to rename, classify, and add rules.
5. It does not let review expand the template with extra placeholders unless explicitly enabled.

This is different from the older LLM-first extra-inference path. That older path still exists behind flags, but it is not the preferred default for the current MVP.

## Privacy Boundary

Current intended privacy split:

- raw OCR text is used in the local missing-GT recovery path
- cloud review receives obfuscated template text and placeholder metadata, not raw GT values

## Run Flow

### Step A: export Block 1 results

```powershell
.\.venv\Scripts\python -m auto_augment.block2.export_block1_results `
  --corpora order,invoice,vehicle `
  --max-docs-per-corpus 1
```

This writes a `block1_results.json` file under:

`auto_augment/block1/artifacts/runs/block1_<timestamp>/`

### Step B: run Block 2

```powershell
.\.venv\Scripts\python -m auto_augment.block2 `
  --corpora order,invoice,vehicle `
  --max-docs-per-corpus 1 `
  --block1-results-path auto_augment\block1\artifacts\runs\block1_YYYYMMDDTHHMMSSZ\block1_results.json
```

If `--block1-results-path` is omitted, Block 2 resolves the latest Block 1 export automatically.

### Step C: inspect outputs

Each run is written to:

`auto_augment/block2/artifacts/runs/block2_<timestamp>/`

## Useful Command Profiles

Smoke run with no model calls:

```powershell
.\.venv\Scripts\python -m auto_augment.block2 `
  --corpora order,invoice,vehicle `
  --max-docs-per-corpus 1 `
  --no-llm
```

Disable cloud semantic review:

```powershell
.\.venv\Scripts\python -m auto_augment.block2 --disable-cloud-review
```

Use the older local extra-inference path:

```powershell
.\.venv\Scripts\python -m auto_augment.block2 --use-local-extra-inference --disable-structured-extra-sweep
```

Allow review to add extra placeholders:

```powershell
.\.venv\Scripts\python -m auto_augment.block2 --allow-review-extras
```

Skip report generation for faster iteration:

```powershell
.\.venv\Scripts\python -m auto_augment.block2 `
  --disable-quality-report `
  --disable-failure-analysis `
  --disable-template-comparison
```

## CLI Flags You Will Use Most

| Flag | Meaning |
| --- | --- |
| `--corpora` | Comma-separated corpora list |
| `--block1-results-path` | Explicit Block 1 export JSON |
| `--block1-run-dir` | Block 1 run directory alternative |
| `--max-docs-per-corpus` | Per-corpus cap for audit slices |
| `--chunk-chars` | Chunk size for model-facing stages |
| `--no-llm` | Disable model calls |
| `--disable-cloud-review` | Skip semantic review |
| `--disable-structured-extra-sweep` | Turn off deterministic extra detection |
| `--use-local-extra-inference` | Re-enable local LLM extra inference |
| `--allow-review-extras` | Let semantic review add new placeholders |
| `--disable-quality-report` | Skip benchmark/report outputs |
| `--disable-failure-analysis` | Skip failure slicing |
| `--disable-template-comparison` | Skip manual/block1/block2 comparison |

## Execution Order

Current production path:

`step01_io -> step02_obfuscation -> step03_ner -> step03_structured_extras -> step04_semantic_review -> step05_placeholder_map -> step06_metrics -> step08_pipeline`

Important note:

- `step03_ner.py` still contains the local missing-GT and local extra-inference logic
- `step03_structured_extras.py` is now the important deterministic extra-detection stage in the promoted path

## What Each Stage Does

### `step02_obfuscation`

- prepares obfuscated template state from Block 1 content
- protects already-known GT placeholders before review

### Missing-GT recovery

- tries to reinsert GT placeholders that Block 1 missed
- supports date-aware reinsertion for glued cases like `le03/01/2025`

### Structured extra sweep

- detects conservative non-GT candidates such as:
  - dates
  - phones
  - emails
  - anchored codes like `ICE`, `CNSS`, `R.C`, `I.F`, `PATENTE`, `OF`
- filters low-utility/static candidates

### Semantic review

- runs on obfuscated chunked template text
- can rename extras
- can add global rules
- protects GT placeholder names from mutation
- does not add extra placeholders in the promoted default path

### Placeholder map

`placeholder_map.json` now contains richer additive metadata, including:

- `generation_policy`
- `variability_class`
- `utility_score`
- `keep_static`
- `risk_flags`

GT placeholders remain stable extraction targets. Missing target keys are tracked separately and emitted as nullable downstream.

## How To Read Results

The `run_block2(config)` result returns:

- `summary`
- `results`
- `run_dir`

### Corpus summary metrics

Main fields under `summary["corpus_summaries"][corpus]`:

| Metric | Meaning |
| --- | --- |
| `gt_recall_pct` | GT key recall in final `template_v4` |
| `gt_non_null_total` | non-null GT keys counted for recall |
| `gt_nullable_excluded_total` | nullable GT keys excluded from non-null recall |
| `avg_extra_placeholders` | average number of non-GT placeholders retained |
| `avg_missing_gt_recovered_count` | average missing GT recoveries |
| `avg_manual_template_jaccard_pct` | overlap with manual templates |
| `avg_cloud_review_rename_count` | average number of review renames |
| `avg_cloud_review_extra_count` | review-added extras actually applied |

The null-aware fields matter: current headline recall is intended to stop penalizing truly nullable GT cases.

## Artifact Layout

Run directory shape:

```text
auto_augment/block2/artifacts/runs/block2_<timestamp>/
  run_manifest.json
  summary.json
  quality_report.json
  quality_report.html
  failure_slices.json
  failure_summary.json
  failure_report.html
  template_comparison.json
  template_comparison.html
  order/
    <doc_id>/
      template_v1.md
      template_v2.md
      template_v3.md
      template_v4.md
      placeholder_map.json
      result.json
```

### Top-level files

| File | Purpose |
| --- | --- |
| `run_manifest.json` | run config, prompt versions, and model routing |
| `summary.json` | corpus KPIs and report pointers |
| `quality_report.*` | provider/runtime and quality analytics |
| `failure_*` | failure slicing and summaries |
| `template_comparison.*` | manual vs Block 1 vs Block 2 comparison |

### Per-document files

| File | Purpose |
| --- | --- |
| `template_v1.md` | Block 1 input template |
| `template_v2.md` | after missing-GT recovery |
| `template_v3.md` | after extra-detection stage |
| `template_v4.md` | final template after review |
| `placeholder_map.json` | downstream placeholder contract |
| `result.json` | full trace, diagnostics, metrics |

## Model Routing

Current manifest routing:

- local semantic inference path: `lightning-ai/gpt-oss-20b`
- cloud review: `google/gemini-3-flash-preview`

In the promoted default path, the local extra-inference route is disabled unless explicitly requested.

## Scope Notes

- Block 2 does not generate synthetic filled values. That is Block 3.
- GT placeholder names are immutable and should not be semantically renamed.
- `vehicle` evaluation still has special handling because it is the hardest corpus and includes historically awkward baseline/template conditions.
