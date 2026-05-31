# Auto Augment

`auto_augment/` is the current augmentation pipeline in this repo.

The pipeline is organized as three blocks:

- `block1`: deterministic GT-to-OCR alignment and baseline template reconstruction
- `block2`: template hardening, missing-GT recovery, structured extra detection, and semantic review
- `block3`: factory generation, filling, validation, quarantine, and dataset emission

The intended execution order is:

`Block 1 -> Block 2 -> Block 3`

## Current State

As of the April 2, 2026 hardening pass, this is a usable research MVP with much better robustness than the earlier April 1 audited state.

What improved recently:

- Block 2 now defaults to a prune-first path:
  structured extra sweep on, local extra inference off, review-added extras off
- Block 2 metrics are null-aware for nullable GT cases
- Block 3 now sanitizes known malformed placeholder residue before fill
- Block 3 validates final text quality after fill
- Block 3 quarantines bad samples instead of always emitting them
- Block 3 now writes full per-sample sidecars for all configured samples

What is still unfinished:

- no canonical-to-surface rendering layer yet
- no OCR noise layer yet in the current Block 3 path
- `consistent=false` is still per-sample randomness, not true per-occurrence variation
- `vehicle` remains the hardest corpus and best stress test

## What Each Block Does

### Block 1

Block 1 starts from raw OCR markdown plus GT JSON and tries to align GT values back into the source text.

Its role:

- find GT values in noisy OCR text
- reconstruct a placeholdered baseline template
- produce matching diagnostics and evaluation metrics
- export a structured `block1_results.json` bundle for downstream use

Current read:

- strong deterministic base
- best on `order`
- improved on `invoice` and `vehicle`, but still not perfect on the hardest OCR cases

### Block 2

Block 2 consumes Block 1 output and upgrades the template.

Its role:

- recover GT placeholders still missing after Block 1
- add useful non-GT placeholders conservatively
- run cloud semantic review on obfuscated text
- rename/classify extras while protecting GT keys
- emit `template_v4.md`, `placeholder_map.json`, and evaluation reports

Current promoted path:

- structured extra sweep enabled
- local extra inference disabled by default
- cloud review enabled
- review-added extra placeholders disabled by default

That means Block 2 is now much less expansion-oriented than the older LLM-first path. Its main job is to keep templates useful while avoiding low-value extras that only create downstream generation burden.

### Block 3

Block 3 turns skeletons into synthetic training examples.

Its role:

- classify placeholders into generation tiers
- build hardcoded, bag-of-words, codegen, or passthrough factories
- fill templates repeatedly
- validate rendered text
- quarantine bad samples
- emit filled markdown plus GT JSON pairs and run-level `dataset.jsonl`

Current read:

- operational and much cleaner than the earlier audited state
- linked arithmetic/codegen is useful
- validation and quarantine now prevent several previously known brace-residue failures from being emitted
- still not yet spec-complete on rendering realism

## Model Usage

Current model routing in the codebase:

- Block 2 cloud semantic review: `google/gemini-3-flash-preview`
- Block 2 local semantic inference path when enabled: `lightning-ai/gpt-oss-20b`
- Block 3 bag-of-words default: `lightning-ai/gpt-oss-20b`
- Block 3 codegen default: `google/gemini-3.1-pro-preview`

The April 2 experiment workspace also includes direct model-comparison runs for Block 3 using:

- `lightning-ai/gpt-oss-20b`
- `google/gemini-3-flash-preview`
- `google/gemini-3.1-pro-preview`

## MVP Assessment

This project is currently a hardened research MVP, not a production-ready synthetic data platform.

Why it is already useful:

- the full three-block flow runs end to end
- the system now emits enough diagnostics and artifacts to debug failures quickly
- quality is much better than the older April 1 baseline
- known malformed-template cases are now repaired or quarantined instead of silently leaking through

Why it is not yet production-ready:

- rendering realism is still incomplete
- OCR noise is still missing from the current Block 3 implementation
- some generation behavior is still heuristic-heavy
- large-scale retraining use still needs more spec alignment and quality gating confidence

## Recommended Read Order

If you are onboarding into the current codebase, read in this order:

1. `auto_augment/block1/README.md`
2. `auto_augment/block2/README.md`
3. `auto_augment/block3/README.md`
4. `docs/reports/mvp_hardening_implementation_report_2026-04-02.md`
5. `docs/specs/pipeline_spec.md`

That gives the current block responsibilities, the latest hardened behavior, and the longer-term intended spec.
