# WS2.7: LLM Full Document Generation — Auto-Generated Parse Results

> **This file contains auto-generated parse-rate numbers only.**
> For the full quality audit, mode ranking, scaling analysis, and recommendations, see:
> `plans/BLOCK3_QUALITY_SPRINT_REPORT.md` Section 6.

**Date:** 2026-04-09
**Total trials:** 48 (2 models x 4 modes x 2 corpora x 3 docs)
**Models:** `lightning-ai/gpt-oss-20b`, `google/gemini-3-flash-preview`
**Corpora:** order (shipping invoices), invoice (textile invoices)

---

## Overall

| Model | Parse Rate | Avg Time | Avg Response |
|-------|-----------|----------|-------------|
| gemini-3-flash-preview | **92%** (22/24) | 17.9s | 5,512 chars |
| gpt-oss-20b | **71%** (17/24) | 23.5s | 2,752 chars |
| **Combined** | **81%** (39/48) | 20.7s | 4,132 chars |

## By Mode (combined across both models)

| Mode | Parse Rate | Avg GT Keys | Assessment |
|------|-----------|------------|------------|
| Mode 1 (Similar + Ready) | **92%** (11/12) | 7.5 | Most reliable entry point |
| Mode 2 (Similar + Skeleton) | **83%** (10/12) | --- | Factory-ready templates |
| Mode 3 (Novel + Ready) | **83%** (10/12) | 16.2 | Richest output, novel doc types |
| Mode 4 (Novel + Skeleton) | **67%** (8/12) | --- | Novel templates; Gemini excels |

## By Mode x Model

| Mode | gpt-oss-20b | gemini-3-flash |
|------|------------|----------------|
| Mode 1 (Similar + Ready) | 100% (6/6) | 83% (5/6) |
| Mode 2 (Similar + Skeleton) | 67% (4/6) | 100% (6/6) |
| Mode 3 (Novel + Ready) | 83% (5/6) | 83% (5/6) |
| Mode 4 (Novel + Skeleton) | 33% (2/6) | 100% (6/6) |

## Full Summary Matrix

| Mode | Model | Corpus | Parse OK | Avg Time(s) | Avg Response Chars |
|------|-------|--------|----------|-------------|-------------------|
| mode1_similar_ready | gemini-3-flash-preview | order | 2/3 | 10.8 | 2651 |
| mode1_similar_ready | gemini-3-flash-preview | invoice | 3/3 | 12.5 | 1520 |
| mode1_similar_ready | gpt-oss-20b | order | 3/3 | 38.7 | 4214 |
| mode1_similar_ready | gpt-oss-20b | invoice | 3/3 | 24.5 | 1272 |
| mode2_similar_skeleton | gemini-3-flash-preview | order | 3/3 | 22.9 | 9098 |
| mode2_similar_skeleton | gemini-3-flash-preview | invoice | 3/3 | 25.8 | 9048 |
| mode2_similar_skeleton | gpt-oss-20b | order | 3/3 | 46.1 | 7225 |
| mode2_similar_skeleton | gpt-oss-20b | invoice | 1/3 | 12.8 | 1179 |
| mode3_novel_ready | gemini-3-flash-preview | order | 2/3 | 11.8 | 3417 |
| mode3_novel_ready | gemini-3-flash-preview | invoice | 3/3 | 11.9 | 2575 |
| mode3_novel_ready | gpt-oss-20b | order | 3/3 | 22.8 | 2318 |
| mode3_novel_ready | gpt-oss-20b | invoice | 2/3 | 22.0 | 1095 |
| mode4_novel_skeleton | gemini-3-flash-preview | order | 3/3 | 25.2 | 9060 |
| mode4_novel_skeleton | gemini-3-flash-preview | invoice | 3/3 | 22.1 | 6729 |
| mode4_novel_skeleton | gpt-oss-20b | order | 2/3 | 21.5 | 4716 |
| mode4_novel_skeleton | gpt-oss-20b | invoice | 0/3 | 0.0 | 0 |

## Trial Output Reference

All individual trial outputs are in `outputs/`:

```
outputs/
  {corpus}_{model}_{mode}/
    doc0.json    # Trial result + raw LLM response
    doc1.json
    doc2.json
  aggregated_results.json   # All 48 trials combined
```

Each `docN.json` contains:
- `trial`: structured metadata (parse_ok, elapsed_s, gt_key_count, etc.)
- `evaluation`: detailed structural checks
- `raw_response`: the full LLM output for manual inspection
