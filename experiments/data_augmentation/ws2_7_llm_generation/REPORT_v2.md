# WS2.7: LLM Full Document Generation - Experiment Report

**Date:** 2026-04-09
**Total trials:** 48
**Models:** lightning-ai/gpt-oss-20b, google/gemini-3-flash-preview
**Modes:** Similar/Novel x Ready-to-use/Skeleton (4 modes)
**Strategy: A, C**

## Summary Matrix

| Mode | Model | Corpus | Parse OK | Contaminated | Avg Time(s) | Avg Resp Chars |
|------|-------|--------|----------|-------------|-------------|----------------|
| mode1_similar_ready | gemini-3-flash-preview | order | 2/3 | 0/3 | 6.8 | 2772 |
| mode1_similar_ready | gemini-3-flash-preview | invoice | 2/3 | 0/3 | 6.0 | 773 |
| mode1_similar_ready | gpt-oss-20b | order | 3/3 | 0/3 | 32.6 | 3806 |
| mode1_similar_ready | gpt-oss-20b | invoice | 3/3 | 0/3 | 21.8 | 1286 |
| mode2_similar_skeleton | gemini-3-flash-preview | order | 2/3 | n/a | 26.9 | 8574 |
| mode2_similar_skeleton | gemini-3-flash-preview | invoice | 3/3 | n/a | 28.9 | 6100 |
| mode2_similar_skeleton | gpt-oss-20b | order | 3/3 | n/a | 40.4 | 6680 |
| mode2_similar_skeleton | gpt-oss-20b | invoice | 3/3 | n/a | 40.5 | 6440 |
| mode3_novel_ready | gemini-3-flash-preview | order | 3/3 | 0/3 | 26.5 | 5596 |
| mode3_novel_ready | gemini-3-flash-preview | invoice | 2/3 | 0/3 | 8.1 | 1637 |
| mode3_novel_ready | gpt-oss-20b | order | 3/3 | 0/3 | 37.6 | 2413 |
| mode3_novel_ready | gpt-oss-20b | invoice | 3/3 | 0/3 | 27.3 | 2364 |
| mode4_novel_skeleton | gemini-3-flash-preview | order | 2/3 | n/a | 22.8 | 6593 |
| mode4_novel_skeleton | gemini-3-flash-preview | invoice | 3/3 | n/a | 30.3 | 5728 |
| mode4_novel_skeleton | gpt-oss-20b | order | 3/3 | n/a | 46.7 | 7465 |
| mode4_novel_skeleton | gpt-oss-20b | invoice | 3/3 | n/a | 34.7 | 5502 |

## Per-Mode Analysis

### mode1_similar_ready
- **Parse success rate:** 83%
- **Avg response time:** 16.8s
- **Documents generated:** 10/12
- **Valid GT JSON:** 10/12
- **Avg GT keys:** 7.5
- **Placeholder contamination:** 0/12 (0%)

### mode2_similar_skeleton
- **Parse success rate:** 92%
- **Avg response time:** 34.2s
- **Valid skeletons:** 11/12
- **With metadata:** 11/12
- **With placeholders:** 11/12

### mode3_novel_ready
- **Parse success rate:** 92%
- **Avg response time:** 24.9s
- **Documents generated:** 11/12
- **Valid GT JSON:** 11/12
- **Avg GT keys:** 19.2
- **Placeholder contamination:** 0/12 (0%)

### mode4_novel_skeleton
- **Parse success rate:** 92%
- **Avg response time:** 33.6s
- **Valid skeletons:** 11/12
- **With metadata:** 11/12
- **With placeholders:** 11/12

## Model Comparison

### gpt-oss-20b
- **Parse success rate:** 100%
- **Avg response time:** 35.2s
- **Avg response length:** 4494 chars
- **Placeholder contamination (ready modes):** 0/12

### gemini-3-flash-preview
- **Parse success rate:** 79%
- **Avg response time:** 19.5s
- **Avg response length:** 4722 chars
- **Placeholder contamination (ready modes):** 0/12

## Recommendations

Based on the experiment results:

- **Best mode by parse rate:** mode2_similar_skeleton (92%)
- See individual trial outputs in the outputs directory for sample quality inspection.

## Placeholder Contamination Summary

- **Total ready-mode trials:** 24
- **Contaminated:** 0 (0%)
- **Clean:** 24 (100%)
