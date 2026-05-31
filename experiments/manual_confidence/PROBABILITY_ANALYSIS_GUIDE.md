# Probability Extraction Analysis - Complete Guide

## 📋 Table of Contents

1. [Overview](#overview)
2. [Output Structure](#output-structure)
3. [Report Files Breakdown](#report-files-breakdown)
4. [Metrics & Calculations](#metrics--calculations)
5. [Graphs Explanation](#graphs-explanation)
   - [Figure 1: 12-Panel Analysis](#figure-1-05_comprehensive_analysispng-12-panels)
   - [Figure 2: Hesitation Analysis](#figure-2-06_hesitation_analysispng-4-panels)
   - [How to Use These Graphs Together](#how-to-use-these-graphs-together)
6. [JSON Structure Reference](#json-structure-reference)
7. [Interpretation Guide](#interpretation-guide)
8. [Thresholds & OK Values](#thresholds--ok-values)
9. [Decision Flowchart](#decision-flowchart)
10. [Complete Interpretation Walkthrough](#complete-interpretation-walkthrough)
11. [Common Patterns and What They Mean](#common-patterns-and-what-they-mean)
12. [Appendix: Formula Summary](#appendix-formula-summary)

---

## Overview

This analysis system evaluates **LLM confidence** in data extraction tasks by examining **token-level probabilities (logprobs)**. When an LLM generates text, each token has an associated probability indicating how confident the model was when producing it.

### Why This Matters

- **High confidence** = Model is certain about extraction
- **Low confidence** = Model is guessing/hallucinating
- **Sudden drops** = Model hesitated (potential error)
- **Hesitation patterns** = Classic hallucination signature

### Core Concept: Log Probabilities

The LLM returns `logprob` values (log of probability). We convert these to percentages:

```
probability = exp(logprob) × 100
```

For example: `logprob = -0.02` → `probability = 98%`

### Understanding Tokens

Before diving into the analysis, it's important to understand what a "token" is. LLMs don't process text character by character—they use tokens, which are chunks of text (roughly 3-4 characters on average). For example, the word "extraction" might be split into `["extra", "ction"]` or kept as one token `["extraction"]` depending on the model's vocabulary.

When analyzing extraction confidence, each of these tokens has its own probability. A word like "2024" might be one token with 99% confidence, or it might be split into `["20", "24"]` with different confidences (say, 98% and 75%). The analysis examines every single token individually.

### The Relationship Between Probability and Log Probability

LLMs internally work with log probabilities because:

1. **Numerical stability:** Probabilities get very small when multiplied; logs prevent underflow
2. **Computation efficiency:** Multiplying probabilities becomes adding logs
3. **Mathematical convenience:** Many formulas are cleaner in log space

The conversion is straightforward:

- `logprob = -0.01` → `exp(-0.01) = 0.99` → 99% confidence
- `logprob = -0.10` → `exp(-0.10) = 0.90` → 90% confidence
- `logprob = -0.50` → `exp(-0.50) = 0.61` → 61% confidence
- `logprob = -1.00` → `exp(-1.00) = 0.37` → 37% confidence
- `logprob = -2.00` → `exp(-2.00) = 0.14` → 14% confidence

Notice how log probabilities are always negative (or zero for 100% confidence). More negative = less confident.

### Structural vs Value Tokens

A critical concept throughout this analysis is the distinction between two types of tokens:

**Structural tokens** are the predictable parts of the output—the JSON syntax itself:

- Braces: `{`, `}`
- Brackets: `[`, `]`
- Punctuation: `:`, `,`, `"`
- Field names: `"sender"`, `"date"`, etc.

These should almost always have very high confidence (>98%) because they're predictable. The model knows JSON syntax well.

**Value tokens** are the actual extracted data:

- Company names: `"ACME Corporation"`
- Dates: `"15/03/2024"`
- Reference numbers: `"ABC-12345"`

These can legitimately have lower confidence because they depend on what the model "read" from the source document. Lower confidence here might indicate OCR issues, ambiguous handwriting, or genuine uncertainty about the content.

**The key insight:** A 85% confidence on a structural token (like `{`) is alarming—the model should know JSON. But 85% confidence on a value token (like a partially visible date) might be acceptable.

---

## Output Structure

Each document produces the following files:

```
results/
  doc_X/
    ├── 01_payload_info.md          # API request configuration
    ├── 02_api_response.md          # Raw API response (JSON)
    ├── 03_table_confidence.md      # Field-level confidence table
    ├── 04_per_token_confidence.md  # Token-by-token breakdown
    ├── 05_comprehensive_analysis.md # Statistical analysis report
    ├── 05_comprehensive_analysis.png # 12-panel visualization
    └── 06_hesitation_analysis.png   # 4-panel hesitation detection
```

---

## Report Files Breakdown

### 1. `01_payload_info.md`

**What it contains:** API configuration and expected output

| Field         | Description                                    |
| :------------ | :--------------------------------------------- |
| `max_tokens`  | Maximum tokens in response (1024)              |
| `temperature` | Sampling temperature (1.0 = deterministic-ish) |
| `top_k`       | Top-K sampling (1 = greedy)                    |
| `top_p`       | Nucleus sampling threshold (1.0 = all tokens)  |
| `logprobs`    | Whether to return probabilities (true)         |

**JSON Structure:** ❌ Not a separate JSON - embedded in markdown

---

### 2. `02_api_response.md`

**What it contains:** Raw API response from LLaMA.cpp server

**Key sections in the response:**

```json
{
  "choices": [{
    "message": {
      "content": "..." // The extracted JSON
    },
    "logprobs": {
      "content": [
        {
          "token": "token_text",
          "logprob": -0.0123,
          "top_logprobs": [...]
        }
      ]
    }
  }]
}
```

**JSON Structure:** ✅ Complete JSON in markdown code block

---

### 3. `03_table_confidence.md`

**What it contains:** Field-level confidence summary table

| Column    | Meaning                                   |
| :-------- | :---------------------------------------- |
| FIELD     | Field identifier (Field_1, Field_2, etc.) |
| VALUE     | Extracted value (truncated to 25 chars)   |
| CONF %    | Geometric mean of all token probabilities |
| MIN_TOK % | Lowest token probability in the field     |
| STATUS    | ✅ OK or ⚠️ Check 'token'                 |

#### Calculations

**Geometric Mean Confidence:**
$$\text{CONF} = \exp\left(\frac{1}{n}\sum_{i=1}^{n}\ln(p_i)\right) \times 100\%$$

Where $p_i$ is the probability of token $i$ in the field.

**Why Geometric Mean?**

The geometric mean is used instead of the regular (arithmetic) mean for an important reason: it better captures the "weakest link" effect in confidence.

Consider extracting the value "2024-03-15" with token confidences:

- Arithmetic mean of [99%, 99%, 45%, 99%, 99%] = 88.2%
- Geometric mean of [99%, 99%, 45%, 99%, 99%] = 84.7%

The geometric mean gives a lower score, better reflecting that one token was quite uncertain. This is the behavior we want—we're only as confident as our least confident token (to some degree).

**Mathematical intuition:** The geometric mean is equivalent to taking the arithmetic mean of the logarithms, then exponentiating. Since log(0.45) is much more negative than log(0.99), it pulls the average down more significantly.

**MIN_TOK % Calculation:**
$$\text{MIN\_TOK} = \min(p_1, p_2, ..., p_n) \times 100\%$$

This is simply the lowest confidence token in the field. It represents the "worst case" for that field. Even if the geometric mean is 95%, if MIN_TOK is 50%, you have at least one very uncertain token that might be wrong.

**Perplexity:**
$$\text{Perplexity} = \exp\left(-\frac{1}{n}\sum_{i=1}^{n}\ln(p_i)\right)$$

**Understanding Perplexity:**

Perplexity is a measure of "surprise" or "confusion." It answers the question: "On average, how many choices did the model think it had?"

- **Perplexity = 1:** The model was always 100% confident. Perfect certainty.
- **Perplexity = 2:** On average, the model thought it was choosing between 2 equally likely options.
- **Perplexity = 10:** On average, 10 equally likely options. High uncertainty.

**Why we use it:** Perplexity provides a different perspective than raw probability. Two sequences might have the same average probability but different perplexities if the confidence varies differently.

**Example:**

- Sequence A: [90%, 90%, 90%, 90%] → Perplexity ≈ 1.11
- Sequence B: [99%, 99%, 60%, 99%] → Perplexity ≈ 1.21

Sequence B has nearly the same average confidence but higher perplexity because of the one uncertain token.

- **Good value:** < 2.0 for value tokens
- **Concerning:** > 3.0

**JSON Structure:** ❌ Markdown table format

---

### 4. `04_per_token_confidence.md`

**What it contains:** Token-by-token breakdown for each field

**Format for each field:**

```
### field_name
**Value:** `extracted_value`

**Tokens:** `tok1(95%✓)` `tok2(88%⚠️)` `tok3(72%❌)`
```

**Confidence Markers:**
| Marker | Meaning | Threshold |
|:-------|:--------|:----------|
| ✓ | Good confidence | > 90% |
| ⚠️ | Marginal confidence | 75-90% |
| ❌ | Low confidence | < 75% |

**JSON Structure:** ❌ Markdown format

---

### 5. `05_comprehensive_analysis.md`

**What it contains:** Full statistical analysis report

This is the most detailed report file, containing multiple statistical analyses designed to catch different types of problems. Each section approaches the data from a different angle because no single metric catches all issues.

#### Sections:

**A. Basic Statistics**

This section provides fundamental descriptive statistics:

- **Total tokens count:** How many tokens the model generated
- **Structural vs Value token breakdown:** How many of each type
- **Mean:** The arithmetic average confidence across all tokens
- **Median:** The middle value when all confidences are sorted (less sensitive to outliers than mean)
- **Std Dev:** Standard deviation—how spread out the confidences are
- **Min/Max:** The lowest and highest token confidences

**Why these matter:** If the mean is 92% but the median is 97%, you have some low outliers pulling down the average. If std dev is high (>5%), confidences are varying a lot. If min is very low (<70%), at least one token is problematic.

**B. Perplexity Analysis**
| Metric | Formula | Good Value |
|:-------|:--------|:-----------|
| Overall PPL | $\exp(-\frac{1}{n}\sum\ln(p_i))$ | < 2.5 |
| Structural PPL | Same, structural tokens only | < 1.5 |
| Value PPL | Same, value tokens only | < 3.0 |

**Interpreting the three perplexity values:**

Structural tokens should have very low perplexity (<1.5) because JSON syntax is predictable. If structural PPL is high, something fundamental is wrong—the model is struggling with basic formatting.

Value tokens can have higher perplexity (<3.0 is acceptable) because they contain novel content. However, perplexity above 3.0 suggests the model was often uncertain about what to extract.

Overall PPL is a weighted combination. Compare it to the other two to understand where problems lie. If overall PPL is high but structural PPL is low, the issues are in the value tokens.

**C. Sudden Drops Detected**

This section lists specific tokens where confidence dropped by more than 10% from the previous token:

- **Absolute drops > 10% between consecutive tokens**
- **Listed with position and token text**

**Understanding sudden drops:** Imagine the model was 97% confident, then suddenly 85% confident on the next token. That 12% drop suggests something unexpected happened—perhaps the model encountered ambiguous content or started to hallucinate.

The report lists each sudden drop with:

- Token position (which token in the sequence)
- Token text (what the token contains)
- Drop magnitude (how many percentage points)

Cross-reference these positions with the extracted JSON to see what field/value was being generated.

**D. Relative Drops (Hesitation Detection)**
$$\text{Relative Drop} = \frac{p_{i-1} - p_i}{p_{i-1}} \times 100\%$$

- Flagged when: `rel_drop > 10%` AND `prev_conf > 80%`
- **Why it matters:** A drop from 99%→85% is MORE suspicious than 50%→40%

**The key insight here:** Relative drops are more meaningful than absolute drops for detecting hesitation. Here's why:

If the model was at 99% confidence and drops to 89%, that's a 10.1% relative drop. The model was highly confident, then hesitated.

If the model was at 55% confidence and drops to 45%, that's an 18.2% relative drop, but it's less concerning because the model was already uncertain. It didn't hesitate—it was just continuing to be unsure.

We flag relative drops only when the PREVIOUS confidence was high (>80%). This catches the "model was sure, then suddenly wasn't" pattern.

**E. Perplexity Spikes**

- Local perplexity calculated in sliding window (3 tokens)
- Spike = local PPL > 1.5× baseline PPL

**Understanding local perplexity spikes:**

Overall perplexity is an average across the entire output. But problems might be localized—one small section might be uncertain while the rest is fine.

Local perplexity calculates perplexity in a small window (3 consecutive tokens), creating a "perplexity curve" that shows how uncertainty varies across the output.

A "spike" occurs when local perplexity exceeds 1.5× the baseline (median local perplexity). This means that specific region is significantly more uncertain than typical.

**F. Hesitation Patterns**
Pattern: High → Drop → Recovery

Detected when:

- `prev_conf > 90%`
- `curr_conf < prev_conf - 10%`
- `next_conf > curr_conf + 5%`

**This is a classic hallucination signature!**

**Understanding the hesitation pattern:**

This three-step pattern is the most reliable indicator of potential hallucination:

1. **High confidence (>90%):** The model is generating text confidently
2. **Sudden drop (>10%):** Something happened—maybe ambiguous input or lack of information
3. **Quick recovery (>5%):** The model "made a decision" and regained confidence

Why is recovery concerning? Because it suggests the model "committed" to a guess. If the model remained uncertain, it might have been genuinely confused. But recovering quickly suggests it made something up and moved on.

**Real example:** Extracting a partially visible date "15/0?/2024"

- High: `"1"`, `"5"`, `"/"` all at 98%+ (clear)
- Drop: `"0"` at 75% (model can't read the month clearly)
- Recovery: `"3"`, `"/"`, `"2024"` back at 96%+ (model guessed March and moved on)

The recovered confidence doesn't mean the guess was correct—it means the model is confident in its guess.

**G. Volatility Analysis**

- Rolling standard deviation with window=5
- High volatility = rolling_std > 5%

**Understanding volatility:**

Volatility measures how much confidence "jumps around" in each local region. High volatility means the model's certainty is unstable.

**Why it matters:** A confident extraction should have stable, consistently high confidence. If volatility is high, the model is alternating between confident and uncertain, which suggests unreliable extraction.

Consider two scenarios:

- Low volatility: [95%, 94%, 96%, 95%, 94%] → stable, trustworthy
- High volatility: [98%, 72%, 96%, 68%, 95%] → unstable, concerning

Both might have similar averages, but the high-volatility sequence has two tokens with low confidence that might be errors.

**H. Anomaly Detection**
Combined anomaly score:
$$\text{Score} = 0.4 \times \text{LowConf} + 0.3 \times \text{NormStd} + 0.3 \times \text{NormZScore}$$

Where:

- LowConf = $(100 - \text{prob}) / 100$
- NormStd = normalized rolling std dev
- NormZScore = normalized absolute z-score

**Understanding the anomaly score:**

The anomaly score combines multiple signals into a single 0-1 risk indicator. This is useful because a token might look "okay" on one metric but suspicious on others.

**The components:**

1. **LowConf (40% weight):** Direct penalty for low confidence. A 90% token gets 0.1; a 60% token gets 0.4.

2. **NormStd (30% weight):** Is this token in a volatile region? High local volatility suggests problems.

3. **NormZScore (30% weight):** Is this token unusual compared to the overall distribution? Catches outliers even if their absolute confidence is acceptable.

**Why these weights?** Low confidence is the most direct signal (40%), while volatility and statistical outliers provide supporting evidence (30% each). A token needs multiple warning signals to get a high anomaly score, reducing false positives.

**JSON Structure:** ❌ Markdown format with tables

---

## Graphs Explanation

This section provides detailed explanations of all visualization panels. Each panel is designed to reveal different aspects of model confidence and potential extraction errors. Understanding these graphs will help you quickly identify problematic extractions without reading through raw numbers.

### Figure 1: `05_comprehensive_analysis.png` (12 Panels)

This figure contains 12 sub-plots arranged in a grid, each showing a different statistical perspective on the model's confidence throughout the extraction. Think of it as a medical dashboard for your extraction—each panel is like a different vital sign.

| Panel | Title                             | What It Shows                                    | What to Look For                                |
| :---- | :-------------------------------- | :----------------------------------------------- | :---------------------------------------------- |
| 1     | Raw Confidence + Running Averages | Token probabilities with MA(3,5,10,20)           | Dips below 90% line; trends                     |
| 2     | Rate of Change                    | Token-to-token delta                             | Red shaded areas (drops < -5%)                  |
| 3     | Rolling Standard Deviation        | 5-token window volatility                        | Values > 5% (high volatility)                   |
| 4     | Z-Score                           | Statistical anomalies                            | Values < -2 (red shaded)                        |
| 5     | Exponential Moving Average        | Smoothed trend with ±1σ band                     | Points outside the band                         |
| 6     | Cumulative Confidence             | Cascade effect (log scale)                       | Steep downward trend                            |
| 7     | Sudden Drops                      | Bar chart of drop events                         | Any bars (locations of concern)                 |
| 8     | Confidence Distribution           | Histogram                                        | Bimodal = concerning; tight peak at 95%+ = good |
| 9     | Rolling Range                     | Max-Min in 10-token window                       | Values > 20% (high variance)                    |
| 10    | Confidence vs Baseline            | Deviation from first 10 tokens                   | Red shaded below -10%                           |
| 11    | Token Type Separation             | Structural (blue squares) vs Value (red circles) | Red circles below 90% line                      |
| 12    | Combined Anomaly Score            | Multi-signal risk indicator                      | Values > 0.5 (orange), > 0.7 (red)              |

---

#### Panel 1: Raw Confidence + Running Averages

**The Formula:**
$$MA_n(i) = \frac{1}{n}\sum_{j=i-n+1}^{i}p_j$$

**What This Panel Shows:**

This is your primary view of the raw data. Each point on the graph represents a single token's probability (converted to percentage). The x-axis is the token position in the sequence, and the y-axis is the confidence percentage (0-100%).

**Understanding Moving Averages:**

The colored lines (MA-3, MA-5, MA-10, MA-20) are "moving averages" with different window sizes. A moving average smooths out noise by averaging the last N values. For example, MA-5 at position 20 is the average of tokens 16, 17, 18, 19, and 20.

- **MA-3 (short-term):** Responds quickly to changes, shows local patterns
- **MA-5 and MA-10 (medium-term):** Balanced smoothing
- **MA-20 (long-term):** Shows the overall trend, very smooth

**The Threshold Lines:**

- **Green line at 90%:** This is the "safe zone" boundary. Values above this are excellent.
- **Orange line at 75%:** Below this, the model is uncertain. Review recommended.
- **Red line at 50%:** Below this, the model is essentially guessing. Likely errors.

**How to Read It:**

Look for sudden dips in the raw data points. If the moving averages diverge (short-term drops while long-term stays high), it means you have isolated problem tokens. If all moving averages trend downward together, there's a systematic problem with the extraction.

**Example Interpretation:**

If you see a sharp dip at token 45 where confidence drops from 98% to 65%, but the MA-20 stays around 95%, you have one problematic token to investigate. If MA-20 itself is trending from 95% down to 80%, the entire extraction may be unreliable.

---

#### Panel 2: Rate of Change

**The Formula:**
$$\Delta_i = p_i - p_{i-1}$$

**What This Panel Shows:**

Instead of looking at absolute confidence, this panel shows how much confidence _changed_ between consecutive tokens. It's like looking at velocity instead of position—we care about sudden movements, not where we are.

**Understanding the Visualization:**

- **Y-axis:** Change in percentage points (can be positive or negative)
- **Positive values:** Confidence increased from previous token
- **Negative values:** Confidence decreased from previous token
- **Red shaded areas:** Regions where the drop exceeded 5% (warning zone)

**Why This Matters:**

A model that's confidently extracting data should have stable, near-zero rate of change. Sudden negative spikes indicate the model "stumbled"—it was confident, then suddenly wasn't. This is often where errors hide.

**The Key Insight:**

A drop from 99% → 89% (Δ = -10%) is flagged as concerning. But a drop from 60% → 55% (Δ = -5%) is less concerning because the model was already uncertain. The rate of change helps us find those sudden "oops" moments where something went wrong.

**How to Read It:**

Look for tall negative bars (extending far below the zero line). Each one represents a location where the model's confidence suddenly dropped. Cross-reference these positions with the actual tokens to see what caused the hesitation.

---

#### Panel 3: Rolling Standard Deviation

**The Formula:**
$$\sigma_{\text{rolling}}(i) = \text{std}(p_{i-4}, p_{i-3}, p_{i-2}, p_{i-1}, p_i)$$

**What This Panel Shows:**

Standard deviation measures "spread" or "variability." This panel calculates the standard deviation using a sliding window of 5 tokens, giving you a local measure of how volatile the confidence is in each region of the output.

**Understanding Standard Deviation:**

If you have 5 tokens with confidences [95%, 94%, 96%, 95%, 95%], the standard deviation is low (~0.7%) because they're all similar. But if you have [95%, 70%, 98%, 65%, 92%], the standard deviation is high (~14%) because values are all over the place.

**The 5% Threshold:**

A rolling standard deviation above 5% indicates "high volatility"—the model's confidence is unstable in that region. This is a red flag because confident models produce stable outputs.

**How to Read It:**

- **Flat, low line (< 3%):** Excellent. Model is consistent.
- **Occasional spikes (3-5%):** Acceptable. Minor local variation.
- **Sustained high values (> 5%):** Concerning. Model is inconsistent throughout.
- **Sharp spikes (> 10%):** Critical. Something went very wrong at that position.

**Why Volatility Matters:**

Imagine you're reading someone's handwriting. If they write steadily, you trust it. If their hand is shaking, you'd double-check. High volatility is like a shaking hand—even if the average is okay, the instability suggests problems.

---

#### Panel 4: Z-Score Analysis

**The Formula:**
$$z_i = \frac{p_i - \mu}{\sigma}$$

Where $\mu$ is the mean confidence and $\sigma$ is the standard deviation across all tokens.

**What This Panel Shows:**

The Z-score tells you how "unusual" each token is compared to the overall distribution. It measures how many standard deviations a value is away from the mean.

**Understanding Z-Scores:**

- **Z = 0:** The token's confidence equals the average
- **Z = 1:** The token is 1 standard deviation above average
- **Z = -1:** The token is 1 standard deviation below average
- **Z = -2:** The token is 2 standard deviations below average (statistically rare)
- **Z < -2:** This token is an outlier (red shaded region)

**The Statistical Intuition:**

In a normal distribution, about 95% of values fall within ±2 standard deviations. So if a token has Z < -2, it means it's in the bottom 2.5% of all tokens—a statistical anomaly worth investigating.

**How to Read It:**

Look for points dipping into the red shaded zone (Z < -2). These are your statistical outliers—tokens where the model was significantly less confident than usual. Even if the absolute confidence was "okay" (say, 75%), if the average is 95%, that 75% is a major red flag.

**Real-World Analogy:**

If a student usually scores 95% on tests, a 75% would be concerning (Z ≈ -2). But if another student averages 70%, a 75% is actually good (Z ≈ +0.5). Z-scores let us judge each token relative to the model's overall performance on this extraction.

---

#### Panel 5: Exponential Moving Average with Confidence Band

**The Formula:**
$$\text{EMA}_i = \alpha \cdot p_i + (1-\alpha) \cdot \text{EMA}_{i-1}$$

Where $\alpha = 0.3$ (smoothing factor).

**What This Panel Shows:**

The Exponential Moving Average (EMA) is similar to a regular moving average, but it gives more weight to recent values. The gray band around it shows ±1 standard deviation, creating a "normal range" corridor.

**Understanding EMA:**

Unlike a simple moving average that weights all values equally, EMA puts 30% weight on the current value and 70% on the previous EMA. This makes it more responsive to recent changes while still providing smoothing.

**The Confidence Band:**

The shaded band represents the expected range of variation. Points inside the band are "normal." Points outside the band are unusual and warrant attention.

**How to Read It:**

- **Points inside the band:** Normal variation, no concern
- **Points above the band:** Unusually high confidence (good, but rare)
- **Points below the band:** Unusually low confidence (investigate)
- **EMA trending downward:** Overall confidence degrading through the extraction

**Why Use EMA Instead of Simple MA:**

EMA is more "reactive" to recent events. If something goes wrong, EMA will show it sooner than a simple moving average. This makes it better for detecting problems in real-time during analysis.

---

#### Panel 6: Cumulative Confidence (Log Scale)

**The Formula:**
$$C_i = \prod_{j=1}^{i}p_j \times 100$$

**What This Panel Shows:**

This panel multiplies all confidences together to show the "compound" effect. It answers the question: "If I multiply all the probabilities so far, what's the cumulative likelihood that everything is correct?"

**Why Log Scale:**

Cumulative products get tiny very fast. If you have 100 tokens at 95% each:
$$0.95^{100} = 0.0059 = 0.59\%$$

Even near-perfect confidence produces tiny cumulative values. The log scale makes this readable by spreading out the small values.

**Understanding the Curve:**

- **Gradual descent:** Normal. Each token multiplies by <1, so cumulative decreases.
- **Steep drops:** Problem areas where low-confidence tokens severely impacted the cumulative.
- **Nearly vertical drops:** Critical errors—one very low token can cause this.

**How to Read It:**

The slope of the curve tells the story. Consistent slopes mean consistent confidence. Sudden steepening means you hit a low-confidence token. The steeper the drop, the more severe the confidence hit.

**Practical Use:**

You can correlate steep drops with specific token positions. If you see a cliff at position 35, you know token 35 (or thereabouts) had unusually low confidence and dragged down the cumulative score significantly.

---

#### Panel 7: Sudden Drop Events

**What This Panel Shows:**

This is a bar chart that visualizes where significant drops occurred. Each bar represents a token position where confidence dropped by more than 10% from the previous token.

**How Drops Are Detected:**

A "sudden drop" is defined as:
$$p_{i-1} - p_i > 10\%$$

For example, going from 95% to 83% is a 12% drop, which would appear as a bar.

**Reading the Bar Chart:**

- **X-axis:** Token position in the sequence
- **Y-axis:** Magnitude of the drop (how many percentage points)
- **Each bar:** One sudden drop event

**What to Look For:**

- **No bars:** Excellent! No sudden drops detected.
- **Few short bars:** Minor hesitations, probably okay.
- **Many bars or tall bars:** Problematic extraction with multiple confidence issues.
- **Clustered bars:** A specific region of the extraction is problematic.

**Why This View Helps:**

The raw confidence graph can be noisy, making it hard to spot individual events. This bar chart isolates only the significant drops, making them immediately visible. It's like a highlight reel of problems.

**Action Items:**

For each bar, note the token position and check what value was being extracted at that point. Multiple bars in the same field suggest that entire field is unreliable.

---

#### Panel 8: Confidence Distribution Histogram

**What This Panel Shows:**

This histogram shows the distribution of all token confidences. It answers: "How many tokens fell into each confidence bucket?"

**Reading the Histogram:**

- **X-axis:** Confidence percentage (0-100%), divided into bins
- **Y-axis:** Count of tokens in each bin
- **Bars:** Height represents how many tokens had that confidence level

**Ideal Distribution:**

The ideal histogram has a single tall peak near 95-100%, meaning almost all tokens had very high confidence. This is called a "unimodal" distribution (one peak).

**Problematic Distributions:**

- **Bimodal (two peaks):** One peak at high confidence, another at low confidence. This suggests the model was confident about some parts but guessing on others—a hallucination signature.
- **Wide spread:** Tokens scattered across many confidence levels indicate inconsistent extraction.
- **Peak below 90%:** The model was generally uncertain throughout.
- **Long left tail:** Many tokens with low confidence, even if the peak is high.

**Example Interpretation:**

A histogram with a sharp peak at 97% and a tiny tail down to 75% is excellent. A histogram with peaks at both 95% and 60% is concerning—you have two populations of tokens, and the low-confidence ones likely contain errors.

**Statistical Insight:**

The shape of this distribution tells you about the extraction quality at a glance. You want to see a narrow, tall peak on the right side. Anything else requires investigation.

---

#### Panel 9: Rolling Range (Max-Min)

**The Formula:**
$$\text{Range}_i = \max(p_{i-9}, ..., p_i) - \min(p_{i-9}, ..., p_i)$$

**What This Panel Shows:**

For each position, this calculates the difference between the highest and lowest confidence in a 10-token window. It measures the "spread" of values in each local region.

**Understanding Range:**

If a 10-token window has confidences [92%, 95%, 93%, 94%, 91%, 96%, 93%, 95%, 94%, 92%], the range is 96% - 91% = 5%. Low range means stable confidence.

If another window has [95%, 98%, 72%, 94%, 97%, 96%, 65%, 93%, 98%, 95%], the range is 98% - 65% = 33%. High range indicates volatility.

**The 20% Threshold:**

Ranges above 20% indicate high variance in that region. This means some tokens in the window were much less confident than others—a sign of local problems.

**How to Read It:**

- **Flat line below 10%:** Excellent stability throughout
- **Occasional spikes (10-20%):** Minor variance, investigate if concerned
- **Spikes above 20%:** High variance detected—the extraction had significant confidence swings in that region
- **Sustained high values:** The entire extraction is unstable

**Difference from Rolling Standard Deviation:**

While rolling std measures spread in a statistical sense, range gives you the absolute worst-case difference. A window can have low std but still have one outlier creating a high range. Range catches those single outliers better.

---

#### Panel 10: Confidence vs Baseline Deviation

**What This Panel Shows:**

This panel compares each token's confidence to a "baseline" established by the first 10 tokens. It shows how much the model deviated from its initial performance.

**The Baseline Concept:**

The first 10 tokens typically include the opening JSON structure (`{`, `"`, field names). These structural tokens are usually very high confidence. The baseline is the average confidence of these first 10 tokens.

**Calculating Deviation:**

$$\text{Deviation}_i = p_i - \text{Baseline}$$

If the baseline is 98% and a token has 85% confidence, the deviation is -13%.

**Reading the Visualization:**

- **Positive values:** Token was more confident than baseline (rare, but good)
- **Zero line:** Token matches baseline confidence
- **Negative values:** Token was less confident than baseline
- **Red shaded zone:** Deviations below -10% (significant underperformance)

**Why This Matters:**

If the model started confidently and then dropped, something changed. This could be:

- Entering a difficult field value
- Hallucinating content not in the source document
- Reaching unfamiliar formatting

**Pattern Recognition:**

- **Gradual decline:** Model is progressively less sure (concerning)
- **Sharp dips:** Isolated problem tokens
- **Return to baseline:** Temporary difficulty, then recovery
- **Never returns:** Sustained problems from a certain point onward

---

#### Panel 11: Token Type Separation (Structural vs Value)

**What This Panel Shows:**

This crucial panel separates tokens into two categories and plots them with different markers:

- **Blue squares:** Structural tokens (JSON syntax, field names)
- **Red circles:** Value tokens (actual extracted data)

**Defining Token Types:**

**Structural tokens** are the "skeleton" of the JSON output:

- Punctuation: `{`, `}`, `[`, `]`, `:`, `,`, `"`
- Field names: `"sender"`, `"date_expedition"`, etc.
- Whitespace and formatting

**Value tokens** are the actual extracted content:

- Names: `"ACME Corp"`
- Dates: `"15/03/2024"`
- Numbers: `"12345678"`
- Addresses and other data

**Why This Separation Matters:**

Structural tokens SHOULD be high confidence because:

- They're predictable (JSON has fixed syntax)
- The model has seen them millions of times
- They follow strict patterns

Value tokens MAY have lower confidence because:

- They contain novel content specific to this document
- Handwriting/OCR quality affects them
- They might not match the model's training data

**Critical Insight:**

Low confidence in STRUCTURAL tokens is very concerning—the model can't even produce basic JSON correctly. Low confidence in VALUE tokens is more expected but still needs review.

**How to Read It:**

Focus on the red circles (value tokens). Are any below the 90% threshold line? Those are your problem areas. Blue squares below 90% are even more alarming—they suggest fundamental issues with the extraction.

---

#### Panel 12: Combined Anomaly Score

**The Formula:**
$$\text{Score} = 0.4 \times \text{LowConf} + 0.3 \times \text{NormStd} + 0.3 \times \text{NormZScore}$$

Where:

- LowConf = $(100 - \text{prob}) / 100$ (higher score for lower confidence)
- NormStd = Normalized rolling standard deviation
- NormZScore = Normalized absolute Z-score

**What This Panel Shows:**

This is a composite risk indicator that combines multiple signals into a single score from 0 to 1 for each token. It's designed to catch problems that might slip through if you only looked at one metric.

**Understanding the Components:**

1. **LowConf (40% weight):** Direct inverse of confidence. A 90% confidence token gets 0.1; a 50% token gets 0.5.

2. **NormStd (30% weight):** How volatile is the local region? High volatility suggests instability.

3. **NormZScore (30% weight):** How much of a statistical outlier is this token? Catches tokens that are unusual for THIS extraction.

**The Thresholds:**

- **Score < 0.3 (normal):** Token looks fine
- **Score 0.3-0.5 (orange zone):** Minor concern, worth noting
- **Score 0.5-0.7 (elevated):** Significant concern, review recommended
- **Score > 0.7 (red zone):** High risk, likely error

**How to Read It:**

Look for peaks in the anomaly score. Each peak represents a token that triggered multiple warning signals simultaneously. A token might have okay confidence (85%) but still score high if it's also an outlier (high Z) in a volatile region (high rolling std).

**Practical Use:**

If you only have time to check a few tokens, check the ones with the highest anomaly scores. They've been flagged by multiple independent signals as suspicious.

---

### Figure 2: `06_hesitation_analysis.png` (4 Panels)

This figure focuses specifically on detecting **hesitation patterns**—moments where the model appeared to second-guess itself. These patterns are classic indicators of potential hallucination or uncertain extraction.

| Panel | Title                          | What It Shows                                         |
| :---- | :----------------------------- | :---------------------------------------------------- |
| 1     | Relative Drop Score            | Where model hesitated relative to previous confidence |
| 2     | Local Perplexity               | Sliding window perplexity with spike detection        |
| 3     | Hesitation Patterns            | High→Drop→Recovery events marked                      |
| 4     | Structural vs Value Comparison | Bar chart comparing issues by token type              |

---

#### Panel 1: Relative Drop Score

**The Formula:**
$$\text{RelDrop}_i = \frac{p_{i-1} - p_i}{p_{i-1}} \times 100\%$$

**What This Panel Shows:**

While Panel 2 in Figure 1 showed absolute drops, this panel shows _relative_ drops. The difference is crucial for understanding hesitation.

**Absolute vs Relative Drops:**

Consider two scenarios:

- Token A: 99% → 89% (absolute drop = 10%, relative drop = 10.1%)
- Token B: 60% → 50% (absolute drop = 10%, relative drop = 16.7%)

Both have the same absolute drop, but Token B's relative drop is larger because 10% is a bigger fraction of 60% than of 99%.

**Why Relative Drops Matter:**

A relative drop measures hesitation in context. Dropping from very high confidence is more suspicious than dropping from already-low confidence. If the model was 99% sure and suddenly became 89% sure, it "flinched"—something made it reconsider.

**Reading the Visualization:**

- **Line graph:** Shows relative drop for each token
- **10% threshold line:** Drops above this are significant hesitations
- **X markers:** Hesitations that occurred in VALUE tokens (critical!)
- **Red X markers:** Particularly concerning value token hesitations

**The Key Difference:**

This panel specifically highlights when the model hesitated while producing ACTUAL DATA (value tokens). Hesitating on a comma is irrelevant; hesitating on a customer name or date is critical.

---

#### Panel 2: Local Perplexity with Spike Detection

**The Formula:**
$$\text{LocalPPL}(i) = \exp\left(-\frac{1}{3}\sum_{j=i-2}^{i}\ln(p_j)\right)$$

**What This Panel Shows:**

Perplexity measures "surprise"—how unexpected the tokens were. This panel calculates perplexity in a sliding 3-token window, showing how the model's "surprise level" varies throughout the output.

**Understanding Perplexity Intuitively:**

- **PPL = 1.0:** The model was completely certain (100% confidence on every token)
- **PPL = 2.0:** On average, the model was choosing between 2 equally likely options
- **PPL = 10.0:** On average, the model was choosing between 10 options (very uncertain)

**The Baseline and Spike Detection:**

- **Baseline:** The median local perplexity (typical "surprise" level for this extraction)
- **Spike threshold:** 1.5× the baseline
- **Red shaded areas:** Regions where local perplexity exceeded the spike threshold

**How to Read It:**

Most of the graph should hover around the baseline (dotted line). Spikes into the red zone indicate regions where the model was significantly more "surprised" than usual. These are high-risk areas for errors.

**Why Local Perplexity Matters:**

A single low-confidence token might not spike the overall perplexity much. But if three consecutive tokens all have reduced confidence, the local perplexity will spike dramatically. This catches "problem regions" rather than isolated hiccups.

---

#### Panel 3: Hesitation Pattern Detection

**The Pattern Definition:**

A hesitation pattern is: **High → Drop → Recovery**

Detected when:

1. Previous token had >90% confidence (High)
2. Current token dropped by >10% from previous (Drop)
3. Next token recovered by >5% from current (Recovery)

**What This Panel Shows:**

This panel plots confidence over time and marks where hesitation patterns were detected:

- **Blue squares:** Hesitation patterns in structural tokens
- **Red triangles:** Hesitation patterns in VALUE tokens (⚠️ CRITICAL)
- **90% threshold line:** Reference for the "high confidence" requirement

**Why This Pattern Matters:**

The High→Drop→Recovery pattern is a classic hallucination signature. Here's why:

When a model is confidently producing text and suddenly becomes uncertain, then quickly regains confidence, it suggests the model "made something up" to fill a gap. The drop is the moment of uncertainty; the recovery is the model accepting its guess and moving on.

**Example Scenario:**

Extracting a phone number: `"phone": "555-123-`

- Model confidently produces `"555-123-` (98% each token)
- Model hesitates on the next digit: `4` (75%)
- Model regains confidence: `567"` (95% each)

The hesitation at `4` suggests the model couldn't clearly read that digit and guessed. The recovery shows it committed to the guess.

**Reading the Markers:**

- **Red triangles are critical:** Each one represents a potential hallucination in actual data
- **Clustering of triangles:** A field has multiple hesitations—very unreliable
- **Blue squares:** Less concerning, but many blue squares suggest overall instability

---

#### Panel 4: Structural vs Value Comparison Summary

**What This Panel Shows:**

This is a bar chart that summarizes the issues found, separated by token type. It provides a quick comparison of how many problems occurred in structural tokens versus value tokens.

**The Bar Groups:**

- **Orange bars:** Count of significant relative drops (>10%)
- **Red bars:** Count of hesitation patterns detected

Each metric is shown for both structural tokens (left bars) and value tokens (right bars).

**How to Read It:**

The height of each bar shows the count of that issue type. Compare the value bars to the structural bars:

- **Value bars taller than structural:** Problems are concentrated in the actual data (common and concerning)
- **Structural bars taller or equal:** Even the basic JSON structure is problematic (very concerning)
- **All bars small:** Good extraction with few issues

**The Critical Insight:**

You primarily care about VALUE token issues. A few structural hesitations are acceptable—maybe the model wasn't sure about spacing or exact field name formatting. But value hesitations represent potential errors in the actual extracted information.

**Practical Decision Making:**

- **0 value hesitations:** Excellent extraction
- **1-2 value hesitations:** Review those specific fields
- **3+ value hesitations:** Consider re-extraction or manual review
- **5+ value hesitations:** Do not trust this extraction

---

### How to Use These Graphs Together

**Step 1: Start with Panel 12 (Anomaly Score)**

Look for any spikes above 0.5. These are your highest-risk tokens. Note their positions.

**Step 2: Check Panel 11 (Token Type Separation)**

Are the high-anomaly tokens (from Step 1) value tokens (red circles) or structural (blue squares)? Value token issues are more critical.

**Step 3: Examine Figure 2, Panel 4 (Summary Bar Chart)**

Get a quick count of total issues. If value hesitations are high, proceed with caution.

**Step 4: Investigate Specific Problems with Panels 1-3 (Figure 2)**

For each problematic token identified, use the hesitation panels to understand exactly what went wrong—was it a relative drop, a perplexity spike, or a full hesitation pattern?

**Step 5: Cross-Reference with the Field Table**

Go back to `03_table_confidence.md` and see which FIELD contains the problematic tokens. That's your actionable insight—you now know which specific extracted values to review manually.

---

## JSON Structure Reference

### API Response Structure (from `02_api_response.md`)

```json
{
  "id": "chatcmpl-xxx",
  "object": "chat.completion",
  "created": 1234567890,
  "model": "model-name",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "{\"field1\": \"value1\", ...}"
      },
      "logprobs": {
        "content": [
          {
            "token": "{",
            "logprob": -0.0001,
            "bytes": [123],
            "top_logprobs": [
              {
                "token": "{",
                "logprob": -0.0001,
                "bytes": [123]
              }
            ]
          }
          // ... more tokens
        ]
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 1234,
    "completion_tokens": 56,
    "total_tokens": 1290
  }
}
```

### Extracted Data Structure

The model outputs minified JSON:

```json
{
  "sender": "COMPANY NAME",
  "numero_expedition": "12345678",
  "date_expedition": "DD/MM/YYYY",
  "numero_commande": "12345678 - XX",
  "date_commande": "DD/MM/YY",
  "reference_client": "ALPHANUMERIC",
  "code_client": "12345",
  "adresse_livraison": "STREET\nCITY - COUNTRY"
}
```

---

## Interpretation Guide

This section provides reference tables for interpreting various metrics. Use these as quick lookup guides when analyzing results.

### Confidence Levels

| Level        | Range  | Meaning                    | Action               |
| :----------- | :----- | :------------------------- | :------------------- |
| 🟢 Excellent | > 95%  | Model very confident       | Trust extraction     |
| 🟡 Good      | 85-95% | Model reasonably confident | Likely correct       |
| 🟠 Marginal  | 75-85% | Model somewhat uncertain   | Review if critical   |
| 🔴 Low       | 50-75% | Model guessing             | Manual review needed |
| ⛔ Critical  | < 50%  | Model likely hallucinating | Reject/re-process    |

**Reading this table:**

When you see a token or field confidence, use this table to assess what it means:

- **Excellent (>95%):** The model had very little doubt. It "saw" the value clearly or knew exactly what to output. You can trust these values.

- **Good (85-95%):** The model was fairly confident but had some minor uncertainty. Perhaps the source was slightly unclear or there were multiple plausible options. Usually correct, but spot-check if the field is critical.

- **Marginal (75-85%):** Meaningful uncertainty. The model was somewhat unsure. For important fields (names, amounts, dates), consider manual verification.

- **Low (50-75%):** The model was essentially guessing among several options. There's a significant chance of error. Always verify these manually.

- **Critical (<50%):** The model had more doubt than confidence. It's essentially a coin flip or worse. Never trust these values without manual verification.

### Perplexity Interpretation

| PPL Value  | Interpretation                       |
| :--------- | :----------------------------------- |
| < 1.5      | Excellent - model very certain       |
| 1.5 - 2.5  | Good - normal operation              |
| 2.5 - 4.0  | Marginal - some uncertainty          |
| 4.0 - 10.0 | Concerning - significant uncertainty |
| > 10.0     | Critical - likely errors             |

**Understanding perplexity values:**

Perplexity tells you "how many options the model thought it had on average." A perplexity of 1.0 means the model was 100% certain on every token—it never considered alternatives.

- **PPL < 1.5:** Nearly certain. On average, the model barely considered alternatives. This is the target for structural tokens and ideal for value tokens.

- **PPL 1.5-2.5:** The model was mostly confident but sometimes considered 2-3 alternatives. This is normal for value tokens containing real-world data.

- **PPL 2.5-4.0:** The model often considered multiple alternatives. There's meaningful uncertainty. Worth investigating which regions contributed to this.

- **PPL 4.0-10.0:** High uncertainty. On average, the model was choosing between many options. This suggests significant ambiguity in the source or extraction task.

- **PPL > 10.0:** Extreme uncertainty. The model was frequently confused. This usually indicates major problems with the extraction.

### Anomaly Score Interpretation

| Score     | Risk Level | Action                |
| :-------- | :--------- | :-------------------- |
| < 0.3     | Low        | Auto-accept           |
| 0.3 - 0.5 | Moderate   | Spot-check            |
| 0.5 - 0.7 | Elevated   | Review flagged fields |
| > 0.7     | High       | Full manual review    |

**Understanding anomaly scores:**

The anomaly score combines multiple signals into a single risk indicator. Use it to prioritize which tokens/fields to review:

- **Score < 0.3:** All signals look normal. The token has good confidence, is in a stable region, and isn't statistically unusual. Safe to accept.

- **Score 0.3-0.5:** One or more signals are slightly elevated. Not critical, but worth a quick look if you have time. Could be acceptable variation.

- **Score 0.5-0.7:** Multiple signals are flagging concerns. The token either has low confidence, is in a volatile region, or is a statistical outlier (or some combination). You should review the associated field.

- **Score > 0.7:** Strong multi-signal warning. Several things are wrong: low confidence, high volatility, and/or statistical anomaly. This token/field requires attention.

### Hesitation Pattern Severity

| # Value Hesitations | Assessment                 |
| :------------------ | :------------------------- |
| 0                   | ✅ Excellent               |
| 1-2                 | ⚠️ Minor concern           |
| 3-5                 | 🔶 Review recommended      |
| > 5                 | ❌ High hallucination risk |

**Understanding hesitation counts:**

Hesitation patterns in VALUE tokens are the strongest indicator of potential hallucination. Each hesitation represents a moment where the model was confident, then suddenly uncertain, then quickly confident again—the signature of "making something up."

- **0 hesitations:** The model never showed this pattern in actual data values. Excellent sign.

- **1-2 hesitations:** A couple of instances where the model might have guessed. Could be legitimate uncertainty (genuinely unclear source) or could be hallucination. Worth reviewing those specific tokens.

- **3-5 hesitations:** Multiple instances of the hallucination pattern. The model struggled with several values. Manual review recommended for all flagged fields.

- **>5 hesitations:** Frequent hesitation throughout the extraction. High risk that multiple values are hallucinated. Consider rejecting the extraction or performing comprehensive manual review.

---

## Thresholds & OK Values

### Quick Reference Table

| Metric               | OK Value | Warning | Critical |
| :------------------- | :------- | :------ | :------- |
| Mean Confidence      | > 90%    | 75-90%  | < 75%    |
| Min Token Confidence | > 75%    | 50-75%  | < 50%    |
| Value Token PPL      | < 3.0    | 3.0-5.0 | > 5.0    |
| Structural Token PPL | < 1.5    | 1.5-2.5 | > 2.5    |
| Sudden Drops         | 0-2      | 3-5     | > 5      |
| Value Hesitations    | 0        | 1-2     | > 2      |
| Value Relative Drops | 0-2      | 3-5     | > 5      |
| Anomaly Score (mean) | < 0.3    | 0.3-0.5 | > 0.5    |
| High Volatility %    | < 10%    | 10-20%  | > 20%    |

### Ideal Extraction Profile

For a high-quality extraction, you want:

- ✅ Mean confidence > 92%
- ✅ No value tokens below 80%
- ✅ Value perplexity < 2.5
- ✅ Zero hesitation patterns in value tokens
- ✅ Anomaly score consistently < 0.3
- ✅ Confidence distribution unimodal, peaked at 95%+

---

## Decision Flowchart

```
START
  │
  ▼
┌─────────────────────────────────┐
│ Check Value Token Hesitations   │
│ (from 05_comprehensive_analysis)│
└─────────────────────────────────┘
  │
  ├── > 2 hesitations ──────────────▶ ❌ REJECT / MANUAL REVIEW
  │
  ▼
┌─────────────────────────────────┐
│ Check Value Token PPL           │
└─────────────────────────────────┘
  │
  ├── > 5.0 ────────────────────────▶ ❌ REJECT / MANUAL REVIEW
  │
  ▼
┌─────────────────────────────────┐
│ Check Mean Anomaly Score        │
└─────────────────────────────────┘
  │
  ├── > 0.7 ────────────────────────▶ ⚠️ FULL MANUAL REVIEW
  │
  ├── 0.5 - 0.7 ────────────────────▶ ⚠️ REVIEW FLAGGED FIELDS
  │
  ▼
┌─────────────────────────────────┐
│ Check MIN_TOK % (per field)     │
│ (from 03_table_confidence)      │
└─────────────────────────────────┘
  │
  ├── Any field < 75% ──────────────▶ ⚠️ REVIEW THAT FIELD
  │
  ▼
┌─────────────────────────────────┐
│ Check Sudden Drops Count        │
└─────────────────────────────────┘
  │
  ├── > 5 drops ────────────────────▶ ⚠️ SPOT CHECK
  │
  ▼
✅ ACCEPT EXTRACTION
```

---

## Summary: What to Check First

### Priority 1 (Critical)

1. **Value token hesitations** → `05_comprehensive_analysis.md` section "Hesitation Patterns"
2. **MIN_TOK % column** → `03_table_confidence.md` table

### Priority 2 (Important)

3. **Value token perplexity** → `05_comprehensive_analysis.md` section "Perplexity Analysis"
4. **Panel 11** in `05_comprehensive_analysis.png` → red circles below 90%

### Priority 3 (Informational)

5. **Panel 12 (Anomaly Score)** → `05_comprehensive_analysis.png`
6. **Panel 4 (Summary)** → `06_hesitation_analysis.png`

---

## Complete Interpretation Walkthrough

This section provides a step-by-step guide for interpreting results, written for someone with basic math knowledge who wants to understand the full picture.

### Step 1: Quick Health Check (30 seconds)

Open `03_table_confidence.md` and scan the STATUS column:

- **All ✅ OK:** Proceed to Step 2 for verification
- **Any ⚠️ Check:** Note which fields are flagged, these need attention

Look at the MIN_TOK % column for each field:

- Values > 80%: Healthy field
- Values 60-80%: Some uncertainty, review recommended
- Values < 60%: At least one token was quite uncertain

### Step 2: Understand the Overall Quality (2 minutes)

Open `05_comprehensive_analysis.png` and look at these panels:

**Panel 8 (Histogram):** What shape is the distribution?

- **Tight peak at 95%+:** Excellent extraction
- **Wide spread:** Variable confidence, investigate
- **Two peaks:** Bimodal distribution, some parts uncertain

**Panel 12 (Anomaly Score):** Are there any spikes above 0.5?

- **All below 0.3:** Low risk throughout
- **Few spikes 0.3-0.5:** Minor concerns, spot check
- **Many spikes or any above 0.7:** Significant concerns

### Step 3: Identify Problem Locations (3-5 minutes)

If Step 2 revealed concerns, locate exactly where problems are:

**Panel 1 (Raw Confidence):** Find the dips

- Note the x-axis positions where confidence drops below 90%
- These token positions correspond to specific parts of the output

**Panel 7 (Sudden Drops):** Where are the bars?

- Each bar marks a sudden drop location
- Multiple bars clustered together = problem region

**Panel 11 (Token Type Separation):**

- Focus on red circles (value tokens) below the 90% line
- These are the actual data values that might be wrong

### Step 4: Check for Hallucination Patterns (2-3 minutes)

Open `06_hesitation_analysis.png`:

**Panel 3 (Hesitation Patterns):** Look for red triangles

- Each red triangle = hesitation in a VALUE token
- Count them: 0 = excellent, 1-2 = minor concern, 3+ = significant concern

**Panel 4 (Summary Bar Chart):**

- Compare the value (right) bars to structural (left) bars
- If value bars are tall, problems are in the actual extracted data

### Step 5: Cross-Reference with Actual Values (variable time)

For each problem location identified:

1. Note the token position from the graphs
2. Open `04_per_token_confidence.md`
3. Find the field containing that token
4. Look at the actual value and the token-by-token breakdown
5. Decide if that value needs manual verification

### Example Interpretation Session

Let's walk through a hypothetical example:

**Opening the table (`03_table_confidence.md`):**

```
| FIELD       | VALUE           | CONF % | MIN_TOK % | STATUS           |
|-------------|-----------------|--------|-----------|------------------|
| sender      | ACME Corp...    | 97.2%  | 94%       | ✅ OK            |
| date        | 15/03/2024      | 89.5%  | 72%       | ⚠️ Check '3'     |
| reference   | ABC-12345       | 96.8%  | 91%       | ✅ OK            |
```

**Interpretation:** The `date` field is flagged. MIN_TOK is 72%, meaning one token had only 72% confidence. The status tells us it's the token '3' (the month digit).

**Opening the histogram (Panel 8):**
We see most tokens clustered at 95%+, but there's a small secondary bump around 72%. This matches our flagged field.

**Opening the hesitation analysis (Panel 3):**
We see one red triangle around position 35. This corresponds to the '3' token in the date field.

**Interpretation:** The model hesitated when producing the month digit '3'. This could mean:

- The source document had unclear handwriting for the month
- The OCR couldn't read it clearly
- The model guessed "March" but wasn't sure

**Decision:** Manually verify the date field against the source document. The rest of the extraction can be trusted.

---

## Common Patterns and What They Mean

### Pattern 1: "Everything Looks Great"

- Histogram: Single tight peak at 97%+
- Anomaly scores: All below 0.2
- No hesitation patterns
- All fields marked ✅ OK

**Interpretation:** High-confidence extraction. The model was certain throughout. Safe to accept.

### Pattern 2: "One Bad Field"

- Most fields ✅ OK with high MIN_TOK
- One or two fields with ⚠️ and low MIN_TOK (60-75%)
- Histogram shows main peak at 95%+ with small tail
- Hesitation patterns only in specific locations

**Interpretation:** Mostly good extraction with localized uncertainty. Review the flagged fields manually. Accept the rest.

### Pattern 3: "Degrading Confidence"

- Panel 1 shows downward trend in moving averages
- Earlier fields have higher confidence than later fields
- Panel 10 shows increasing negative deviation from baseline

**Interpretation:** The model started confident but became less sure as it went. Possible causes:

- Later fields contain more ambiguous content
- The prompt structure might not match later parts of the document
- The model is "running out of context" or getting confused

**Action:** Review later fields more carefully. Consider restructuring the prompt.

### Pattern 4: "High Volatility Throughout"

- Panel 3 (Rolling Std) shows sustained values above 5%
- Histogram shows wide spread rather than tight peak
- Multiple hesitation patterns scattered throughout
- Panel 11 shows both structural and value tokens at varied levels

**Interpretation:** The model was inconsistent throughout. This could indicate:

- Poor quality source document
- Mismatch between prompt expectations and document content
- Model struggling with the extraction task

**Action:** Consider re-processing or manual review of entire extraction.

### Pattern 5: "Structural Problems"

- Panel 11 shows blue squares (structural tokens) below 90%
- Structural PPL is high (> 1.5)
- The extracted JSON might have formatting issues

**Interpretation:** The model struggled with basic JSON syntax. This is unusual and concerning. Possible causes:

- Model confusion about expected output format
- Prompt issues
- Model capacity limitations

**Action:** Check if the extracted JSON is valid. Review prompt structure. Consider using a different model or approach.

### Pattern 6: "Classic Hallucination Signature"

- Several red triangles in Panel 3 (hesitation patterns in values)
- High-confidence baseline with sudden drops and quick recoveries
- The dropped tokens are in the middle of meaningful values (names, numbers)

**Interpretation:** Strong indication of hallucinated content. The model made up data to fill gaps.

**Action:** High-risk extraction. Manual verification required for all flagged fields. Consider rejecting if too many hallucination patterns.

---

## Appendix: Formula Summary

| Metric         | Formula                                                              | Python Equivalent         |
| :------------- | :------------------------------------------------------------------- | :------------------------ |
| Probability    | $p = e^{\text{logprob}}$                                             | `math.exp(logprob)`       |
| Geometric Mean | $\exp(\frac{1}{n}\sum\ln p_i)$                                       | `math.exp(sum(log(p))/n)` |
| Perplexity     | $\exp(-\frac{1}{n}\sum\ln p_i)$                                      | `math.exp(-mean(log(p)))` |
| Relative Drop  | $\frac{p_{i-1} - p_i}{p_{i-1}}$                                      | `(prev - curr) / prev`    |
| Z-Score        | $\frac{p_i - \mu}{\sigma}$                                           | `scipy.stats.zscore(p)`   |
| Rolling Std    | $\text{std}(p_{i-w:i})$                                              | `np.std(window)`          |
| EMA            | $\alpha p_i + (1-\alpha)\text{EMA}_{i-1}$                            | Loop with α=0.3           |
| Anomaly Score  | $0.4 \times \text{LC} + 0.3 \times \text{NS} + 0.3 \times \text{NZ}$ | See code                  |

---

## Version History

- **v1.0** - Initial implementation with basic confidence analysis
- **v1.1** - Added hesitation pattern detection
- **v1.2** - Added relative drop scoring and local perplexity
- **v1.3** - Token type separation (structural vs value)
- **v2.0** - Major documentation overhaul:
  - Complete detailed explanations for all 12 panels in Figure 1
  - Complete detailed explanations for all 4 panels in Figure 2
  - Added comprehensive "How to Use These Graphs Together" section
  - Expanded Overview with token and log probability explanations
  - Added "Complete Interpretation Walkthrough" with step-by-step guide
  - Added "Common Patterns and What They Mean" section
  - Enhanced all metric explanations with examples and intuition
  - Added detailed paragraphs explaining each concept for non-experts
