# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.18.1
#   kernelspec:
#     display_name: myvenv
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Probability Extraction Analysis
# This notebook analyzes model confidence in extraction tasks by examining token-level probabilities.

# %% [markdown]
# ## 1. Setup and Imports

# %%
import requests
import json
import math
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from scipy import stats

# %% [markdown]
# ## 2. Input Data Definition

# %%
# Load inputs from data.json file
with open("data.json", "r", encoding="utf-8") as f:
    inputs = json.load(f)


# %% [markdown]
# ## 3. Setup Results Directory

# %%
results_dir = Path("results")
results_dir.mkdir(exist_ok=True)

print(f"Results directory: {results_dir.absolute()}")
print(f"Total documents to process: {len(inputs)}")

# %% [markdown]
# ## 4. Document Processing Loop


# %%
# Helper function to save payload info
def save_payload_info(doc_dir, doc_name, payload, expected_output):
    """Save payload configuration and expected output."""
    with open(doc_dir / "01_payload_info.md", "w", encoding="utf-8") as f:
        f.write(f"# Payload Information for Document {doc_name}\n\n")
        f.write(f"## Configuration\n")
        f.write(f"- max_tokens: {payload['max_tokens']}\n")
        f.write(f"- temperature: {payload['temperature']}\n")
        f.write(f"- top_k: {payload['top_k']}\n")
        f.write(f"- top_p: {payload['top_p']}\n")
        f.write(f"- logprobs: {payload['logprobs']}\n\n")
        f.write(f"## Expected Output\n")
        f.write(f"```json\n{expected_output}\n```\n")


# %%
# Helper function to make API request
def make_api_request(payload, doc_dir, doc_name):
    """Make API request and save response."""
    url = "http://localhost:8080/v1/chat/completions"
    response = requests.post(url, json=payload, timeout=600)
    data = response.json()

    with open(doc_dir / "02_api_response.md", "w", encoding="utf-8") as f:
        f.write(f"# API Response for Document {doc_name}\n\n")
        f.write(f"```json\n{json.dumps(data, indent=2)}\n```\n")

    return data


# %% [markdown]
# ## 5. Table Confidence Analysis


# %%
def analyze_table_confidence(data, doc_dir, doc_name):
    """Analyze field-level confidence and generate table."""
    if "choices" not in data or not data["choices"]:
        print("  ⚠️ No choices found in response")
        return

    tokens = data["choices"][0]["logprobs"]["content"]

    current_field = "START"
    current_value_tokens = []
    field_stats = []
    is_capturing_value = False

    report_lines = []
    report_lines.append(f"# Table Confidence Analysis for Document {doc_name}\n\n")

    # Fixed table header with proper markdown formatting
    report_lines.append("| FIELD | VALUE | CONF % | MIN_TOK % | STATUS |\n")
    report_lines.append("|:------|:------|-------:|----------:|:-------|\n")

    for item in tokens:
        token = item["token"]
        logprob = item["logprob"]
        prob = math.exp(logprob)

        if '":' in token:
            is_capturing_value = True
            continue

        if is_capturing_value and ("," in token or "}" in token):
            is_capturing_value = False

            if current_value_tokens:
                full_text = "".join([t["text"] for t in current_value_tokens]).strip(
                    '" '
                )
                probs = [t["prob"] for t in current_value_tokens]

                geo_mean = math.exp(sum(math.log(p) for p in probs) / len(probs))
                min_prob = min(probs)

                weak_tokens = [
                    t["text"] for t in current_value_tokens if t["prob"] < 0.85
                ]
                status = f"⚠️ Check '{''.join(weak_tokens)}'" if weak_tokens else "✅ OK"

                field_stats.append(
                    {
                        "field": current_field,
                        "value": full_text,
                        "confidence": geo_mean,
                        "min_token_conf": min_prob,
                    }
                )

                # Fixed table row formatting
                field_name = f"Field_{len(field_stats)}"
                value_display = full_text[:25] + ("..." if len(full_text) > 25 else "")
                line = f"| {field_name} | {value_display} | {geo_mean:.1%} | {min_prob:.1%} | {status} |\n"
                report_lines.append(line)

            current_value_tokens = []
            continue

        if is_capturing_value:
            if token.strip() == '"':
                continue
            current_value_tokens.append({"text": token, "prob": prob})

    df = pd.DataFrame(field_stats)

    if not df.empty:
        # Calculate perplexity for value tokens only
        all_value_probs = []
        for stats in field_stats:
            all_value_probs.append(stats["confidence"])

        if all_value_probs:
            avg_neg_logprob = -sum(math.log(p) for p in all_value_probs) / len(
                all_value_probs
            )
            perplexity = math.exp(avg_neg_logprob)
            report_lines.append(f"\n## Value Token Perplexity: {perplexity:.2f}\n\n")
            report_lines.append(
                f"*(Lower is better - measures how 'surprised' the model was by the values)*\n\n"
            )
            report_lines.append(
                f"**Note:** This perplexity is calculated from **field-level geometric means** ({len(all_value_probs)} fields). "
                f"This gives higher weight to problematic fields. See 05_comprehensive_analysis.md for token-level perplexity.\n\n"
            )

        report_lines.append("## Threshold Recommendation\n\n")
        suspicious_rows = df[df["min_token_conf"] < 0.75]

        if len(suspicious_rows) > 0:
            report_lines.append(
                f"⚠️  Found {len(suspicious_rows)} fields where the model hesitated significantly on at least one character.\n\n"
            )
            report_lines.append(
                "**Recommended Action:** Send these specific fields to human review.\n"
            )
        else:
            report_lines.append("✅  High confidence on all fields.\n")

    with open(doc_dir / "03_table_confidence.md", "w", encoding="utf-8") as f:
        f.writelines(report_lines)


# %% [markdown]
# ## 6. Per-Token Confidence Analysis


# %%
def analyze_per_token_confidence(data, doc_dir, doc_name):
    """
    Analyze confidence for each individual token by processing the stream linearly.
    Groups tokens into visual lines (Structure vs Content) without truncating.
    """
    try:
        tokens = data["choices"][0]["logprobs"]["content"]
    except (KeyError, IndexError):
        print("  ⚠️ No logprobs found in response.")
        return

    report_lines = []
    report_lines.append(f"# Per-Token Confidence for Document {doc_name}\n")
    report_lines.append(
        "> **Legend:** `Token(Conf% Status)` | Status: ✓ >90% | ⚠️ >75% | ❌ <75%\n\n"
    )
    report_lines.append("## Token Stream Analysis\n\n")

    # Helper to check if a token is part of the JSON structure or actual content
    def get_token_type(text):
        # If it has quotes, braces, or is just a colon/comma, it's usually structure
        if any(char in text for char in ['"', "{", "}", "[", "]"]):
            return "STRUCTURE"
        # Pure separators often appear as tokens like ": " or ","
        if text.strip() in [":", ",", ":", ","]:
            return "STRUCTURE"
        return "CONTENT"

    # We will accumulate tokens into a 'current line' until the type changes
    current_line_tokens = []
    current_type = None

    # State tracking to guess if content is a KEY or a VALUE for labeling
    # Sequence is usually: Struct({) -> Key -> Struct(:) -> Value -> Struct(,) -> Key...
    semantic_state = "START"
    last_content_label = "Key"  # Default start

    for item in tokens:
        token_str = item["token"]
        # Calculate percentage
        prob = math.exp(item["logprob"]) * 100

        # Determine strict visual type (Structure vs Content)
        token_type = get_token_type(token_str)

        # Determine visual indicator
        if prob > 90:
            indicator = "✓"
        elif prob > 75:
            indicator = "⚠️"
        else:
            indicator = "❌"

        # Escape backticks for markdown display
        safe_token = token_str.replace("`", "'").replace("\n", "\\n")

        # Format: `token(99%✓)`
        formatted_token = f"`{safe_token}({prob:.0f}%{indicator})`"

        # Logic to flush the line if type changes
        if token_type != current_type and current_type is not None:
            # Add label if it was a content line
            prefix = ""
            if current_type == "CONTENT":
                prefix = f"**{last_content_label}:** "
                # Toggle label for next time: If we just did Key, next content is Value, etc.
                if last_content_label == "Key":
                    last_content_label = "Value"
                else:
                    last_content_label = "Key"
            else:
                prefix = "⚙️ "  # Icon for structure lines

            report_lines.append(f"{prefix}{' '.join(current_line_tokens)}\n\n")
            current_line_tokens = []

        # Update State
        current_type = token_type
        current_line_tokens.append(formatted_token)

        # Heuristic reset: If we see a comma, the next content is likely a Key
        if "," in token_str and token_type == "STRUCTURE":
            last_content_label = "Key"
        # If we see a colon, the next content is likely a Value
        if ":" in token_str and token_type == "STRUCTURE":
            last_content_label = "Value"

    # Flush any remaining tokens
    if current_line_tokens:
        prefix = f"**{last_content_label}:** " if current_type == "CONTENT" else "⚙️ "
        report_lines.append(f"{prefix}{' '.join(current_line_tokens)}\n\n")

    # Write to file
    out_path = doc_dir / "04_per_token_confidence.md"
    with open(out_path, "w", encoding="utf-8") as f:
        f.writelines(report_lines)

    print(f"  -> Token analysis saved to {out_path}")


# %% [markdown]
# ## 7. Comprehensive Statistical Analysis


# %%
def analyze_comprehensive_confidence(data, doc_dir, doc_name):
    """Run comprehensive statistical analysis with visualizations."""
    tokens = data["choices"][0]["logprobs"]["content"]

    all_probs = []
    token_texts = []
    positions = []
    token_types = []  # Track if token is 'structural' or 'value'
    top_logprobs_data = []  # Store top-k alternatives for each token

    # Classify tokens as structural (JSON formatting/keys) or value (actual data)
    state = "START"
    for i, item in enumerate(tokens):
        prob = math.exp(item["logprob"])
        token = item["token"]
        all_probs.append(prob * 100)
        token_texts.append(token)
        positions.append(i)

        # Extract top-k alternatives
        top_k = item.get("top_logprobs", [])
        top_logprobs_data.append(top_k)

        # State machine to classify tokens
        if state == "START":
            token_types.append("structural")
            if '"' in token:
                state = "IN_KEY"
        elif state == "IN_KEY":
            token_types.append("structural")  # Keys are structural
            if '":' in token:
                state = "IN_VALUE"
            elif '"' in token:
                state = "AFTER_KEY"
        elif state == "AFTER_KEY":
            token_types.append("structural")
            if ":" in token:
                state = "IN_VALUE"
        elif state == "IN_VALUE":
            if '"' in token and len(token) == 1:
                token_types.append("structural")  # Quote marks
            elif '","' in token or '"}' in token:
                token_types.append("structural")  # Delimiters
                state = "IN_KEY" if '","' in token else "END"
            else:
                token_types.append("value")  # Actual data
        else:  # END or unknown
            token_types.append("structural")

    all_probs = np.array(all_probs)
    positions = np.array(positions)
    token_types = np.array(token_types)

    # Separate structural and value tokens
    structural_mask = token_types == "structural"
    value_mask = token_types == "value"

    structural_probs = all_probs[structural_mask]
    value_probs = all_probs[value_mask]

    # Calculate perplexity separately
    def calc_perplexity(probs_percent):
        if len(probs_percent) == 0:
            return float("inf")
        probs = probs_percent / 100
        avg_neg_logprob = -np.mean(np.log(probs + 1e-10))
        return np.exp(avg_neg_logprob)

    overall_perplexity = calc_perplexity(all_probs)
    structural_perplexity = calc_perplexity(structural_probs)
    value_perplexity = calc_perplexity(value_probs)

    # Calculate multiple signals
    window_sizes = [3, 5, 10, 20]
    running_avgs = {}
    for window in window_sizes:
        running_avgs[window] = np.convolve(
            all_probs, np.ones(window) / window, mode="valid"
        )

    rate_of_change = np.diff(all_probs)

    rolling_std = []
    std_window = 5
    for i in range(len(all_probs)):
        if i < std_window:
            rolling_std.append(np.std(all_probs[: i + 1]))
        else:
            rolling_std.append(np.std(all_probs[i - std_window + 1 : i + 1]))
    rolling_std = np.array(rolling_std)

    z_scores = stats.zscore(all_probs)

    sudden_drops = []
    drop_threshold = 10
    for i in range(1, len(all_probs)):
        if all_probs[i - 1] - all_probs[i] > drop_threshold:
            sudden_drops.append((i, all_probs[i - 1] - all_probs[i]))

    # === NEW: Relative Drop Detection (Hesitation Detection) ===
    # A drop from 99% to 85% is MORE suspicious than 50% to 40%
    # Relative drop = (prev - current) / prev
    relative_drops = []
    relative_drop_scores = np.zeros(len(all_probs))
    for i in range(1, len(all_probs)):
        if all_probs[i - 1] > 0:
            rel_drop = (all_probs[i - 1] - all_probs[i]) / all_probs[i - 1]
            relative_drop_scores[i] = max(
                0, rel_drop
            )  # Only care about drops, not increases
            # Flag significant relative drops (>10% relative decrease from a high-confidence token)
            if rel_drop > 0.10 and all_probs[i - 1] > 80:
                relative_drops.append(
                    {
                        "pos": i,
                        "token": token_texts[i],
                        "prev_token": token_texts[i - 1],
                        "prev_conf": all_probs[i - 1],
                        "curr_conf": all_probs[i],
                        "rel_drop": rel_drop * 100,
                        "is_value": token_types[i] == "value",
                    }
                )

    # === NEW: Perplexity Spike Detection ===
    # Calculate local perplexity in sliding windows and detect spikes
    ppl_window = 3
    local_perplexities = []
    for i in range(len(all_probs)):
        start = max(0, i - ppl_window // 2)
        end = min(len(all_probs), i + ppl_window // 2 + 1)
        window_probs = all_probs[start:end]
        local_ppl = calc_perplexity(window_probs)
        local_perplexities.append(local_ppl)
    local_perplexities = np.array(local_perplexities)

    # Detect perplexity spikes (local perplexity significantly above baseline)
    baseline_ppl = np.median(local_perplexities)
    ppl_spikes = []
    ppl_spike_threshold = 1.5  # 50% above baseline
    for i, ppl in enumerate(local_perplexities):
        if ppl > baseline_ppl * ppl_spike_threshold:
            ppl_spikes.append(
                {
                    "pos": i,
                    "token": token_texts[i],
                    "local_ppl": ppl,
                    "baseline_ppl": baseline_ppl,
                    "spike_ratio": ppl / baseline_ppl,
                    "is_value": token_types[i] == "value",
                }
            )

    # === NEW: Hesitation Pattern Detection ===
    # Pattern: High confidence → drop → recovery (e.g., 99% → 85% → 99%)
    hesitation_patterns = []
    for i in range(1, len(all_probs) - 1):
        prev_conf = all_probs[i - 1]
        curr_conf = all_probs[i]
        next_conf = all_probs[i + 1]

        # Detect: high → drop → recovery pattern
        if prev_conf > 90 and curr_conf < prev_conf - 10 and next_conf > curr_conf + 5:
            hesitation_patterns.append(
                {
                    "pos": i,
                    "token": token_texts[i],
                    "pattern": f"{prev_conf:.0f}% → {curr_conf:.0f}% → {next_conf:.0f}%",
                    "drop_magnitude": prev_conf - curr_conf,
                    "recovery": next_conf - curr_conf,
                    "is_value": token_types[i] == "value",
                }
            )

    ema_alpha = 0.3
    ema = [all_probs[0]]
    for prob in all_probs[1:]:
        ema.append(ema_alpha * prob + (1 - ema_alpha) * ema[-1])
    ema = np.array(ema)

    cumulative_conf = np.cumprod(all_probs / 100) * 100

    # Create visualizations
    fig = plt.figure(figsize=(20, 24))

    # Plot 1: Raw Confidence with Running Averages
    ax1 = plt.subplot(6, 2, 1)
    ax1.plot(
        positions, all_probs, "o-", alpha=0.3, label="Raw Confidence", markersize=3
    )
    colors = ["blue", "green", "orange", "red"]
    for (window, ravg), color in zip(running_avgs.items(), colors):
        offset = window // 2
        # Skip if running average is empty or if window is too large for the data
        if len(ravg) == 0:
            continue
        # Ensure the x positions slice matches the y data length
        x_positions = positions[offset : offset + len(ravg)]
        if len(x_positions) != len(ravg):
            # Adjust to use only as many positions as we have data points
            x_positions = positions[
                offset : offset + min(len(ravg), len(positions) - offset)
            ]
            ravg_trimmed = ravg[: len(x_positions)]
            if len(x_positions) == 0:
                continue
            ax1.plot(
                x_positions,
                ravg_trimmed,
                label=f"MA({window})",
                linewidth=2,
                color=color,
            )
        else:
            ax1.plot(
                x_positions,
                ravg,
                label=f"MA({window})",
                linewidth=2,
                color=color,
            )
    ax1.axhline(y=90, color="green", linestyle="--", alpha=0.5, label="90% threshold")
    ax1.axhline(y=75, color="orange", linestyle="--", alpha=0.5, label="75% threshold")
    ax1.axhline(y=50, color="red", linestyle="--", alpha=0.5, label="50% threshold")
    ax1.set_xlabel("Token Position")
    ax1.set_ylabel("Confidence (%)")
    ax1.set_title("Raw Confidence + Running Averages")
    ax1.legend(loc="lower left", fontsize=8)
    ax1.grid(True, alpha=0.3)

    # Plot 2: Rate of Change
    ax2 = plt.subplot(6, 2, 2)
    ax2.plot(positions[1:], rate_of_change, "purple", linewidth=1.5)
    ax2.axhline(y=0, color="black", linestyle="-", alpha=0.5)
    ax2.axhline(
        y=-10, color="red", linestyle="--", alpha=0.5, label="Drop threshold (-10%)"
    )
    ax2.fill_between(
        positions[1:],
        0,
        rate_of_change,
        where=(rate_of_change < -5),
        color="red",
        alpha=0.3,
        label="Significant drops",
    )
    ax2.set_xlabel("Token Position")
    ax2.set_ylabel("Change (%)")
    ax2.set_title("Rate of Change (Token-to-Token Δ)")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    # Plot 3: Rolling Standard Deviation
    ax3 = plt.subplot(6, 2, 3)
    ax3.plot(positions, rolling_std, "darkorange", linewidth=2)
    ax3.axhline(
        y=5, color="red", linestyle="--", alpha=0.5, label="High volatility (5%)"
    )
    ax3.fill_between(
        positions, 0, rolling_std, where=(rolling_std > 5), color="red", alpha=0.3
    )
    ax3.set_xlabel("Token Position")
    ax3.set_ylabel("Std Dev (%)")
    ax3.set_title("Rolling Standard Deviation (Volatility)")
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)

    # Plot 4: Z-Score
    ax4 = plt.subplot(6, 2, 4)
    ax4.plot(positions, z_scores, "teal", linewidth=1.5)
    ax4.axhline(y=0, color="black", linestyle="-", alpha=0.5)
    ax4.axhline(y=-2, color="red", linestyle="--", alpha=0.5, label="2σ below mean")
    ax4.axhline(y=2, color="green", linestyle="--", alpha=0.5, label="2σ above mean")
    ax4.fill_between(
        positions,
        -2,
        z_scores,
        where=(z_scores < -2),
        color="red",
        alpha=0.3,
        label="Anomalies",
    )
    ax4.set_xlabel("Token Position")
    ax4.set_ylabel("Z-Score")
    ax4.set_title("Z-Score (Statistical Anomalies)")
    ax4.legend(fontsize=8)
    ax4.grid(True, alpha=0.3)

    # Plot 5: Exponential Moving Average
    ax5 = plt.subplot(6, 2, 5)
    ax5.plot(positions, all_probs, "o", alpha=0.2, markersize=3, label="Raw")
    ax5.plot(positions, ema, "darkblue", linewidth=2.5, label="EMA")
    upper_band = ema + rolling_std
    lower_band = ema - rolling_std
    ax5.fill_between(
        positions, lower_band, upper_band, alpha=0.2, color="blue", label="±1σ band"
    )
    ax5.axhline(y=90, color="green", linestyle="--", alpha=0.5)
    ax5.set_xlabel("Token Position")
    ax5.set_ylabel("Confidence (%)")
    ax5.set_title("Exponential Moving Average with Confidence Bands")
    ax5.legend(fontsize=8)
    ax5.grid(True, alpha=0.3)

    # Plot 6: Cumulative Confidence
    ax6 = plt.subplot(6, 2, 6)
    ax6.plot(positions, cumulative_conf, "darkred", linewidth=2)
    ax6.set_xlabel("Token Position")
    ax6.set_ylabel("Cumulative Confidence (%)")
    ax6.set_title("Cumulative Confidence (Cascade Effect)")
    ax6.set_yscale("log")
    ax6.grid(True, alpha=0.3)

    # Plot 7: Sudden Drop Heatmap
    ax7 = plt.subplot(6, 2, 7)
    drop_intensities = np.zeros_like(all_probs)
    for pos, drop_amount in sudden_drops:
        drop_intensities[pos] = drop_amount
    ax7.bar(positions, drop_intensities, color="red", alpha=0.6)
    ax7.axhline(y=10, color="orange", linestyle="--", label="Drop threshold (10%)")
    ax7.set_xlabel("Token Position")
    ax7.set_ylabel("Drop Amount (%)")
    ax7.set_title(f"Sudden Drops Detected ({len(sudden_drops)} events)")
    ax7.legend(fontsize=8)
    ax7.grid(True, alpha=0.3)

    # Plot 8: Confidence Distribution
    ax8 = plt.subplot(6, 2, 8)
    ax8.hist(all_probs, bins=30, color="steelblue", alpha=0.7, edgecolor="black")
    ax8.axvline(
        x=np.mean(all_probs),
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Mean: {np.mean(all_probs):.1f}%",
    )
    ax8.axvline(
        x=np.median(all_probs),
        color="green",
        linestyle="--",
        linewidth=2,
        label=f"Median: {np.median(all_probs):.1f}%",
    )
    ax8.set_xlabel("Confidence (%)")
    ax8.set_ylabel("Frequency")
    ax8.set_title("Confidence Distribution")
    ax8.legend(fontsize=8)
    ax8.grid(True, alpha=0.3)

    # Plot 9: Running Min/Max Range
    ax9 = plt.subplot(6, 2, 9)
    window = 10
    running_min = [
        np.min(all_probs[max(0, i - window) : i + 1]) for i in range(len(all_probs))
    ]
    running_max = [
        np.max(all_probs[max(0, i - window) : i + 1]) for i in range(len(all_probs))
    ]
    running_range = np.array(running_max) - np.array(running_min)
    ax9.plot(positions, running_range, "darkgreen", linewidth=2)
    ax9.fill_between(positions, 0, running_range, alpha=0.3, color="green")
    ax9.axhline(y=20, color="red", linestyle="--", label="High variance (20%)")
    ax9.set_xlabel("Token Position")
    ax9.set_ylabel("Range (%)")
    ax9.set_title(f"Rolling Range (Window={window})")
    ax9.legend(fontsize=8)
    ax9.grid(True, alpha=0.3)

    # Plot 10: Relative Confidence
    ax10 = plt.subplot(6, 2, 10)
    baseline = np.mean(all_probs[:10]) if len(all_probs) >= 10 else np.mean(all_probs)
    relative_conf = all_probs - baseline
    ax10.plot(positions, relative_conf, "purple", linewidth=1.5)
    ax10.axhline(
        y=0,
        color="black",
        linestyle="-",
        alpha=0.5,
        label=f"Baseline ({baseline:.1f}%)",
    )
    ax10.fill_between(
        positions,
        0,
        relative_conf,
        where=(relative_conf < -10),
        color="red",
        alpha=0.3,
        label="Significant drop",
    )
    ax10.set_xlabel("Token Position")
    ax10.set_ylabel("Relative Confidence (%)")
    ax10.set_title("Confidence vs Baseline (First 10 tokens)")
    ax10.legend(fontsize=8)
    ax10.grid(True, alpha=0.3)

    # Plot 11: Token Type Separation (Structural vs Value)
    ax11 = plt.subplot(6, 2, 11)
    ax11.scatter(
        positions[structural_mask],
        all_probs[structural_mask],
        c="blue",
        s=50,
        alpha=0.6,
        label="Structural (JSON/keys)",
        marker="s",
    )
    ax11.scatter(
        positions[value_mask],
        all_probs[value_mask],
        c="red",
        s=50,
        alpha=0.6,
        label="Value (data)",
        marker="o",
    )
    ax11.axhline(y=90, color="green", linestyle="--", alpha=0.5)
    ax11.axhline(y=75, color="orange", linestyle="--", alpha=0.5)
    ax11.set_xlabel("Token Position")
    ax11.set_ylabel("Confidence (%)")
    ax11.set_title("Token Type: Structural vs Value Tokens")
    ax11.legend(fontsize=8)
    ax11.grid(True, alpha=0.3)

    # Plot 12: Combined Anomaly Score
    ax12 = plt.subplot(6, 2, 12)
    norm_std = (rolling_std - np.min(rolling_std)) / (
        np.max(rolling_std) - np.min(rolling_std) + 1e-10
    )
    norm_zscore = np.abs(z_scores) / (np.max(np.abs(z_scores)) + 1e-10)
    low_conf = (100 - all_probs) / 100

    anomaly_score = 0.4 * low_conf + 0.3 * norm_std + 0.3 * norm_zscore

    ax12.plot(positions, anomaly_score, "darkred", linewidth=2)
    ax12.axhline(y=0.5, color="orange", linestyle="--", label="Moderate risk")
    ax12.axhline(y=0.7, color="red", linestyle="--", label="High risk")
    ax12.fill_between(
        positions, 0, anomaly_score, where=(anomaly_score > 0.5), color="red", alpha=0.3
    )
    ax12.set_xlabel("Token Position")
    ax12.set_ylabel("Anomaly Score")
    ax12.set_title("Combined Anomaly Score (Multi-Signal)")
    ax12.legend(fontsize=8)
    ax12.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save figure at highest quality
    graph_path = doc_dir / "05_comprehensive_analysis.png"
    plt.savefig(graph_path, dpi=300, bbox_inches="tight")
    plt.close()

    # === NEW: Create second figure for Relative Drop / Hesitation Analysis ===
    fig2, axes2 = plt.subplots(2, 2, figsize=(16, 12))

    # Plot 2.1: Relative Drop Score
    ax2_1 = axes2[0, 0]
    ax2_1.plot(
        positions, relative_drop_scores * 100, "darkred", linewidth=1.5, alpha=0.7
    )
    ax2_1.fill_between(
        positions,
        0,
        relative_drop_scores * 100,
        where=(relative_drop_scores > 0.1),
        color="red",
        alpha=0.3,
    )
    # Mark value tokens with higher drops
    value_positions = positions[value_mask]
    value_drop_scores = relative_drop_scores[value_mask]
    high_drop_mask = value_drop_scores > 0.1
    if np.any(high_drop_mask):
        ax2_1.scatter(
            value_positions[high_drop_mask],
            value_drop_scores[high_drop_mask] * 100,
            c="red",
            s=100,
            marker="X",
            zorder=5,
            label="Value token hesitations",
        )
    ax2_1.axhline(
        y=10,
        color="orange",
        linestyle="--",
        alpha=0.7,
        label="10% relative drop threshold",
    )
    ax2_1.set_xlabel("Token Position")
    ax2_1.set_ylabel("Relative Drop (%)")
    ax2_1.set_title("Relative Drop Score (Hesitation Detection)")
    ax2_1.legend(fontsize=8)
    ax2_1.grid(True, alpha=0.3)

    # Plot 2.2: Local Perplexity with Spikes
    ax2_2 = axes2[0, 1]
    ax2_2.plot(positions, local_perplexities, "purple", linewidth=1.5)
    ax2_2.axhline(
        y=baseline_ppl,
        color="blue",
        linestyle="-",
        alpha=0.5,
        label=f"Baseline PPL: {baseline_ppl:.2f}",
    )
    ax2_2.axhline(
        y=baseline_ppl * ppl_spike_threshold,
        color="red",
        linestyle="--",
        alpha=0.7,
        label=f"Spike threshold: {baseline_ppl * ppl_spike_threshold:.2f}",
    )
    ax2_2.fill_between(
        positions,
        baseline_ppl,
        local_perplexities,
        where=(local_perplexities > baseline_ppl * ppl_spike_threshold),
        color="red",
        alpha=0.3,
        label="Perplexity spikes",
    )
    ax2_2.set_xlabel("Token Position")
    ax2_2.set_ylabel("Local Perplexity")
    ax2_2.set_title("Local Perplexity (Sliding Window)")
    ax2_2.legend(fontsize=8)
    ax2_2.grid(True, alpha=0.3)

    # Plot 2.3: Hesitation Pattern Visualization
    ax2_3 = axes2[1, 0]
    ax2_3.plot(positions, all_probs, "o-", alpha=0.4, markersize=3, label="Confidence")
    # Mark hesitation patterns
    if hesitation_patterns:
        hes_positions = [h["pos"] for h in hesitation_patterns]
        hes_confs = [all_probs[h["pos"]] for h in hesitation_patterns]
        value_hes = [h for h in hesitation_patterns if h["is_value"]]
        struct_hes = [h for h in hesitation_patterns if not h["is_value"]]

        if value_hes:
            val_pos = [h["pos"] for h in value_hes]
            val_conf = [all_probs[h["pos"]] for h in value_hes]
            ax2_3.scatter(
                val_pos,
                val_conf,
                c="red",
                s=150,
                marker="v",
                zorder=5,
                label=f"Value hesitations ({len(value_hes)})",
                edgecolors="black",
            )
        if struct_hes:
            st_pos = [h["pos"] for h in struct_hes]
            st_conf = [all_probs[h["pos"]] for h in struct_hes]
            ax2_3.scatter(
                st_pos,
                st_conf,
                c="blue",
                s=100,
                marker="v",
                zorder=4,
                label=f"Structural hesitations ({len(struct_hes)})",
                alpha=0.6,
            )
    ax2_3.axhline(y=90, color="green", linestyle="--", alpha=0.5)
    ax2_3.set_xlabel("Token Position")
    ax2_3.set_ylabel("Confidence (%)")
    ax2_3.set_title("Hesitation Pattern Detection (High→Drop→Recovery)")
    ax2_3.legend(fontsize=8)
    ax2_3.grid(True, alpha=0.3)

    # Plot 2.4: Summary comparison - Structural vs Value drops
    ax2_4 = axes2[1, 1]
    categories = ["All Tokens", "Structural", "Value"]

    # Count relative drops by category
    all_rel_drops = len(relative_drops)
    struct_rel_drops = len([d for d in relative_drops if not d["is_value"]])
    value_rel_drops = len([d for d in relative_drops if d["is_value"]])

    # Count hesitations by category
    all_hes = len(hesitation_patterns)
    struct_hes_count = len([h for h in hesitation_patterns if not h["is_value"]])
    value_hes_count = len([h for h in hesitation_patterns if h["is_value"]])

    x = np.arange(len(categories))
    width = 0.35

    bars1 = ax2_4.bar(
        x - width / 2,
        [all_rel_drops, struct_rel_drops, value_rel_drops],
        width,
        label="Relative Drops",
        color="orange",
        alpha=0.7,
    )
    bars2 = ax2_4.bar(
        x + width / 2,
        [all_hes, struct_hes_count, value_hes_count],
        width,
        label="Hesitation Patterns",
        color="red",
        alpha=0.7,
    )

    ax2_4.set_ylabel("Count")
    ax2_4.set_title("Hesitation Events: Structural vs Value Tokens")
    ax2_4.set_xticks(x)
    ax2_4.set_xticklabels(categories)
    ax2_4.legend(fontsize=8)
    ax2_4.grid(True, alpha=0.3, axis="y")

    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax2_4.annotate(
            f"{int(height)}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            ha="center",
            va="bottom",
            fontsize=9,
        )
    for bar in bars2:
        height = bar.get_height()
        ax2_4.annotate(
            f"{int(height)}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()

    # Save hesitation analysis figure
    graph_path2 = doc_dir / "06_hesitation_analysis.png"
    plt.savefig(graph_path2, dpi=300, bbox_inches="tight")
    plt.close()

    # Generate summary report
    report_lines = []
    report_lines.append(
        f"# Comprehensive Confidence Analysis for Document {doc_name}\n\n"
    )

    report_lines.append("## Basic Statistics\n\n")
    report_lines.append(f"- **Total Tokens:** {len(all_probs)}\n")
    report_lines.append(
        f"  - Structural tokens (JSON/keys): {np.sum(structural_mask)} ({np.sum(structural_mask)/len(all_probs)*100:.1f}%)\n"
    )
    report_lines.append(
        f"  - Value tokens (actual data): {np.sum(value_mask)} ({np.sum(value_mask)/len(all_probs)*100:.1f}%)\n\n"
    )

    report_lines.append("### Overall Confidence\n")
    report_lines.append(f"- **Mean Confidence:** {np.mean(all_probs):.2f}%\n")
    report_lines.append(f"- **Median Confidence:** {np.median(all_probs):.2f}%\n")
    report_lines.append(f"- **Std Deviation:** {np.std(all_probs):.2f}%\n")
    report_lines.append(
        f"- **Min Confidence:** {np.min(all_probs):.2f}% (at position {np.argmin(all_probs)})\n"
    )
    report_lines.append(
        f"- **Max Confidence:** {np.max(all_probs):.2f}% (at position {np.argmax(all_probs)})\n\n"
    )

    report_lines.append("### Perplexity Analysis\n")
    report_lines.append(f"- **Overall Perplexity:** {overall_perplexity:.2f}\n")
    report_lines.append(
        f"- **Structural Tokens Perplexity:** {structural_perplexity:.2f}\n"
    )
    report_lines.append(f"- **Value Tokens Perplexity:** {value_perplexity:.2f}\n")
    report_lines.append(
        f"\n*Lower perplexity = model is more confident. Good JSON generation typically has structural perplexity < 1.5 and value perplexity < 3.0*\n\n"
    )
    report_lines.append(
        f"**Note:** This perplexity is calculated from **all {np.sum(value_mask)} individual value tokens**. "
        f"This can dilute the impact of a single bad token. See 03_table_confidence.md for field-level perplexity "
        f"which is more sensitive to problematic fields.\n\n"
    )

    report_lines.append("### Value Tokens Only (What Matters Most)\n")
    if len(value_probs) > 0:
        report_lines.append(f"- **Mean Confidence:** {np.mean(value_probs):.2f}%\n")
        report_lines.append(f"- **Median Confidence:** {np.median(value_probs):.2f}%\n")
        report_lines.append(f"- **Std Deviation:** {np.std(value_probs):.2f}%\n")
        report_lines.append(f"- **Min Confidence:** {np.min(value_probs):.2f}%\n\n")
    else:
        report_lines.append("- No value tokens detected\n\n")

    report_lines.append(f"## Sudden Drops Detected: {len(sudden_drops)}\n\n")
    if sudden_drops:
        for pos, drop in sudden_drops[:5]:
            report_lines.append(
                f"- Position {pos}: {drop:.1f}% drop → `{token_texts[pos]}`\n"
            )
        if len(sudden_drops) > 5:
            report_lines.append(f"- ... and {len(sudden_drops) - 5} more\n")
    report_lines.append("\n")

    # === NEW SECTION: Relative Drops (Hesitation Detection) ===
    report_lines.append("## 🎯 Relative Drops (Hesitation Detection)\n\n")
    report_lines.append(
        "*These are tokens where confidence dropped RELATIVE to the previous high-confidence token.*\n"
    )
    report_lines.append(
        "*A drop from 99%→85% is more suspicious than 50%→40%, even if both are ~14 points.*\n\n"
    )

    value_relative_drops = [d for d in relative_drops if d["is_value"]]
    structural_relative_drops = [d for d in relative_drops if not d["is_value"]]

    report_lines.append(f"**Total Relative Drops Detected:** {len(relative_drops)}\n")
    report_lines.append(f"- In VALUE tokens: {len(value_relative_drops)} ⚠️\n")
    report_lines.append(f"- In structural tokens: {len(structural_relative_drops)}\n\n")

    if value_relative_drops:
        report_lines.append(
            "### ⚠️ Hesitations in VALUE Tokens (Potential Hallucinations)\n\n"
        )
        report_lines.append("| Position | Token | Prev Conf | Curr Conf | Rel Drop |\n")
        report_lines.append("|:---------|:------|----------:|----------:|---------:|\n")
        for d in value_relative_drops[:10]:
            report_lines.append(
                f"| {d['pos']} | `{d['token']}` | {d['prev_conf']:.1f}% | {d['curr_conf']:.1f}% | {d['rel_drop']:.1f}% |\n"
            )
        if len(value_relative_drops) > 10:
            report_lines.append(f"\n*... and {len(value_relative_drops) - 10} more*\n")
        report_lines.append("\n")

    # === NEW SECTION: Perplexity Spikes ===
    report_lines.append("## 📈 Perplexity Spikes\n\n")
    report_lines.append(f"**Baseline Perplexity:** {baseline_ppl:.2f}\n")
    report_lines.append(
        f"**Spike Threshold:** {baseline_ppl * ppl_spike_threshold:.2f} (1.5x baseline)\n"
    )
    report_lines.append(f"**Spikes Detected:** {len(ppl_spikes)}\n\n")

    value_ppl_spikes = [s for s in ppl_spikes if s["is_value"]]
    if value_ppl_spikes:
        report_lines.append("### Perplexity Spikes in VALUE Tokens\n\n")
        report_lines.append("| Position | Token | Local PPL | Spike Ratio |\n")
        report_lines.append("|:---------|:------|----------:|------------:|\n")
        for s in value_ppl_spikes[:10]:
            report_lines.append(
                f"| {s['pos']} | `{s['token']}` | {s['local_ppl']:.2f} | {s['spike_ratio']:.1f}x |\n"
            )
        report_lines.append("\n")

    # === NEW SECTION: Hesitation Patterns ===
    report_lines.append("## 🔄 Hesitation Patterns (High→Drop→Recovery)\n\n")
    report_lines.append(
        "*Pattern: Model was confident → suddenly uncertain → regained confidence*\n"
    )
    report_lines.append("*This is a classic hallucination signature.*\n\n")
    report_lines.append(f"**Patterns Detected:** {len(hesitation_patterns)}\n\n")

    value_hesitations = [h for h in hesitation_patterns if h["is_value"]]
    if value_hesitations:
        report_lines.append("### ⚠️ Hesitation Patterns in VALUE Tokens\n\n")
        report_lines.append("| Position | Token | Pattern | Drop |\n")
        report_lines.append("|:---------|:------|:--------|-----:|\n")
        for h in value_hesitations[:10]:
            report_lines.append(
                f"| {h['pos']} | `{h['token']}` | {h['pattern']} | {h['drop_magnitude']:.0f}% |\n"
            )
        report_lines.append("\n")
    elif hesitation_patterns:
        report_lines.append(
            "*All hesitation patterns found in structural tokens (less concerning)*\n\n"
        )
    else:
        report_lines.append("✅ *No hesitation patterns detected*\n\n")

    # === NEW SECTION: Top-3 Alternative Tokens Analysis ===
    report_lines.append("## 🔍 Alternative Tokens Analysis (When Confidence < 90%)\n\n")
    report_lines.append(
        "*When the model's top choice is below 90%, examining the 2nd and 3rd alternatives helps distinguish:*\n"
    )
    report_lines.append(
        "*- **True uncertainty**: Top choice is low but alternatives are MUCH lower (large margin)*\n"
    )
    report_lines.append(
        "*- **False positive risk**: Top choice is low AND alternatives are close (small margin)*\n\n"
    )

    low_conf_with_alternatives = []
    for i, prob in enumerate(all_probs):
        if prob < 90 and i < len(top_logprobs_data):
            top_k = top_logprobs_data[i]
            if len(top_k) >= 1:
                entry = {
                    "pos": i,
                    "token": token_texts[i],
                    "prob": prob,
                    "is_value": (
                        token_types[i] == "value" if i < len(token_types) else False
                    ),
                    "alternatives": [],
                }
                # Add alternatives (skip first one as it's the chosen token)
                for j, alt in enumerate(top_k):
                    alt_prob = math.exp(alt["logprob"]) * 100
                    entry["alternatives"].append(
                        {"token": alt["token"], "prob": alt_prob, "rank": j + 1}
                    )

                # Calculate margin between top-1 and top-2
                if len(entry["alternatives"]) >= 2:
                    entry["margin_1_2"] = (
                        entry["alternatives"][0]["prob"]
                        - entry["alternatives"][1]["prob"]
                    )
                else:
                    entry["margin_1_2"] = entry[
                        "prob"
                    ]  # If no alternative, full margin

                low_conf_with_alternatives.append(entry)

    # Separate into value tokens and structural tokens
    value_low_conf = [e for e in low_conf_with_alternatives if e["is_value"]]
    structural_low_conf = [e for e in low_conf_with_alternatives if not e["is_value"]]

    report_lines.append(
        f"**Tokens below 90% confidence:** {len(low_conf_with_alternatives)}\n"
    )
    report_lines.append(f"- In VALUE tokens: {len(value_low_conf)} ⚠️\n")
    report_lines.append(f"- In structural tokens: {len(structural_low_conf)}\n\n")

    # Report VALUE tokens first (most important)
    if value_low_conf:
        report_lines.append("### ⚠️ Low Confidence VALUE Tokens with Alternatives\n\n")
        report_lines.append(
            "| Pos | Chosen Token | Prob | 2nd Choice | 2nd Prob | 3rd Choice | 3rd Prob | Margin |\n"
        )
        report_lines.append(
            "|:----|:-------------|-----:|:-----------|--------:|:-----------|--------:|-------:|\n"
        )

        for entry in value_low_conf:
            chosen = entry["token"].replace("|", "\\|").replace("\n", "\\n")
            prob = entry["prob"]

            # Get 2nd choice (index 1 in alternatives since index 0 is the chosen token repeated)
            if len(entry["alternatives"]) >= 2:
                alt2 = entry["alternatives"][1]
                alt2_token = alt2["token"].replace("|", "\\|").replace("\n", "\\n")
                alt2_prob = alt2["prob"]
            else:
                alt2_token = "-"
                alt2_prob = 0

            # Get 3rd choice
            if len(entry["alternatives"]) >= 3:
                alt3 = entry["alternatives"][2]
                alt3_token = alt3["token"].replace("|", "\\|").replace("\n", "\\n")
                alt3_prob = alt3["prob"]
            else:
                alt3_token = "-"
                alt3_prob = 0

            margin = entry.get("margin_1_2", 0)
            margin_indicator = "🔴" if margin < 20 else ("🟡" if margin < 40 else "🟢")

            report_lines.append(
                f"| {entry['pos']} | `{chosen}` | {prob:.1f}% | `{alt2_token}` | {alt2_prob:.1f}% | `{alt3_token}` | {alt3_prob:.1f}% | {margin:.1f}% {margin_indicator} |\n"
            )
        report_lines.append("\n")
        report_lines.append(
            "*Margin Legend: 🔴 < 20% (high risk) | 🟡 20-40% (moderate) | 🟢 > 40% (likely OK)*\n\n"
        )

    # Report structural tokens (less critical but still useful)
    if structural_low_conf:
        report_lines.append(
            "### Structural Tokens with Alternatives (Less Critical)\n\n"
        )
        report_lines.append(
            "<details>\n<summary>Click to expand ({} tokens)</summary>\n\n".format(
                len(structural_low_conf)
            )
        )
        report_lines.append(
            "| Pos | Chosen Token | Prob | 2nd Choice | 2nd Prob | 3rd Choice | 3rd Prob |\n"
        )
        report_lines.append(
            "|:----|:-------------|-----:|:-----------|--------:|:-----------|--------:|\n"
        )

        for entry in structural_low_conf[:20]:  # Limit to first 20
            chosen = entry["token"].replace("|", "\\|").replace("\n", "\\n")
            prob = entry["prob"]

            if len(entry["alternatives"]) >= 2:
                alt2 = entry["alternatives"][1]
                alt2_token = alt2["token"].replace("|", "\\|").replace("\n", "\\n")
                alt2_prob = alt2["prob"]
            else:
                alt2_token = "-"
                alt2_prob = 0

            if len(entry["alternatives"]) >= 3:
                alt3 = entry["alternatives"][2]
                alt3_token = alt3["token"].replace("|", "\\|").replace("\n", "\\n")
                alt3_prob = alt3["prob"]
            else:
                alt3_token = "-"
                alt3_prob = 0

            report_lines.append(
                f"| {entry['pos']} | `{chosen}` | {prob:.1f}% | `{alt2_token}` | {alt2_prob:.1f}% | `{alt3_token}` | {alt3_prob:.1f}% |\n"
            )

        if len(structural_low_conf) > 20:
            report_lines.append(f"\n*... and {len(structural_low_conf) - 20} more*\n")
        report_lines.append("\n</details>\n\n")

    # Summary statistics for margin analysis
    if low_conf_with_alternatives:
        margins = [
            e.get("margin_1_2", 0)
            for e in low_conf_with_alternatives
            if "margin_1_2" in e
        ]
        if margins:
            report_lines.append("### Margin Statistics\n\n")
            report_lines.append(
                f"- **Average margin (top1 - top2):** {np.mean(margins):.1f}%\n"
            )
            report_lines.append(f"- **Min margin:** {np.min(margins):.1f}%\n")
            report_lines.append(
                f"- **Tokens with margin < 20% (HIGH RISK):** {sum(1 for m in margins if m < 20)}\n"
            )
            report_lines.append(
                f"- **Tokens with margin 20-40% (MODERATE):** {sum(1 for m in margins if 20 <= m < 40)}\n"
            )
            report_lines.append(
                f"- **Tokens with margin > 40% (LIKELY OK):** {sum(1 for m in margins if m >= 40)}\n\n"
            )

    report_lines.append("## Low Confidence Tokens (<75%)\n\n")
    low_conf_tokens = [
        (i, prob, token_texts[i]) for i, prob in enumerate(all_probs) if prob < 75
    ]
    report_lines.append(f"**Count:** {len(low_conf_tokens)}\n\n")
    for i, prob, text in low_conf_tokens[:10]:
        report_lines.append(f"- Position {i}: {prob:.1f}% → `{text}`\n")
    if len(low_conf_tokens) > 10:
        report_lines.append(f"- ... and {len(low_conf_tokens) - 10} more\n")
    report_lines.append("\n")

    report_lines.append("## Volatility Analysis\n\n")
    high_volatility = np.sum(rolling_std > 5)
    report_lines.append(
        f"- **High volatility periods:** {high_volatility} tokens ({high_volatility/len(all_probs)*100:.1f}%)\n"
    )
    report_lines.append(f"- **Average volatility:** {np.mean(rolling_std):.2f}%\n")
    report_lines.append(f"- **Max volatility:** {np.max(rolling_std):.2f}%\n\n")

    report_lines.append("## Anomaly Detection\n\n")
    anomalies = np.sum(anomaly_score > 0.7)
    moderate_risk = np.sum((anomaly_score > 0.5) & (anomaly_score <= 0.7))
    report_lines.append(
        f"- **High risk tokens:** {anomalies} ({anomalies/len(all_probs)*100:.1f}%)\n"
    )
    report_lines.append(
        f"- **Moderate risk tokens:** {moderate_risk} ({moderate_risk/len(all_probs)*100:.1f}%)\n\n"
    )

    report_lines.append("## Recommendation\n\n")

    # Enhanced risk assessment including hesitation detection
    value_hesitation_count = len([h for h in hesitation_patterns if h["is_value"]])
    value_relative_drop_count = len([d for d in relative_drops if d["is_value"]])

    if value_hesitation_count > 2 or value_relative_drop_count > 5:
        report_lines.append(
            "❌ **HIGH RISK - HALLUCINATION LIKELY:** Multiple hesitation patterns or relative drops detected in VALUE tokens.\n\n"
        )
        report_lines.append(
            "→ **STRONGLY RECOMMEND MANUAL REVIEW** of extracted values\n\n"
        )
        report_lines.append("Specific concerns:\n")
        if value_hesitation_count > 0:
            report_lines.append(
                f"- {value_hesitation_count} hesitation patterns (High→Drop→Recovery) in data values\n"
            )
        if value_relative_drop_count > 0:
            report_lines.append(
                f"- {value_relative_drop_count} significant relative confidence drops in data values\n"
            )
    elif len(sudden_drops) > 3 or anomalies > len(all_probs) * 0.1:
        report_lines.append(
            "❌ **HIGH RISK:** Multiple sudden drops or high anomaly score detected.\n\n"
        )
        report_lines.append("→ Recommend **MANUAL REVIEW** of extracted data\n")
    elif value_hesitation_count > 0 or value_relative_drop_count > 2:
        report_lines.append(
            "⚠️ **MODERATE RISK:** Some hesitation detected in value tokens.\n\n"
        )
        report_lines.append("→ Review flagged values for potential errors\n")
    elif len(low_conf_tokens) > len(all_probs) * 0.2:
        report_lines.append(
            "⚠️ **MODERATE RISK:** Many low-confidence tokens detected.\n\n"
        )
        report_lines.append("→ Consider manual review of specific fields\n")
    else:
        report_lines.append("✅ **LOW RISK:** Confidence appears stable and high.\n\n")
        report_lines.append("→ Automated extraction likely reliable\n")

    with open(doc_dir / "05_comprehensive_analysis.md", "w", encoding="utf-8") as f:
        f.writelines(report_lines)


# %% [markdown]
# ## 8. Main Processing Loop


# %%
def sanitize_doc_name(name: str) -> str:
    """Sanitize document name for use as a directory name."""
    # Replace problematic characters with underscores
    for char in ["\\", "/", ":", "*", "?", '"', "<", ">", "|"]:
        name = name.replace(char, "_")
    return name


for doc_input in inputs:
    doc_name = str(doc_input["doc"])
    safe_doc_name = sanitize_doc_name(doc_name)
    doc_dir = results_dir / f"doc_{safe_doc_name}"
    doc_dir.mkdir(exist_ok=True)

    print(f"\n{'='*80}")
    print(f"Processing Document: {doc_name}")
    print(f"Output directory: {doc_dir}")
    print(f"{'='*80}\n")

    # Prepare messages and payload
    messages = [
        {"role": "system", "content": doc_input["instruction"]},
        {"role": "user", "content": doc_input["input"]},
    ]
    payload = {
        "messages": messages,
        "max_tokens": 1024,
        "temperature": 1.0,
        "top_k": 1,
        "top_p": 1.0,
        "stream": False,
        "logprobs": True,
        "top_logprobs": 3,
    }

    # Save payload info
    save_payload_info(doc_dir, doc_name, payload, doc_input["output"])
    print(f"✓ Payload prepared")

    # Make API request
    data = make_api_request(payload, doc_dir, doc_name)
    print(f"✓ API request completed and response saved")

    # Run analyses
    print("  Running table confidence analysis...")
    analyze_table_confidence(data, doc_dir, doc_name)
    print(f"✓ Table confidence analysis saved")

    print("  Running per-token confidence analysis...")
    analyze_per_token_confidence(data, doc_dir, doc_name)
    print(f"✓ Per-token confidence analysis saved")

    print("  Running comprehensive confidence analysis...")
    analyze_comprehensive_confidence(data, doc_dir, doc_name)
    print(f"✓ Comprehensive analysis completed")

    print(f"\n{'='*80}")
    print(f"✅ Document {doc_name} processing complete!")
    print(f"{'='*80}\n")

# %% [markdown]
# ## 9. Final Summary

# %%
print("\n" + "=" * 80)
print("ALL DOCUMENTS PROCESSED SUCCESSFULLY")
print("=" * 80)
print(f"\nTotal documents processed: {len(inputs)}")
print(f"Results directory: {results_dir.absolute()}")
print("\nOutput structure:")
print("  results/")
for doc_input in inputs:
    doc_name = str(doc_input["doc"])
    safe_doc_name = sanitize_doc_name(doc_name)
    print(f"    doc_{safe_doc_name}/")
    print(f"      ├── 01_payload_info.md")
    print(f"      ├── 02_api_response.md")
    print(f"      ├── 03_table_confidence.md")
    print(f"      ├── 04_per_token_confidence.md")
    print(f"      ├── 05_comprehensive_analysis.md")
    print(f"      ├── 05_comprehensive_analysis.png (300 dpi)")
    print(f"      └── 06_hesitation_analysis.png (300 dpi)")
print("\n" + "=" * 80)
