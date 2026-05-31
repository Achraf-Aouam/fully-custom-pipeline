"""
Generate Final Report for ML Model Training
Creates comprehensive TXT report with findings, thresholds, interpretation guide, and limitations
"""

import json
import pickle
import numpy as np
from pathlib import Path
from datetime import datetime


def load_training_summary():
    """Load the training summary JSON."""
    script_dir = Path(__file__).parent
    summary_file = script_dir / 'models' / 'training_summary.json'
    
    with open(summary_file, 'r') as f:
        return json.load(f)


def load_models():
    """Load trained models."""
    script_dir = Path(__file__).parent
    models_dir = script_dir / 'models'
    
    with open(models_dir / 'xgboost_best.pkl', 'rb') as f:
        xgb_model = pickle.load(f)
    
    with open(models_dir / 'mlp_best.pkl', 'rb') as f:
        mlp_bundle = pickle.load(f)
    
    return xgb_model, mlp_bundle['model'], mlp_bundle['scaler']


def format_confusion_matrix(cm, model_name):
    """Format confusion matrix as readable text."""
    tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
    
    # LABELS: 0=Correct, 1=Incorrect
    # TN: Act 0, Pred 0 (Correct/Correct)
    # FP: Act 0, Pred 1 (Correct, but flagged as Incorrect) -> False Alarm
    # FN: Act 1, Pred 0 (Incorrect, but flagged as Correct) -> Missed Error (DANGEROUS)
    # TP: Act 1, Pred 1 (Incorrect, and flagged as Incorrect) -> Caught Error
    
    text = f"""
    {model_name} Confusion Matrix:
    
                      Predicted
                   Correct    Incorrect (Error)
    Actual  Correct      {tn:3d}       {fp:3d}
            Incorrect    {fn:3d}       {tp:3d}
    
    True Negatives (TN):  {tn} - Safe files correctly identified as Safe
    False Positives (FP): {fp} - Safe files flagged as Error (False Alarm / Annoyance)
    False Negatives (FN): {fn} - Errors marked as Safe (DANGEROUS LEAKAGE)
    True Positives (TP):  {tp} - Errors correctly caught
    """
    return text


def generate_report(summary):
    """Generate comprehensive final report."""
    
    report_lines = []
    
    # Header
    report_lines.append("=" * 80)
    report_lines.append("CONFIDENCE CLASSIFICATION MODEL - FINAL REPORT")
    report_lines.append("=" * 80)
    report_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append("=" * 80)
    report_lines.append("")
    
    # ========================================================================
    # 1. EXECUTIVE SUMMARY & FINDINGS
    # ========================================================================
    report_lines.append("1. FINDINGS & MODEL PERFORMANCE")
    report_lines.append("=" * 80)
    report_lines.append("")
    
    xgb_metrics = summary['xgboost']['test_metrics']
    mlp_metrics = summary['mlp']['test_metrics']
    
    # Determine best model
    if xgb_metrics['f2_score'] > mlp_metrics['f2_score']:
        best_model = "XGBoost"
        best_metrics = xgb_metrics
    else:
        best_model = "MLP (Multi-Layer Perceptron)"
        best_metrics = mlp_metrics
    
    report_lines.append(f"Best Model: {best_model}")
    report_lines.append(f"  - F2 Score:  {best_metrics['f2_score']:.4f}")
    report_lines.append(f"  - Recall:    {best_metrics['recall']:.4f} ( Ability to catch errors )")
    report_lines.append(f"  - Precision: {best_metrics['precision']:.4f} ( Trustworthiness of error flags )")
    report_lines.append("")
    
    report_lines.append("Model Comparison:")
    report_lines.append("")
    report_lines.append(f"XGBoost:")
    report_lines.append(f"  - F2 Score:  {xgb_metrics['f2_score']:.4f}")
    report_lines.append(f"  - Recall:    {xgb_metrics['recall']:.4f}")
    report_lines.append(f"  - Precision: {xgb_metrics['precision']:.4f}")
    report_lines.append("")
    report_lines.append(f"MLP (Neural Network):")
    report_lines.append(f"  - F2 Score:  {mlp_metrics['f2_score']:.4f}")
    report_lines.append(f"  - Recall:    {mlp_metrics['recall']:.4f}")
    report_lines.append(f"  - Precision: {mlp_metrics['precision']:.4f}")
    report_lines.append("")
    
    # Data split info
    data_split = summary['data_split']
    report_lines.append("Dataset Split:")
    report_lines.append(f"  - Total Samples:      {data_split['total_samples']}")
    report_lines.append(f"  - Training Set:       {data_split['train_size']} samples")
    report_lines.append(f"  - Validation Set:     {data_split['val_size']} samples")
    report_lines.append(f"  - Test Set (Holdout): {data_split['test_size']} samples")
    report_lines.append("")
    report_lines.append(f"Test Set Composition (50% error rate enforced):")
    report_lines.append(f"  - Correct samples:   {data_split['test_class_distribution']['correct']}")
    report_lines.append(f"  - Incorrect samples: {data_split['test_class_distribution']['incorrect']}")
    report_lines.append(f"  - Test Sample IDs:   {data_split['test_indices']}")
    report_lines.append("")
    
    # Confusion matrices
    report_lines.append(format_confusion_matrix(summary['xgboost']['confusion_matrix'], "XGBoost"))
    report_lines.append("")
    report_lines.append(format_confusion_matrix(summary['mlp']['confusion_matrix'], "MLP"))
    report_lines.append("")
    
    # ========================================================================
    # 2. THRESHOLDS & DECISION BOUNDARIES
    # ========================================================================
    report_lines.append("")
    report_lines.append("2. THRESHOLDS & DECISION BOUNDARIES")
    report_lines.append("=" * 80)
    report_lines.append("")
    
    report_lines.append("Default Classification Threshold: 0.5")
    report_lines.append("")
    report_lines.append("Both models output a probability of ERROR (Incidence Score):")
    report_lines.append("  - Score >= 0.5: Predict 'Incorrect' (Flag for review)")
    report_lines.append("  - Score < 0.5:  Predict 'Correct' (Auto-accept)")
    report_lines.append("")
    
    report_lines.append("Recommended Threshold Adjustments Based on Use Case:")
    report_lines.append("")
    report_lines.append("  High-Safety / High-Recall Scenario (Prioritize Catching Errors):")
    report_lines.append("    - Threshold: 0.3-0.4")
    report_lines.append("    - Logic: Flag as error even if only 30-40% sure it's an error.")
    report_lines.append("    - Effect: Higher Recall (Catch more errors), Lower Precision (More false alarms).")
    report_lines.append("    - Use when: You'd rather check manually than let a bad file slip through.")
    report_lines.append("")
    report_lines.append("  Balanced Scenario (default):")
    report_lines.append("    - Threshold: 0.5")
    report_lines.append("    - Effect: Balanced precision and recall")
    report_lines.append("    - Use when: Standard operation")
    report_lines.append("")
    report_lines.append("  High-Automation Scenario (Minimize False Alarms):")
    report_lines.append("    - Threshold: 0.7-0.8")
    report_lines.append("    - Logic: Only stop the pipeline if VERY sure it's an error.")
    report_lines.append("    - Effect: Fewer manual checks, but more errors slip through.")
    report_lines.append("")
    
    # ========================================================================
    # 3. INPUT FEATURES GUIDE
    # ========================================================================
    report_lines.append("")
    report_lines.append("3. INPUT FEATURES & INTERPRETATION")
    report_lines.append("=" * 80)
    report_lines.append("")
    
    report_lines.append(f"Total Features: {len(summary['feature_names'])}")
    report_lines.append("")
    report_lines.append("Feature Categories:")
    report_lines.append("")
    
    report_lines.append("A. STRUCTURAL SIGNALS (Overall Confidence)")
    report_lines.append("   - mean_logprob: Average log probability across all tokens")
    report_lines.append("   - geo_mean_logprob: Geometric mean of log probabilities")
    report_lines.append("   - min_logprob: Lowest confidence token (worst moment)")
    report_lines.append("   - p10_logprob: 10th percentile (tail risk measure)")
    report_lines.append("   - logprob_variance: Variability in confidence")
    report_lines.append("   - num_tokens: Total sequence length")
    report_lines.append("")
    
    report_lines.append("B. DELTA SIGNALS (Top-1 vs Top-2 Token Competition)")
    report_lines.append("   - mean_delta_top2: Average gap between top 2 token choices")
    report_lines.append("   - min_delta_top2: Smallest gap (most contested decision)")
    report_lines.append("   - mean_delta_when_low_conf: Delta when top1 < 90% probability")
    report_lines.append("   - num_low_conf_tokens: Count of tokens with top1 < 90%")
    report_lines.append("")
    
    report_lines.append("C. CONTENT-SEGMENTED SIGNALS (By Token Type)")
    report_lines.append("   - structural_*: Metrics for JSON syntax tokens ({, }, :, etc.)")
    report_lines.append("   - keys_*: Metrics for field names")
    report_lines.append("   - values_*: Metrics for actual data values")
    report_lines.append("   - whitespace_*: Metrics for spacing tokens")
    report_lines.append("   - ratio_value_to_structural: Value confidence vs syntax confidence")
    report_lines.append("")
    report_lines.append("   NOTE: Values are where hallucinations occur! Low value_geo_mean")
    report_lines.append("         combined with high structural_mean suggests correct format")
    report_lines.append("         but wrong content.")
    report_lines.append("")
    
    report_lines.append("D. PERPLEXITY VARIANTS (Model Uncertainty)")
    report_lines.append("   - perplexity_full: exp(-mean_logprob) for all tokens")
    report_lines.append("   - perplexity_values_only: Perplexity of value tokens only")
    report_lines.append("   - perplexity_normalized: Per-token perplexity")
    report_lines.append("   - perplexity_first_10: Cold start effect")
    report_lines.append("   - perplexity_last_10: Fatigue/degradation effect")
    report_lines.append("")
    report_lines.append("   INTERPRETATION: Higher perplexity = more uncertain")
    report_lines.append("                   Values: 1.0-2.0 (confident), 5.0+ (uncertain)")
    report_lines.append("")
    
    report_lines.append("E. LOCAL ANOMALY SIGNALS (Sudden Confidence Drops)")
    report_lines.append("   - max_drop_1step: Largest single-token confidence crash")
    report_lines.append("   - num_drops_gt_1: Count of significant drops (>1.0 in log space)")
    report_lines.append("   - longest_low_confidence_streak: Max consecutive low-conf tokens")
    report_lines.append("   - position_of_worst_token: Where did worst token occur (0-1 normalized)")
    report_lines.append("")
    
    report_lines.append("F. ALTERNATIVE TOKEN SIGNALS (Decision Quality)")
    report_lines.append("   - entropy_estimate: Average entropy from top-2 distribution")
    report_lines.append("   - num_alternatives_considered: Count of close-call decisions")
    report_lines.append("   - num_high_conf_alternatives: Count of alternative tokens that were also plausible")
    report_lines.append("")
    
    # ========================================================================
    # 4. HOW TO USE THE MODELS (RESULTS INTERPRETATION)
    # ========================================================================
    report_lines.append("")
    report_lines.append("4. HOW TO USE THE MODELS & INTERPRET RESULTS")
    report_lines.append("=" * 80)
    report_lines.append("")
    
    report_lines.append("MODEL USAGE:")
    report_lines.append("")
    report_lines.append("XGBoost Model:")
    report_lines.append("  1. Load model: pickle.load('models/xgboost_best.pkl')")
    report_lines.append("  2. Extract features from your sample (see feature_extraction.py)")
    report_lines.append("  3. Call: model.predict_proba(features)")
    report_lines.append("  4. Output: [prob_correct, prob_incorrect]")
    report_lines.append("     Note: Sklearn orders classes [0, 1]. Since 0=Correct, 1=Incorrect,")
    report_lines.append("           the second probability is your 'Error Score'.")
    report_lines.append("")
    report_lines.append("MLP Model:")
    report_lines.append("  1. Load bundle: pickle.load('models/mlp_best.pkl')")
    report_lines.append("  2. Extract features and scale: scaler.transform(features)")
    report_lines.append("  3. Call: model.predict_proba(scaled_features)")
    report_lines.append("  4. Output: [prob_correct, prob_incorrect] (Value at index 1 is Error Score)")
    report_lines.append("")
    
    report_lines.append("INTERPRETING CONFIDENCE SCORES (Prob of Class 1: ERROR):")
    report_lines.append("")
    report_lines.append("  Error Score    Interpretation   Action")
    report_lines.append("  -----------    --------------   ----------------------")
    report_lines.append("  0.7 - 1.0      High Risk        Definitely check this file. Likely garbage.")
    report_lines.append("  0.5 - 0.7      Medium Risk      Check if possible.")
    report_lines.append("  0.3 - 0.5      Low Risk         Probably fine, but strictly defined thresholds might catch it.")
    report_lines.append("  0.0 - 0.3      Safe             Auto-accept.")
    report_lines.append("")
    
    report_lines.append("DECISION WORKFLOW:")
    report_lines.append("")
    report_lines.append("  1. Extract features from logprobs")
    report_lines.append("  2. Get Error Score (prob_class_1)")
    report_lines.append("  3. Apply Safety Threshold (e.g. 0.4):")
    report_lines.append("       if error_score >= 0.4:")
    report_lines.append("           Flag for human review (Safety First)")
    report_lines.append("       else:")
    report_lines.append("           Auto-accept")
    report_lines.append("")
    
    # ========================================================================
    # 5. BEST MODEL HYPERPARAMETERS
    # ========================================================================
    report_lines.append("")
    report_lines.append("5. BEST MODEL HYPERPARAMETERS")
    report_lines.append("=" * 80)
    report_lines.append("")
    
    report_lines.append(f"Best Model: {best_model}")
    report_lines.append("")
    
    if best_model == "XGBoost":
        params = summary['xgboost']['best_params']
        report_lines.append("XGBoost Parameters:")
        for key, value in params.items():
            if key not in ['objective', 'eval_metric', 'use_label_encoder', 'random_state']:
                report_lines.append(f"  - {key}: {value}")
    else:
        params = summary['mlp']['best_params']
        report_lines.append("MLP Parameters:")
        for key, value in params.items():
            if key not in ['random_state', 'early_stopping', 'validation_fraction', 'n_iter_no_change']:
                report_lines.append(f"  - {key}: {value}")
    
    report_lines.append("")
    
    # ========================================================================
    # 6. LIMITATIONS & CAVEATS
    # ========================================================================
    report_lines.append("")
    report_lines.append("6. LIMITATIONS & CAVEATS")
    report_lines.append("=" * 80)
    report_lines.append("")
    
    report_lines.append("CRITICAL LIMITATIONS:")
    report_lines.append("")
    
    report_lines.append("1. SMALL DATASET SIZE")
    report_lines.append("   - Training: Only 45 total samples (25 train, 0 val, 20 test)")
    report_lines.append("   - Impact: High risk of overfitting, models may not generalize")
    report_lines.append("   - Recommendation: Collect 500-1000+ labeled samples for production")
    report_lines.append("")
    
    report_lines.append("2. DATASET COMPOSITION BIAS")
    report_lines.append("   - Original dataset: 35 samples from Dataset 1, 10 from Dataset 2")
    report_lines.append("   - Dataset 2 has 100% error rate (all 10 samples incorrect)")
    report_lines.append("   - Impact: May overfit to Dataset 1 characteristics")
    report_lines.append("   - Recommendation: Balance dataset sources in production")
    report_lines.append("")
    
    report_lines.append("3. PROOF OF CONCEPT (POC) STATUS")
    report_lines.append("   - This is a POC model, NOT production-ready")
    report_lines.append("   - Performance metrics may not hold on new/different data")
    report_lines.append("   - Test with real production samples before deployment")
    report_lines.append("")
    
    report_lines.append("4. DISTRIBUTION SHIFT RISK")
    report_lines.append("   - Models trained on specific prompt/model combination")
    report_lines.append("   - Logprob distributions change with:")
    report_lines.append("     * Different language models")
    report_lines.append("     * Different temperatures")
    report_lines.append("     * Different prompt engineering")
    report_lines.append("     * Model fine-tuning or updates")
    report_lines.append("   - Recommendation: Retrain when any of above changes")
    report_lines.append("")
    
    report_lines.append("5. CLASS IMBALANCE")
    report_lines.append("   - Original data: 25 correct vs 20 incorrect (slightly imbalanced)")
    report_lines.append("   - Test set: Artificially balanced to 10/10")
    report_lines.append("   - Impact: Real-world class ratio may differ")
    report_lines.append("   - Recommendation: Adjust decision threshold based on real ratio")
    report_lines.append("")
    
    report_lines.append("6. FEATURE ENGINEERING ASSUMPTIONS")
    report_lines.append("   - Token categorization (structural/keys/values) uses heuristics")
    report_lines.append("   - May misclassify tokens in complex nested JSON")
    report_lines.append("   - Impact: Some features may be noisy")
    report_lines.append("")
    
    report_lines.append("7. NO CALIBRATION VALIDATION")
    report_lines.append("   - Confidence scores not calibrated (no Platt scaling/isotonic regression)")
    report_lines.append("   - Predicted probability may not equal empirical frequency")
    report_lines.append("   - Impact: Use scores for ranking, not as true probabilities")
    report_lines.append("")
    
    report_lines.append("8. HYPERPARAMETER SEARCH LIMITATIONS")
    report_lines.append("   - Random search with 200 combinations per model")
    report_lines.append("   - Not exhaustive grid search")
    report_lines.append("   - Impact: May not be globally optimal hyperparameters")
    report_lines.append("")
    
    report_lines.append("")
    report_lines.append("RECOMMENDED NEXT STEPS FOR PRODUCTION:")
    report_lines.append("")
    report_lines.append("  1. Collect 500-1000+ labeled samples from production data")
    report_lines.append("  2. Retrain models with larger dataset")
    report_lines.append("  3. Perform proper calibration (Platt scaling)")
    report_lines.append("  4. Conduct A/B testing in production")
    report_lines.append("  5. Monitor model performance over time")
    report_lines.append("  6. Set up continuous learning pipeline")
    report_lines.append("  7. Create monitoring for distribution drift")
    report_lines.append("")
    
    # ========================================================================
    # FOOTER
    # ========================================================================
    report_lines.append("=" * 80)
    report_lines.append("END OF REPORT")
    report_lines.append("=" * 80)
    
    return "\n".join(report_lines)


def main():
    """Generate and save the final report."""
    print("Generating final report...")
    
    # Load summary
    summary = load_training_summary()
    
    # Generate report
    report = generate_report(summary)
    
    # Save to file
    script_dir = Path(__file__).parent
    report_file = script_dir / 'models' / 'final_report.txt'
    
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(report)
    
    print(f"\n✅ Final report saved to: {report_file}")
    print("\nReport preview (first 50 lines):")
    print("-" * 80)
    print("\n".join(report.split("\n")[:50]))
    print("-" * 80)
    print(f"... {len(report.split(chr(10))) - 50} more lines in full report")


if __name__ == "__main__":
    main()
