"""
Brute-force threshold search for optimal metric combinations.
Tests 1-4 metric combinations to find best classifier for detecting errors.

Strategy:
- Prefer high recall (catch errors) over precision
- Use F2 score (weights recall 2x more than precision)
- Test metrics individually and in AND combinations
"""

import pandas as pd
import numpy as np
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from itertools import combinations, product
from typing import List, Tuple, Dict
import json


def load_data(exclude_features=None):
    """Load feature data and exclude specified features."""
    df = pd.read_csv('extracted_features.csv')
    
    # Get numeric features (exclude metadata)
    exclude_cols = ['file', 'sample_id', 'ground_truth_correct']
    if exclude_features:
        exclude_cols.extend(exclude_features)
    
    feature_cols = [col for col in df.columns 
                   if col not in exclude_cols 
                   and df[col].dtype in ['float64', 'int64']]
    
    return df, feature_cols


def generate_thresholds(data: pd.Series, n_thresholds: int = 20) -> np.ndarray:
    """
    Generate threshold values for a feature.
    Uses percentiles to ensure good coverage.
    """
    percentiles = np.linspace(5, 95, n_thresholds)
    thresholds = np.percentile(data, percentiles)
    return np.unique(thresholds)  # Remove duplicates


def classify_with_thresholds(df: pd.DataFrame, rules: List[Tuple[str, str, float]]) -> np.ndarray:
    """
    Classify samples as error (1) or correct (0) based on threshold rules.
    
    Args:
        df: DataFrame with features
        rules: List of (feature_name, operator, threshold) tuples
               operator can be '<' or '>'
    
    Returns:
        Binary array: 1 = predicted as error, 0 = predicted as correct
    """
    # Start with all samples predicted as correct
    predictions = np.ones(len(df), dtype=bool)
    
    # Apply AND logic: all rules must be true to classify as error
    for feature, operator, threshold in rules:
        if operator == '<':
            predictions &= (df[feature] < threshold).values
        elif operator == '>':
            predictions &= (df[feature] > threshold).values
    
    return predictions.astype(int)


def evaluate_classifier(y_true: np.ndarray, y_pred: np.ndarray, beta: float = 2.0) -> Dict:
    """
    Evaluate classifier performance.
    
    Args:
        y_true: True labels (0 = correct extraction, 1 = error)
        y_pred: Predictions (0 = predicted correct, 1 = predicted error)
        beta: F-beta score parameter (beta=2 weights recall twice as much as precision)
    
    Returns:
        Dictionary with metrics
    """
    # Note: We're predicting ERRORS, so error class is positive class
    # y_true: 0 = correct, 1 = error
    # y_pred: 0 = predict correct, 1 = predict error
    
    # Invert labels so error is 1 in ground truth
    y_true_inv = 1 - y_true  # Now: 0 = correct, 1 = error
    
    # Calculate metrics
    precision, recall, f_score, _ = precision_recall_fscore_support(
        y_true_inv, y_pred, average='binary', beta=beta, zero_division=0
    )
    
    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(y_true_inv, y_pred).ravel()
    
    # Additional metrics
    total = len(y_true)
    actual_errors = np.sum(y_true_inv)
    predicted_errors = np.sum(y_pred)
    
    return {
        'precision': precision,
        'recall': recall,
        'f2_score': f_score,
        'tp': int(tp),  # True positives: correctly identified errors
        'fp': int(fp),  # False positives: correct samples marked as errors
        'tn': int(tn),  # True negatives: correctly identified correct samples
        'fn': int(fn),  # False negatives: errors that were missed
        'actual_errors': int(actual_errors),
        'predicted_errors': int(predicted_errors),
        'total_samples': total
    }


def search_single_metric(df: pd.DataFrame, feature: str, y_true: np.ndarray, 
                        n_thresholds: int = 30) -> Dict:
    """
    Search for best threshold for a single metric.
    Tests both < and > operators.
    """
    thresholds = generate_thresholds(df[feature], n_thresholds)
    
    best_result = None
    best_f2 = -1
    
    for threshold in thresholds:
        for operator in ['<', '>']:
            # Classify
            y_pred = classify_with_thresholds(df, [(feature, operator, threshold)])
            
            # Evaluate
            metrics = evaluate_classifier(y_true, y_pred)
            
            # Keep if better F2 score
            if metrics['f2_score'] > best_f2:
                best_f2 = metrics['f2_score']
                best_result = {
                    'rules': [(feature, operator, threshold)],
                    'metrics': metrics,
                    'description': f"{feature} {operator} {threshold:.6f}"
                }
    
    return best_result


def search_multi_metric(df: pd.DataFrame, features: List[str], y_true: np.ndarray,
                       n_thresholds: int = 15) -> Dict:
    """
    Search for best combination of multiple metrics with AND logic.
    """
    # Generate thresholds for each feature
    feature_thresholds = {}
    feature_operators = {}
    
    for feature in features:
        thresholds = generate_thresholds(df[feature], n_thresholds)
        feature_thresholds[feature] = thresholds
        feature_operators[feature] = ['<', '>']
    
    best_result = None
    best_f2 = -1
    total_combinations = 0
    
    # Generate all combinations of thresholds and operators
    threshold_lists = [feature_thresholds[f] for f in features]
    operator_lists = [feature_operators[f] for f in features]
    
    # Limit combinations for larger feature sets to avoid explosion
    max_per_feature = min(n_thresholds, 10) if len(features) > 2 else n_thresholds
    threshold_lists = [list(t)[:max_per_feature] for t in threshold_lists]
    
    for thresholds in product(*threshold_lists):
        for operators in product(*operator_lists):
            rules = list(zip(features, operators, thresholds))
            
            # Classify
            y_pred = classify_with_thresholds(df, rules)
            
            # Evaluate
            metrics = evaluate_classifier(y_true, y_pred)
            
            # Keep if better F2 score
            if metrics['f2_score'] > best_f2:
                best_f2 = metrics['f2_score']
                description = " AND ".join([f"{f} {op} {t:.6f}" for f, op, t in rules])
                best_result = {
                    'rules': rules,
                    'metrics': metrics,
                    'description': description
                }
            
            total_combinations += 1
    
    if best_result:
        best_result['total_combinations_tested'] = total_combinations
    
    return best_result


def format_result(result: Dict, rank: int = None) -> str:
    """Format a result for display."""
    lines = []
    
    if rank:
        lines.append(f"\n{'='*80}")
        lines.append(f"RANK #{rank}")
        lines.append(f"{'='*80}")
    
    lines.append(f"Rule: {result['description']}")
    lines.append(f"\nMetrics:")
    m = result['metrics']
    lines.append(f"  F2 Score:  {m['f2_score']:.4f}")
    lines.append(f"  Recall:    {m['recall']:.4f} ({m['tp']}/{m['actual_errors']} errors caught)")
    lines.append(f"  Precision: {m['precision']:.4f} ({m['tp']}/{m['predicted_errors']} predictions correct)")
    lines.append(f"\nConfusion Matrix:")
    lines.append(f"  True Positives (caught errors):        {m['tp']}")
    lines.append(f"  False Negatives (missed errors):       {m['fn']}")
    lines.append(f"  False Positives (correct marked error): {m['fp']}")
    lines.append(f"  True Negatives (correct accepted):     {m['tn']}")
    
    if 'total_combinations_tested' in result:
        lines.append(f"\nCombinations tested: {result['total_combinations_tested']:,}")
    
    return "\n".join(lines)


def main():
    print("="*80)
    print("BRUTE-FORCE THRESHOLD SEARCH")
    print("="*80)
    print()
    
    # Load data
    print("Loading data...")
    df, all_features = load_data(exclude_features=['num_tokens'])
    
    # Prepare target (invert so 0=correct, 1=error)
    y_true = df['ground_truth_correct'].values
    
    print(f"  Total samples: {len(df)}")
    print(f"  Correct samples: {np.sum(y_true)}")
    print(f"  Error samples: {len(df) - np.sum(y_true)}")
    print(f"  Features to test: {len(all_features)}")
    print(f"  (Excluded: num_tokens)")
    print()
    
    # Load correlation results to prioritize features
    corr_df = pd.read_csv('correlation_results.csv')
    # Sort by absolute correlation and filter
    top_features = corr_df.nlargest(20, 'abs_correlation')['feature'].tolist()
    # Remove num_tokens if present
    top_features = [f for f in top_features if f != 'num_tokens' and f in all_features]
    
    print(f"Testing top {len(top_features)} features by correlation")
    print()
    
    all_results = []
    
    # 1. Test single metrics
    print("="*80)
    print("PHASE 1: SINGLE METRIC SEARCH")
    print("="*80)
    print()
    
    for i, feature in enumerate(top_features[:15], 1):  # Test top 15
        print(f"Testing {i}/15: {feature}...", end=' ')
        result = search_single_metric(df, feature, y_true, n_thresholds=30)
        if result:
            all_results.append({
                'type': '1-metric',
                'num_metrics': 1,
                **result
            })
            print(f"Best F2: {result['metrics']['f2_score']:.4f}")
        else:
            print("No valid threshold found")
    
    print()
    
    # 2. Test 2-metric combinations
    print("="*80)
    print("PHASE 2: 2-METRIC COMBINATIONS")
    print("="*80)
    print()
    
    top_10_features = top_features[:10]
    two_metric_combos = list(combinations(top_10_features, 2))
    
    print(f"Testing {len(two_metric_combos)} combinations...")
    for i, features in enumerate(two_metric_combos, 1):
        print(f"  {i}/{len(two_metric_combos)}: {' + '.join(features)}...", end=' ')
        result = search_multi_metric(df, list(features), y_true, n_thresholds=12)
        if result:
            all_results.append({
                'type': '2-metric',
                'num_metrics': 2,
                **result
            })
            print(f"F2: {result['metrics']['f2_score']:.4f}")
        else:
            print("No valid combination")
    
    print()
    
    # 3. Test 3-metric combinations (limited)
    print("="*80)
    print("PHASE 3: 3-METRIC COMBINATIONS")
    print("="*80)
    print()
    
    top_8_features = top_features[:8]
    three_metric_combos = list(combinations(top_8_features, 3))
    
    print(f"Testing {len(three_metric_combos)} combinations...")
    for i, features in enumerate(three_metric_combos, 1):
        print(f"  {i}/{len(three_metric_combos)}: {' + '.join([f[:15] for f in features])}...", end=' ')
        result = search_multi_metric(df, list(features), y_true, n_thresholds=8)
        if result:
            all_results.append({
                'type': '3-metric',
                'num_metrics': 3,
                **result
            })
            print(f"F2: {result['metrics']['f2_score']:.4f}")
        else:
            print("No valid combination")
    
    print()
    
    # 4. Test 4-metric combinations (very limited)
    print("="*80)
    print("PHASE 4: 4-METRIC COMBINATIONS")
    print("="*80)
    print()
    
    top_6_features = top_features[:6]
    four_metric_combos = list(combinations(top_6_features, 4))
    
    print(f"Testing {len(four_metric_combos)} combinations...")
    for i, features in enumerate(four_metric_combos, 1):
        print(f"  {i}/{len(four_metric_combos)}: {' + '.join([f[:12] for f in features])}...", end=' ')
        result = search_multi_metric(df, list(features), y_true, n_thresholds=6)
        if result:
            all_results.append({
                'type': '4-metric',
                'num_metrics': 4,
                **result
            })
            print(f"F2: {result['metrics']['f2_score']:.4f}")
        else:
            print("No valid combination")
    
    print()
    
    # Sort all results by F2 score
    all_results.sort(key=lambda x: x['metrics']['f2_score'], reverse=True)
    
    # Display top 20 results
    print("="*80)
    print("TOP 20 CLASSIFIERS (RANKED BY F2 SCORE)")
    print("="*80)
    
    for i, result in enumerate(all_results[:20], 1):
        print(format_result(result, rank=i))
    
    # Save all results
    print("\n\nSaving results to threshold_search_results.json...")
    
    # Convert to JSON-serializable format
    results_for_json = []
    for r in all_results:
        results_for_json.append({
            'type': r['type'],
            'num_metrics': r['num_metrics'],
            'description': r['description'],
            'rules': [(f, op, float(t)) for f, op, t in r['rules']],
            'metrics': r['metrics'],
            'total_combinations_tested': r.get('total_combinations_tested', 0)
        })
    
    with open('threshold_search_results.json', 'w') as f:
        json.dump(results_for_json, f, indent=2)
    
    print("✓ Saved all results")
    
    # Create summary report
    print("\nCreating summary report...")
    
    with open('threshold_search_summary.txt', 'w') as f:
        f.write("THRESHOLD SEARCH SUMMARY\n")
        f.write("="*80 + "\n\n")
        f.write(f"Total classifiers tested: {len(all_results)}\n")
        f.write(f"Dataset size: {len(df)} samples\n")
        f.write(f"Errors in dataset: {len(df) - np.sum(y_true)}\n\n")
        
        f.write("TOP 10 CLASSIFIERS:\n")
        f.write("="*80 + "\n")
        
        for i, result in enumerate(all_results[:10], 1):
            f.write(format_result(result, rank=i))
            f.write("\n")
        
        # Best by category
        f.write("\n\n" + "="*80 + "\n")
        f.write("BEST BY CATEGORY:\n")
        f.write("="*80 + "\n\n")
        
        for num_metrics in [1, 2, 3, 4]:
            category_results = [r for r in all_results if r['num_metrics'] == num_metrics]
            if category_results:
                best = category_results[0]
                f.write(f"\nBest {num_metrics}-metric classifier:\n")
                f.write(format_result(best))
                f.write("\n")
    
    print("✓ Saved summary to threshold_search_summary.txt")
    
    print("\n" + "="*80)
    print("SEARCH COMPLETE!")
    print("="*80)
    print(f"\nBest classifier overall:")
    print(format_result(all_results[0]))


if __name__ == "__main__":
    main()
