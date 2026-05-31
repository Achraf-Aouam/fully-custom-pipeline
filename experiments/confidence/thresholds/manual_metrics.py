
import json
import numpy as np
import os
import sys
from collections import defaultdict

def calculate_metrics():
    # Path handling
    current_dir = os.path.dirname(os.path.abspath(__file__))
    results_path = os.path.join(current_dir, '..', 'results.json')
    
    print(f"Loading results from: {results_path}")
    
    try:
        with open(results_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Error: Could not find results.json at {results_path}")
        return

    print(f"Total samples: {len(data)}")

    # Ground Truth Preparation
    # Bad = 1 (Positive Class), Good = 0 (Negative Class)
    # This aligns with "Recall of 1.0 means all bad json classified as bad"
    y_true = [] 
    
    for sample in data:
        gt = sample.get('GT', '')
        result = sample.get('result', '')
        
        # If GT != result, it's an error (Bad). 
        # We want to detect Errors, so Error is the Positive class (1).
        is_error = 1 if gt != result else 0
        y_true.append(is_error)

    total_errors = sum(y_true)
    total_correct = len(y_true) - total_errors
    
    print(f"Ground Truth Distribution:")
    print(f"  Errors (Bad):   {total_errors}")
    print(f"  Correct (Good): {total_correct}")
    print("-" * 60)
    print(f"{'Threshold':<10} | {'Recall':<10} | {'Precision':<10} | {'F2 Score':<10} | {'TP':<5} | {'FP':<5} | {'FN':<5}")
    print("-" * 60)

    thresholds = [0.60, 0.70, 0.80, 0.90, 0.95]

    for X in thresholds:
        y_pred = []
        
        for sample in data:
            tokens = sample.get('tokens', [])
            
            # Extract Probabilities
            # specific format: list of lists, index 1 is logprob of top token
            # We want simple probabilities: exp(logprob)
            
            all_probs_gt_X = True
            
            if not tokens:
                # No tokens? If we can't verify, maybe assume bad or skip? 
                # Usually implies empty result which might be bad.
                # Let's check min prob logic. If empty, min is undefined.
                # Assuming empty tokens -> "all > X" is vacuously true? 
                # Or treat as 0 prob? 
                # Let's treat empty as 0 prob (fail check) to be safe/conservative, 
                # unless result is empty matches GT empty.
                # But looking at previous files, tokens usually exist.
                # Let's assume there is at least 1 token if result is not empty.
                if len(sample.get('result', '')) > 0:
                     all_probs_gt_X = False # Treat as low conf if no tokens but result exists
                else:
                     all_probs_gt_X = True # Empty match
            else:
                # Check "all Prob of tokens is > X"
                # Equivalent to: "if any token Prob <= X then Class 0 (Bad)"
                # "Class 0" in user request was 'Bad'. 
                # My y_true is 1 for Bad. So prediction aligned: 
                # If NOT (all > X) -> Predict 1 (Bad)
                # If (all > X)     -> Predict 0 (Good)
                
                # Scan tokens
                min_prob = 1.0
                for t in tokens:
                    if len(t) > 1:
                        # Logprob to prob
                        p = np.exp(t[1])
                        if p < min_prob:
                            min_prob = p
                
                # Rule: classify as class1 (correct/good) if all Prob > X
                if min_prob > X:
                    all_probs_gt_X = True
                else:
                    all_probs_gt_X = False
            
            # Mapping to our 1=Error(Bad), 0=Correct(Good) labels
            # If all > X -> Predicted Correct (0)
            # Else       -> Predicted Error (1)
            prediction = 0 if all_probs_gt_X else 1
            y_pred.append(prediction)

        # Calculate Metrics
        tp = 0
        fp = 0
        fn = 0
        tn = 0
        
        for true, pred in zip(y_true, y_pred):
            if true == 1 and pred == 1:
                tp += 1
            elif true == 0 and pred == 1:
                fp += 1
            elif true == 1 and pred == 0:
                fn += 1
            elif true == 0 and pred == 0:
                tn += 1
        
        # Metrics
        # Recall = TP / (TP + FN)
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        
        # Precision = TP / (TP + FP)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        
        # F2 Score = 5 * (P * R) / (4 * P + R)
        if (4 * precision + recall) > 0:
            f2 = 5 * (precision * recall) / (4 * precision + recall)
        else:
            f2 = 0.0
            
        print(f"{X*100:3.0f}%      | {recall:<10.4f} | {precision:<10.4f} | {f2:<10.4f} | {tp:<5} | {fp:<5} | {fn:<5}")

if __name__ == "__main__":
    calculate_metrics()
