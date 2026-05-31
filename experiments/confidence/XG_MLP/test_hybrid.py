
import pandas as pd
import numpy as np
import pickle
import json
from pathlib import Path
from sklearn.metrics import recall_score, precision_score, fbeta_score, confusion_matrix

def load_data(csv_path='../correlation/extracted_features.csv'):
    """Load features and labels from CSV."""
    script_dir = Path(__file__).parent
    csv_file = script_dir / csv_path
    
    if not csv_file.exists():
        # Try absolute path if relative fails (for safety)
        csv_file = Path(r'd:\CS\CBI\fully_custom_pipeline\experiments\confidence\correlation\extracted_features.csv')
    
    if not csv_file.exists():
        raise FileNotFoundError(f"Could not find {csv_file}")
    
    df = pd.read_csv(csv_file)
    
    exclude_cols = ['ground_truth_correct', 'file', 'sample_id']
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    X = df[feature_cols].values
    # FLIP LABELS: 1 = Error/Incorrect, 0 = Correct/Safe
    y = 1 - df['ground_truth_correct'].values
    
    return X, y, df

def load_models():
    """Load trained models."""
    script_dir = Path(__file__).parent
    models_dir = script_dir / 'models'
    
    xgb_path = models_dir / 'xgboost_best.pkl'
    if not xgb_path.exists():
         # Try absolute path
         xgb_path = Path(r'd:\CS\CBI\fully_custom_pipeline\experiments\confidence\XG_MLP\models\xgboost_best.pkl')

    with open(xgb_path, 'rb') as f:
        xgb_model = pickle.load(f)
        
    return xgb_model

def calculate_metrics(y_true, y_pred, name):
    recall = recall_score(y_true, y_pred, zero_division=0)
    precision = precision_score(y_true, y_pred, zero_division=0)
    f2 = fbeta_score(y_true, y_pred, beta=2.0, zero_division=0)
    
    print(f"--- {name} ---")
    print(f"Recall:    {recall:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"F2 Score:  {f2:.4f}")
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    print(f"TP(Caught Error): {tp}, FN(Missed Error): {fn}, FP(False Alarm): {fp}, TN(Safe): {tn}")
    print("")

def main():
    X, y_true, df = load_data()
    xgb_model = load_models()
    
    # XGBoost Predictions (1 = Error)
    y_pred_xgb = xgb_model.predict(X)
    
    # Manual Threshold Predictions
    # Rule: min_val all tokens > 90% (0.90) -> Safe (0)
    # So: min_val <= 0.90 -> Error (1)
    # Feature: 'min_logprob' (natural log of probability)
    # Threshold: log(0.90)
    
    threshold_prob = 0.90
    threshold_logprob = np.log(threshold_prob)
    
    # Check if 'min_logprob' exists
    if 'min_logprob' not in df.columns:
        print("Error: 'min_logprob' column not found.")
        return

    # Create Manual Predictions
    # If min_logprob < threshold -> Error (1), else Safe (0)
    # Note: Using < instead of <= to match specific float behavior? 
    # Usually <= for "cutoff". 
    # manual_metrics.py: if min_prob > X: Safe. So min_prob <= X: Error.
    y_pred_manual = (df['min_logprob'] <= threshold_logprob).astype(int).values
    
    # 1. Baseline: Manual Threshold 90%
    calculate_metrics(y_true, y_pred_manual, "Manual Threshold (90%) Baseline")
    
    # 2. XGBoost
    calculate_metrics(y_true, y_pred_xgb, "XGBoost Only")
    
    # 3. AND Operation (Intersection: Both must say Error)
    # Predict Error only if XGB says Error AND Manual says Error
    y_pred_and = y_pred_xgb & y_pred_manual
    calculate_metrics(y_true, y_pred_and, "XGBoost AND Manual (Intersection)")
    
    # 4. Sequential / OR Operation (Union: If either says Error, it's Error)
    # Logic: Filter XGB (remove Errors) -> Pass Safe to Manual -> Filter Manual (remove Errors)
    # Result: Sample is Safe only if XGB says Safe AND Manual says Safe.
    # Therefore: Sample is Error if XGB says Error OR Manual says Error.
    y_pred_or = y_pred_xgb | y_pred_manual
    calculate_metrics(y_true, y_pred_or, "XGBoost OR Manual (Sequential/Union)")
    
    # Check if order matters for Sequential (Methodologically)
    # Logically, (A or B) is same as (B or A) for classification results
    # But let's confirm the sets are identical
    y_pred_seq_1 = y_pred_xgb | y_pred_manual # XGB then Manual
    y_pred_seq_2 = y_pred_manual | y_pred_xgb # Manual then XGB
    
    are_same = np.array_equal(y_pred_seq_1, y_pred_seq_2)
    print(f"Is 'XGB then Manual' predictions identical to 'Manual then XGB'? {are_same}")

if __name__ == "__main__":
    main()
