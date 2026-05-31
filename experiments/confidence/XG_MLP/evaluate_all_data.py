"""
Script to evaluate trained XGBoost and MLP models on the FULL dataset (45 samples).
Appends results to results.txt.
"""

import pandas as pd
import numpy as np
import pickle
import json
from pathlib import Path
from sklearn.metrics import recall_score, precision_score, fbeta_score, confusion_matrix

def load_data(csv_path: str = '../correlation/extracted_features.csv'):
    """Load features and labels from CSV."""
    script_dir = Path(__file__).parent
    csv_file = script_dir / csv_path
    
    if not csv_file.exists():
        raise FileNotFoundError(f"Could not find {csv_file}")
    
    df = pd.read_csv(csv_file)
    
    exclude_cols = ['ground_truth_correct', 'file', 'sample_id']
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    X = df[feature_cols].values
    # FLIP LABELS: 1 = Error/Incorrect, 0 = Correct/Safe
    y = 1 - df['ground_truth_correct'].values
    
    print(f"Loaded {len(X)} samples.")
    return X, y, df['file'].values

def load_models():
    """Load trained models."""
    script_dir = Path(__file__).parent
    models_dir = script_dir / 'models'
    
    with open(models_dir / 'xgboost_best.pkl', 'rb') as f:
        xgb_model = pickle.load(f)
    
    with open(models_dir / 'mlp_best.pkl', 'rb') as f:
        mlp_bundle = pickle.load(f)
        
    return xgb_model, mlp_bundle['model'], mlp_bundle['scaler']

def calculate_metrics_and_format(y_true, y_pred, model_name):
    """Calculate metrics and return formatted string."""
    recall = recall_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    f2 = fbeta_score(y_true, y_pred, beta=2.0)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    return f"""
{model_name} RESULTS (FULL DATASET - 45 SAMPLES)
------------------------------------------------
F2 Score:  {f2:.4f}
Recall:    {recall:.4f} (Caught {tp}/{tp+fn} errors)
Precision: {precision:.4f} (Correctly flagged {tp}/{tp+fp})

Confusion Matrix:
               Predicted
            Safe   Error
Actual Safe  {tn:<3}   {fp:<3}
       Error {fn:<3}   {tp:<3}

TN (Safe kept):       {tn}
FP (False Alarm):     {fp}
FN (Missed Error):    {fn}  <-- DANGEROUS
TP (Caught Error):    {tp}
"""

def main():
    print("Running evaluation on full dataset...")
    
    # Load data and models
    X, y, filenames = load_data()
    xgb_model, mlp_model, scaler = load_models()
    
    results_text = ["\n\n" + "="*50, "FULL DATASET EVALUATION (45 SAMPLES)", "="*50 + "\n"]
    
    # Evaluate XGBoost
    y_pred_xgb = xgb_model.predict(X)
    results_text.append(calculate_metrics_and_format(y, y_pred_xgb, "XGBoost"))
    
    # Evaluate MLP
    X_scaled = scaler.transform(X)
    y_pred_mlp = mlp_model.predict(X_scaled)
    results_text.append(calculate_metrics_and_format(y, y_pred_mlp, "MLP (Neural Net)"))
    
    # Save/Append to results.txt
    script_dir = Path(__file__).parent
    output_file = script_dir / 'results.txt'
    
    mode = 'a' if output_file.exists() else 'w'
    with open(output_file, mode) as f:
        f.write("\n".join(results_text))
        
    print(f"✅ Results appended to {output_file}")
    print("\n".join(results_text))

if __name__ == "__main__":
    main()
