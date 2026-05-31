"""
ML Model Training for Confidence Classification
Trains XGBoost and MLP models with brute force hyperparameter search
Metrics: Recall, Precision, F2 (recall weighted 2x)
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import json
import pickle
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    fbeta_score, recall_score, precision_score, 
    classification_report, confusion_matrix
)
from sklearn.neural_network import MLPClassifier
import xgboost as xgb
from itertools import product
import warnings
warnings.filterwarnings('ignore')


def load_data(csv_path: str = '../correlation/extracted_features.csv') -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Load features and labels from CSV.
    Returns: X (features), y (labels), feature_names
    """
    # Handle path relative to script location
    script_dir = Path(__file__).parent
    csv_file = script_dir / csv_path
    
    if not csv_file.exists():
        raise FileNotFoundError(f"Could not find {csv_file}")
    
    df = pd.read_csv(csv_file)
    
    # Separate features from labels and metadata
    exclude_cols = ['ground_truth_correct', 'file', 'sample_id']
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    X = df[feature_cols].values
    # FLIPPED LABELS: 1 = Incorrect (Error), 0 = Correct (Safe)
    # Original: 1=Correct, 0=Incorrect
    # New: 1 - original
    y = 1 - df['ground_truth_correct'].values
    
    print(f"Loaded {len(X)} samples with {len(feature_cols)} features")
    print(f"Class distribution: {np.bincount(y)} (0=correct, 1=incorrect)")
    
    return X, y, feature_cols


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculate recall, precision, and F2 score.
    Positive Class (1) is now INCORRECT/ERROR.
    
    Recall: "What % of errors did we catch?" (Safety)
    Precision: "Of what we flagged as errors, how many were actually errors?" (Annoyance factor)
    F2 score: Weights Recall 2x more than Precision (Prioritizing Safety over Annoyance).
    """
    recall = recall_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    f2 = fbeta_score(y_true, y_pred, beta=2.0)
    
    return {
        'recall': recall,
        'precision': precision,
        'f2_score': f2
    }


def train_xgboost_grid_search(X: np.ndarray, y: np.ndarray) -> Tuple[xgb.XGBClassifier, Dict]:
    """
    Train XGBoost with grid search over multiple hyperparameters using 5-Fold CV.
    Target: Detect CLASS 1 (Errors).
    """
    print("\n" + "="*80)
    print("TRAINING XGBOOST MODELS (Targeting Recall/Safety)")
    print("="*80)
    
    # Enhanced parameter grid for brute force search
    param_grid = {
        'learning_rate': [0.005, 0.01, 0.05, 0.1, 0.2, 0.3],
        'max_depth': [2, 3, 4, 5, 7, 10, 15],
        'n_estimators': [50, 100, 150, 200, 300, 400],
        'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
        'colsample_bytree': [0.6, 0.7, 0.8, 0.9, 1.0],
        'min_child_weight': [1, 2, 3, 5, 7],
        'gamma': [0, 0.05, 0.1, 0.2, 0.3],
        'reg_alpha': [0, 0.01, 0.1, 1.0],
        'reg_lambda': [0.5, 1.0, 1.5, 2.0],
        'scale_pos_weight': [1.0, 1.5, 2.0] # Added to help with class imbalance if needed
    }
    
    # Since full grid would be huge, we'll use random sampling of parameter combinations
    print(f"Sampling parameter combinations...")
    
    # Generate random parameter combinations
    n_combinations = 200
    best_model = None
    best_params = None
    best_cv_f2 = 0.0
    all_results = []
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    np.random.seed(42)
    
    for i in range(n_combinations):
        params = {
            'learning_rate': np.random.choice(param_grid['learning_rate']),
            'max_depth': np.random.choice(param_grid['max_depth']),
            'n_estimators': np.random.choice(param_grid['n_estimators']),
            'subsample': np.random.choice(param_grid['subsample']),
            'colsample_bytree': np.random.choice(param_grid['colsample_bytree']),
            'min_child_weight': np.random.choice(param_grid['min_child_weight']),
            'gamma': np.random.choice(param_grid['gamma']),
            'reg_alpha': np.random.choice(param_grid['reg_alpha']),
            'reg_lambda': np.random.choice(param_grid['reg_lambda']),
            'scale_pos_weight': np.random.choice(param_grid['scale_pos_weight']),
            'objective': 'binary:logistic',
            'eval_metric': 'logloss',
            'use_label_encoder': False,
            'random_state': 42
        }
        
        # Cross-validation for this parameter set
        cv_scores = {'recall': [], 'precision': [], 'f2_score': []}
        
        for train_idx, val_idx in skf.split(X, y):
            X_fold_train, X_fold_val = X[train_idx], X[val_idx]
            y_fold_train, y_fold_val = y[train_idx], y[val_idx]
            
            model = xgb.XGBClassifier(**params)
            model.fit(X_fold_train, y_fold_train, verbose=False)
            
            y_pred_fold = model.predict(X_fold_val)
            metrics = calculate_metrics(y_fold_val, y_pred_fold)
            
            for k, v in metrics.items():
                cv_scores[k].append(v)
        
        avg_f2 = np.mean(cv_scores['f2_score'])
        avg_recall = np.mean(cv_scores['recall'])
        avg_precision = np.mean(cv_scores['precision'])
        
        result = {
            'params': params.copy(),
            'metrics': {
                'f2_score': avg_f2, 
                'recall': avg_recall, 
                'precision': avg_precision
            },
            'combination': i + 1
        }
        all_results.append(result)
        
        # Track best model based on CV score
        if avg_f2 > best_cv_f2:
            best_cv_f2 = avg_f2
            best_params = params.copy()
            print(f"\n🎯 New best XGBoost model (combination {i+1}/{n_combinations})")
            print(f"   CV F2: {avg_f2:.4f}, Recall (Safety): {avg_recall:.4f}, Precision: {avg_precision:.4f}")
            print(f"   Params: lr={params['learning_rate']}, depth={params['max_depth']}, pos_weight={params['scale_pos_weight']}")
        elif (i + 1) % 10 == 0:
            print(f"   Tested {i+1}/{n_combinations} combinations... (best CV F2: {best_cv_f2:.4f})")
    
    print(f"\n{'='*80}")
    print(f"BEST XGBOOST MODEL (CV):")
    print(f"{'='*80}")
    print(f"Average CV F2 Score: {best_cv_f2:.4f}")
    print(f"Parameters: {best_params}")
    
    # Retrain on FULL training data with best params
    print("Retraining best model on full training set...")
    best_model = xgb.XGBClassifier(**best_params)
    best_model.fit(X, y, verbose=False)
    
    return best_model, {
        'best_params': best_params,
        'best_metrics': {'f2_score': best_cv_f2}, # Store CV metrics
        'all_results': all_results
    }


def train_mlp_grid_search(X: np.ndarray, y: np.ndarray) -> Tuple[MLPClassifier, Dict]:
    """
    Train MLP (Multilayer Perceptron) with grid search over architectures using 5-Fold CV.
    Target: Detect CLASS 1 (Errors).
    """
    print("\n" + "="*80)
    print("TRAINING MLP (NEURAL NETWORK) MODELS (5-Fold CV)")
    print("="*80)
    
    # Scale features for neural network - FIT ON FULL TRAINING DATA
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Enhanced parameter grid
    param_grid = {
        'hidden_layer_sizes': [
            (32,), (64,), (128,), (256,), (512,),
            (32, 16), (64, 32), (128, 64), (256, 128), (512, 256),
            (64, 32, 16), (128, 64, 32), (256, 128, 64), (512, 256, 128),
            (256, 128, 64, 32)
        ],
        'activation': ['relu', 'tanh', 'logistic'],
        'alpha': [0.00001, 0.0001, 0.001, 0.01, 0.1],
        'learning_rate_init': [0.0005, 0.001, 0.005, 0.01, 0.05],
        'batch_size': [16, 32, 64, 128],
        'max_iter': [500, 1000, 1500]
    }
    
    n_combinations = 200
    best_model = None
    best_params = None
    best_scaler = scaler
    best_cv_f2 = 0.0
    all_results = []
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    np.random.seed(42)
    
    for i in range(n_combinations):
        params = {
            'hidden_layer_sizes': param_grid['hidden_layer_sizes'][np.random.randint(0, len(param_grid['hidden_layer_sizes']))],
            'activation': np.random.choice(param_grid['activation']),
            'alpha': np.random.choice(param_grid['alpha']),
            'learning_rate_init': np.random.choice(param_grid['learning_rate_init']),
            'batch_size': np.random.choice(param_grid['batch_size']),
            'max_iter': np.random.choice(param_grid['max_iter']),
            'random_state': 42,
            'early_stopping': True,
            'validation_fraction': 0.1,
            'n_iter_no_change': 20
        }
        
        cv_scores = {'recall': [], 'precision': [], 'f2_score': []}
        
        try:
             for train_idx, val_idx in skf.split(X_scaled, y):
                X_fold_train, X_fold_val = X_scaled[train_idx], X_scaled[val_idx]
                y_fold_train, y_fold_val = y[train_idx], y[val_idx]
                
                model = MLPClassifier(**params)
                model.fit(X_fold_train, y_fold_train)
                
                y_pred_fold = model.predict(X_fold_val)
                metrics = calculate_metrics(y_fold_val, y_pred_fold)
                
                for k, v in metrics.items():
                    cv_scores[k].append(v)
            
             avg_f2 = np.mean(cv_scores['f2_score'])
             avg_recall = np.mean(cv_scores['recall'])
             avg_precision = np.mean(cv_scores['precision'])
             
             result = {
                'params': params.copy(),
                'metrics': {
                    'f2_score': avg_f2,
                    'recall': avg_recall,
                    'precision': avg_precision
                },
                'combination': i + 1
             }
             all_results.append(result)
            
             if avg_f2 > best_cv_f2:
                best_cv_f2 = avg_f2
                best_params = params.copy()
                print(f"\n🎯 New best MLP model (combination {i+1}/{n_combinations})")
                print(f"   CV F2: {avg_f2:.4f}, Recall (Safety): {avg_recall:.4f}, Precision: {avg_precision:.4f}")
                print(f"   Params: layers={params['hidden_layer_sizes']}, activation={params['activation']}")
             elif (i + 1) % 10 == 0:
                print(f"   Tested {i+1}/{n_combinations} combinations... (best CV F2: {best_cv_f2:.4f})")
                
        except Exception as e:
            # print(f"   ⚠️ Model {i+1} failed: {str(e)[:50]}")
            continue
    
    print(f"\n{'='*80}")
    print(f"BEST MLP MODEL (CV):")
    print(f"{'='*80}")
    print(f"Average CV F2 Score: {best_cv_f2:.4f}")
    print(f"Parameters: {best_params}")
    
    # Retrain on FULL training data
    print("Retraining best model on full training set...")
    best_model = MLPClassifier(**best_params)
    best_model.fit(X_scaled, y)
    
    return best_model, {
        'best_params': best_params,
        'best_metrics': {'f2_score': best_cv_f2},
        'all_results': all_results,
        'scaler': best_scaler
    }


def save_model(model, metadata: Dict, model_name: str, output_dir: str = 'models'):
    """Save model and metadata to disk."""
    # Handle path relative to script location
    script_dir = Path(__file__).parent
    output_path = script_dir / output_dir
    output_path.mkdir(exist_ok=True)
    
    # Save model
    model_file = output_path / f"{model_name}.pkl"
    with open(model_file, 'wb') as f:
        pickle.dump(model, f)
    
    # Save metadata
    metadata_file = output_path / f"{model_name}_metadata.json"
    
    # Convert numpy types to native Python types for JSON serialization
    def convert_to_native(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_to_native(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_native(item) for item in obj]
        elif isinstance(obj, tuple):
            return tuple(convert_to_native(item) for item in obj)
        else:
            return obj
    
    metadata_serializable = convert_to_native(metadata)
    
    with open(metadata_file, 'w') as f:
        json.dump(metadata_serializable, f, indent=2)
    
    print(f"\n✅ Saved {model_name} to {model_file}")


def train_all_models():
    """Main training pipeline."""
    print("="*80)
    print("ML MODEL TRAINING FOR CONFIDENCE CLASSIFICATION")
    print("="*80)
    
    # Load data
    X, y, feature_names = load_data()
    
    # ========================================================================
    # CUSTOM TEST SET SELECTION: Exactly 20 samples with 50% error rate
    # ========================================================================
    # Dataset analysis: 45 total samples
    # - 25 correct (label=0), 20 incorrect (label=1)
    # Goal: Select 20 test samples with exactly 10 correct + 10 incorrect
    # ========================================================================
    
    print(f"\n{'='*80}")
    print(f"📊 STRATIFIED TEST SET SELECTION (50% ERROR RATE)")
    print(f"{'='*80}")
    
    # Get indices for correct and incorrect samples
    # NOTE: Labels are flipped. 0=Correct, 1=Incorrect
    correct_indices = np.where(y == 0)[0]
    incorrect_indices = np.where(y == 1)[0]
    
    print(f"Available samples:")
    print(f"  Correct (label=0): {len(correct_indices)} samples")
    print(f"  Incorrect (label=1): {len(incorrect_indices)} samples")
    
    # Use fixed random seed for reproducibility
    np.random.seed(42)
    
    # Randomly select exactly 10 correct and 10 incorrect for test set
    test_correct_indices = np.random.choice(correct_indices, size=10, replace=False)
    test_incorrect_indices = np.random.choice(incorrect_indices, size=10, replace=False)
    
    test_indices = np.concatenate([test_correct_indices, test_incorrect_indices])
    
    # Get training indices (all samples not in test)
    all_indices = np.arange(len(X))
    train_indices = np.array([i for i in all_indices if i not in test_indices])
    
    # Split test set
    X_test = X[test_indices]
    y_test = y[test_indices]
    
    # Training set (NO separate validation set - using CV)
    X_train = X[train_indices]
    y_train = y[train_indices]
    
    print(f"\n{'='*80}")
    print(f"📊 DATA SPLIT SUMMARY")
    print(f"{'='*80}")
    print(f"Total samples: {len(X)}")
    print(f"  Train: {len(X_train)} samples ({len(X_train)/len(X)*100:.1f}%)")
    print(f"  Test (Holdout): {len(X_test)} samples ({len(X_test)/len(X)*100:.1f}%)")
    print(f"\n📊 CLASS DISTRIBUTION:")
    print(f"  Train: {np.bincount(y_train)} (0=correct, 1=incorrect)")
    print(f"  Test: {np.bincount(y_test)} ✓ EXACTLY 50% error rate (10 incorrect, 10 correct)")
    print(f"\n🔍 Test Set Sample IDs: {sorted(test_indices.tolist())}")
    print(f"{'='*80}")

    
    # Train XGBoost with CV
    xgb_model, xgb_metadata = train_xgboost_grid_search(X_train, y_train)
    xgb_metadata['feature_names'] = feature_names
    save_model(xgb_model, xgb_metadata, 'xgboost_best')
    
    # Train MLP with CV
    mlp_model, mlp_metadata = train_mlp_grid_search(X_train, y_train)
    mlp_metadata['feature_names'] = feature_names
    
    # Save MLP with scaler
    script_dir = Path(__file__).parent
    output_path = script_dir / 'models'
    output_path.mkdir(exist_ok=True)
    
    mlp_bundle = {
        'model': mlp_model,
        'scaler': mlp_metadata['scaler']
    }
    with open(output_path / 'mlp_best.pkl', 'wb') as f:
        pickle.dump(mlp_bundle, f)
    
    # Save metadata without scaler (not JSON serializable)
    mlp_meta_save = mlp_metadata.copy()
    mlp_meta_save.pop('scaler')
    with open(output_path / 'mlp_best_metadata.json', 'w') as f:
        json.dump(mlp_meta_save, f, indent=2, default=str)
    
    print(f"\n✅ Saved mlp_best to {output_path / 'mlp_best.pkl'}")
    
    # Compare models on test set
    print("\n" + "="*80)
    print("FINAL EVALUATION ON TEST SET")
    print("="*80)
    
    # XGBoost on test
    y_pred_xgb = xgb_model.predict(X_test)
    metrics_xgb = calculate_metrics(y_test, y_pred_xgb)
    
    print("\nXGBoost Performance:")
    print(f"  Recall (Errors):    {metrics_xgb['recall']:.4f}")
    print(f"  Precision (Errors): {metrics_xgb['precision']:.4f}")
    print(f"  F2 Score:           {metrics_xgb['f2_score']:.4f}")
    
    # MLP on test
    scaler = mlp_metadata['scaler']
    X_test_scaled = scaler.transform(X_test)
    y_pred_mlp = mlp_model.predict(X_test_scaled)
    metrics_mlp = calculate_metrics(y_test, y_pred_mlp)
    
    print("\nMLP Performance:")
    print(f"  Recall (Errors):    {metrics_mlp['recall']:.4f}")
    print(f"  Precision (Errors): {metrics_mlp['precision']:.4f}")
    print(f"  F2 Score:           {metrics_mlp['f2_score']:.4f}")
    
    # Determine best model
    if metrics_xgb['f2_score'] > metrics_mlp['f2_score']:
        print(f"\n🏆 Best Model: XGBoost (F2: {metrics_xgb['f2_score']:.4f})")
    else:
        print(f"\n🏆 Best Model: MLP (F2: {metrics_mlp['f2_score']:.4f})")
    
    # Save comparison summary with comprehensive metadata
    summary = {
        'data_split': {
            'total_samples': len(X),
            'train_size': len(X_train),
            'val_size': 0, # No explicit validation set (CV used)
            'test_size': len(X_test),
            'test_indices': sorted(test_indices.tolist()),
            'test_class_distribution': {
                'incorrect': int(np.sum(y_test == 1)),
                'correct': int(np.sum(y_test == 0))
            },
            'train_class_distribution': {
                'incorrect': int(np.sum(y_train == 1)),
                'correct': int(np.sum(y_train == 0))
            }
        },
        'xgboost': {
            'test_metrics': metrics_xgb,
            'best_params': xgb_metadata['best_params'],
            'confusion_matrix': confusion_matrix(y_test, y_pred_xgb).tolist(),
            'test_predictions': y_pred_xgb.tolist(),
            'test_ground_truth': y_test.tolist()
        },
        'mlp': {
            'test_metrics': metrics_mlp,
            'best_params': mlp_metadata['best_params'],
            'confusion_matrix': confusion_matrix(y_test, y_pred_mlp).tolist(),
            'test_predictions': y_pred_mlp.tolist(),
            'test_ground_truth': y_test.tolist()
        },
        'feature_names': feature_names
    }
    
    script_dir = Path(__file__).parent
    with open(script_dir / 'models' / 'training_summary.json', 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    
    print("\n✅ Training complete! Results saved to models/ directory")
    print("="*80)
    
    # Return summary for report generation
    return {
        'xgb_model': xgb_model,
        'mlp_model': mlp_model,
        'mlp_scaler': mlp_metadata['scaler'],
        'summary': summary,
        'feature_names': feature_names,
        'test_indices': test_indices
    }



if __name__ == "__main__":
    train_all_models()
