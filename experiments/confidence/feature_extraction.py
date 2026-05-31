"""
Feature Extraction for Confidence Analysis
Based on playbook.md Phase 1 & 2
"""

import json
import numpy as np
from typing import List, Dict, Tuple
from collections import Counter
import re


def parse_token_data(tokens: List[List]) -> Dict:
    """
    Parse token data into structured format.
    Each token is [top1_token, top1_logprob, top2_token, top2_logprob]
    """
    top1_tokens = []
    top1_logprobs = []
    top2_tokens = []
    top2_logprobs = []
    
    for token in tokens:
        if len(token) >= 4:
            top1_tokens.append(token[0])
            top1_logprobs.append(token[1])
            top2_tokens.append(token[2])
            top2_logprobs.append(token[3])
    
    return {
        'top1_tokens': top1_tokens,
        'top1_logprobs': np.array(top1_logprobs),
        'top2_tokens': top2_tokens,
        'top2_logprobs': np.array(top2_logprobs),
    }


def categorize_tokens(tokens: List[str]) -> Dict[str, List[int]]:
    """
    Categorize tokens into structural, keys, values, whitespace.
    Returns indices for each category.
    """
    structural_chars = {'{', '}', '[', ']', ':', ',', '"', "'"}
    
    structural_indices = []
    key_indices = []
    value_indices = []
    whitespace_indices = []
    
    # Simple heuristic: track if we're in a key or value context
    in_key = False
    in_value = False
    depth = 0
    
    for i, token in enumerate(tokens):
        # Check if structural character
        if token in structural_chars or token.strip() in structural_chars:
            structural_indices.append(i)
            if token in {'{', '['}:
                depth += 1
                in_key = True
                in_value = False
            elif token in {'}', ']'}:
                depth -= 1
                in_key = False
                in_value = False
            elif token == ':':
                in_key = False
                in_value = True
            elif token == ',':
                in_key = True
                in_value = False
        elif token.strip() == '':
            whitespace_indices.append(i)
        elif in_key:
            key_indices.append(i)
        elif in_value:
            value_indices.append(i)
        else:
            # Default to value if unsure
            value_indices.append(i)
    
    return {
        'structural': structural_indices,
        'keys': key_indices,
        'values': value_indices,
        'whitespace': whitespace_indices
    }


def extract_structural_signals(logprobs: np.ndarray) -> Dict[str, float]:
    """
    Extract basic structural signals from logprobs.
    """
    if len(logprobs) == 0:
        return {
            'mean_logprob': 0.0,
            'geo_mean_logprob': 0.0,
            'min_logprob': 0.0,
            'p10_logprob': 0.0,
            'logprob_variance': 0.0,
            'num_tokens': 0
        }
    
    # Convert logprobs to probabilities for geometric mean
    probs = np.exp(logprobs)
    
    # Geometric mean: exp(mean(log(p))) = exp(mean(logprob))
    geo_mean_logprob = np.mean(logprobs)  # This is already the geometric mean in log space
    
    return {
        'mean_logprob': float(np.mean(logprobs)),
        'geo_mean_logprob': float(geo_mean_logprob),
        'min_logprob': float(np.min(logprobs)),
        'p10_logprob': float(np.percentile(logprobs, 10)),
        'logprob_variance': float(np.var(logprobs)),
        'num_tokens': len(logprobs)
    }


def extract_delta_signals(top1_logprobs: np.ndarray, top2_logprobs: np.ndarray) -> Dict[str, float]:
    """
    Extract delta signals between top1 and top2 predictions.
    """
    if len(top1_logprobs) == 0 or len(top2_logprobs) == 0:
        return {
            'mean_delta_top2': 0.0,
            'min_delta_top2': 0.0,
            'mean_delta_when_low_conf': 0.0,
            'num_low_conf_tokens': 0
        }
    
    delta = top1_logprobs - top2_logprobs
    
    # Calculate top1 probabilities
    top1_probs = np.exp(top1_logprobs)
    
    # When top1 < 90% (prob < 0.9, logprob < log(0.9) ≈ -0.105)
    low_conf_mask = top1_logprobs < np.log(0.9)
    
    if np.any(low_conf_mask):
        mean_delta_low = float(np.mean(delta[low_conf_mask]))
        num_low_conf = int(np.sum(low_conf_mask))
    else:
        mean_delta_low = 0.0
        num_low_conf = 0
    
    return {
        'mean_delta_top2': float(np.mean(delta)),
        'min_delta_top2': float(np.min(delta)),
        'mean_delta_when_low_conf': mean_delta_low,
        'num_low_conf_tokens': num_low_conf
    }


def extract_content_segmented_signals(parsed_data: Dict, categories: Dict) -> Dict[str, float]:
    """
    Extract signals segmented by content type (structural, keys, values).
    """
    logprobs = parsed_data['top1_logprobs']
    
    features = {}
    
    for category_name, indices in categories.items():
        if len(indices) == 0:
            features[f'{category_name}_mean_logprob'] = 0.0
            features[f'{category_name}_geo_mean'] = 0.0
            features[f'{category_name}_min'] = 0.0
            features[f'{category_name}_count'] = 0
        else:
            cat_logprobs = logprobs[indices]
            features[f'{category_name}_mean_logprob'] = float(np.mean(cat_logprobs))
            features[f'{category_name}_geo_mean'] = float(np.mean(cat_logprobs))  # Geo mean in log space
            features[f'{category_name}_min'] = float(np.min(cat_logprobs))
            features[f'{category_name}_count'] = len(indices)
    
    # Compute ratios
    value_mean = features.get('values_mean_logprob', 0.0)
    structural_mean = features.get('structural_mean_logprob', 0.0)
    
    if structural_mean != 0:
        features['ratio_value_to_structural'] = value_mean / (structural_mean + 1e-10)
    else:
        features['ratio_value_to_structural'] = 0.0
    
    return features


def extract_perplexity_variants(parsed_data: Dict, categories: Dict) -> Dict[str, float]:
    """
    Extract various perplexity measures.
    Perplexity = exp(-mean_logprob)
    """
    logprobs = parsed_data['top1_logprobs']
    
    if len(logprobs) == 0:
        return {
            'perplexity_full': 0.0,
            'perplexity_values_only': 0.0,
            'perplexity_normalized': 0.0,
            'perplexity_first_10': 0.0,
            'perplexity_last_10': 0.0
        }
    
    features = {
        'perplexity_full': float(np.exp(-np.mean(logprobs))),
        'perplexity_normalized': float(np.exp(-np.mean(logprobs)) / len(logprobs))
    }
    
    # Values only
    value_indices = categories.get('values', [])
    if len(value_indices) > 0:
        value_logprobs = logprobs[value_indices]
        features['perplexity_values_only'] = float(np.exp(-np.mean(value_logprobs)))
    else:
        features['perplexity_values_only'] = 0.0
    
    # First and last 10 tokens
    if len(logprobs) >= 10:
        features['perplexity_first_10'] = float(np.exp(-np.mean(logprobs[:10])))
        features['perplexity_last_10'] = float(np.exp(-np.mean(logprobs[-10:])))
    else:
        features['perplexity_first_10'] = float(np.exp(-np.mean(logprobs)))
        features['perplexity_last_10'] = float(np.exp(-np.mean(logprobs)))
    
    return features


def extract_local_anomaly_signals(logprobs: np.ndarray) -> Dict[str, float]:
    """
    Extract signals based on local anomalies and drops in confidence.
    """
    if len(logprobs) <= 1:
        return {
            'max_drop_1step': 0.0,
            'num_drops_gt_1': 0,
            'longest_low_confidence_streak': 0,
            'position_of_worst_token': 0.0
        }
    
    # Calculate drops (positive value means confidence decreased)
    drops = logprobs[:-1] - logprobs[1:]
    
    max_drop = float(np.max(drops)) if len(drops) > 0 else 0.0
    num_big_drops = int(np.sum(drops > 1.0))
    
    # Find longest streak of low confidence (logprob < -1.5)
    low_conf_mask = logprobs < -1.5
    max_streak = 0
    current_streak = 0
    
    for is_low in low_conf_mask:
        if is_low:
            current_streak += 1
            max_streak = max(max_streak, current_streak)
        else:
            current_streak = 0
    
    # Position of worst token (normalized)
    worst_idx = int(np.argmin(logprobs))
    position_normalized = worst_idx / len(logprobs) if len(logprobs) > 0 else 0.0
    
    return {
        'max_drop_1step': max_drop,
        'num_drops_gt_1': num_big_drops,
        'longest_low_confidence_streak': max_streak,
        'position_of_worst_token': float(position_normalized)
    }


def extract_alternative_token_signals(top1_logprobs: np.ndarray, top2_logprobs: np.ndarray) -> Dict[str, float]:
    """
    Extract signals based on alternative tokens and decision certainty.
    """
    if len(top1_logprobs) == 0 or len(top2_logprobs) == 0:
        return {
            'mean_delta_top2_alt': 0.0,
            'min_delta_top2_alt': 0.0,
            'num_alternatives_considered': 0,
            'entropy_estimate': 0.0
        }
    
    delta = top1_logprobs - top2_logprobs
    
    # Number of close calls (delta < 1.0 in log space means probabilities are similar)
    num_close_calls = int(np.sum(delta < 1.0))
    
    # Entropy estimate from top-2 distribution
    # Simplified: H ≈ -p1*log(p1) - p2*log(p2) - (1-p1-p2)*log(1-p1-p2)
    # But we'll use a simpler approximation: higher delta = lower entropy
    p1 = np.exp(top1_logprobs)
    p2 = np.exp(top2_logprobs)
    
    # Normalize to make them sum to at most 1
    total = p1 + p2
    p1_norm = p1 / (total + 1e-10)
    p2_norm = p2 / (total + 1e-10)
    
    # Binary entropy approximation
    entropy = -(p1_norm * np.log(p1_norm + 1e-10) + p2_norm * np.log(p2_norm + 1e-10))
    
    return {
        'mean_delta_top2_alt': float(np.mean(delta)),
        'min_delta_top2_alt': float(np.min(delta)),
        'num_alternatives_considered': num_close_calls,
        'entropy_estimate': float(np.mean(entropy))
    }


def extract_all_features(sample: Dict) -> Dict[str, float]:
    """
    Extract all features from a single sample.
    """
    parsed = parse_token_data(sample['tokens'])
    categories = categorize_tokens(parsed['top1_tokens'])
    
    features = {}
    
    # Structural signals
    features.update(extract_structural_signals(parsed['top1_logprobs']))
    
    # Delta signals
    features.update(extract_delta_signals(parsed['top1_logprobs'], parsed['top2_logprobs']))
    
    # Content-segmented signals
    features.update(extract_content_segmented_signals(parsed, categories))
    
    # Perplexity variants
    features.update(extract_perplexity_variants(parsed, categories))
    
    # Local anomaly signals
    features.update(extract_local_anomaly_signals(parsed['top1_logprobs']))
    
    # Alternative token signals
    features.update(extract_alternative_token_signals(parsed['top1_logprobs'], parsed['top2_logprobs']))
    
    # Add ground truth label (exact match between GT and result)
    gt = sample.get('GT', '')
    result = sample.get('result', '')
    features['ground_truth_correct'] = 1 if gt == result else 0
    
    # Add metadata
    features['file'] = sample.get('file', '')
    
    return features


def process_dataset(json_path: str) -> List[Dict]:
    """
    Process entire dataset and extract features for all samples.
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    features_list = []
    for i, sample in enumerate(data):
        try:
            features = extract_all_features(sample)
            features['sample_id'] = i
            features_list.append(features)
        except Exception as e:
            print(f"Error processing sample {i}: {e}")
            continue
    
    return features_list


if __name__ == "__main__":
    # Test with the dataset
    features = process_dataset('results.json')
    
    print(f"Extracted features from {len(features)} samples")
    print(f"Number of features per sample: {len(features[0]) - 2}")  # -2 for file and sample_id
    print("\nSample features:")
    for key, value in list(features[0].items())[:10]:
        print(f"  {key}: {value}")
