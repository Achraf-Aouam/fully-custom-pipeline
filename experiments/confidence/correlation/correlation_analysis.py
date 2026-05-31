"""
Correlation Analysis for Confidence Features
Based on playbook.md Phase 2: Exploratory Analysis
"""

import json
import numpy as np
import pandas as pd
from scipy.stats import pointbiserialr
from sklearn.feature_selection import mutual_info_classif
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple
from feature_extraction import process_dataset


def calculate_point_biserial_correlations(df: pd.DataFrame, target_col: str = 'ground_truth_correct') -> pd.DataFrame:
    """
    Calculate point-biserial correlation for all features vs binary target.
    
    Args:
        df: DataFrame with features and target
        target_col: Name of the binary target column
    
    Returns:
        DataFrame with correlation results sorted by absolute correlation
    """
    results = []
    
    # Get all numeric columns except target, file, and sample_id
    feature_cols = [col for col in df.columns 
                   if col not in [target_col, 'file', 'sample_id'] 
                   and df[col].dtype in ['float64', 'int64']]
    
    target = df[target_col]
    
    for feature in feature_cols:
        try:
            # Skip if all values are the same
            if df[feature].nunique() <= 1:
                continue
            
            r, p_value = pointbiserialr(df[feature], target)
            
            results.append({
                'feature': feature,
                'correlation': r,
                'p_value': p_value,
                'abs_correlation': abs(r),
                'significant': p_value < 0.05
            })
        except Exception as e:
            print(f"Error calculating correlation for {feature}: {e}")
            continue
    
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('abs_correlation', ascending=False)
    
    return results_df


def calculate_mutual_information(df: pd.DataFrame, target_col: str = 'ground_truth_correct') -> pd.DataFrame:
    """
    Calculate mutual information scores for non-linear relationships.
    
    Args:
        df: DataFrame with features and target
        target_col: Name of the binary target column
    
    Returns:
        DataFrame with MI scores sorted by score
    """
    # Get all numeric columns except target, file, and sample_id
    feature_cols = [col for col in df.columns 
                   if col not in [target_col, 'file', 'sample_id'] 
                   and df[col].dtype in ['float64', 'int64']]
    
    X = df[feature_cols].fillna(0)
    y = df[target_col]
    
    # Calculate MI scores
    mi_scores = mutual_info_classif(X, y, discrete_features=False, random_state=42)
    
    results = pd.DataFrame({
        'feature': feature_cols,
        'mi_score': mi_scores
    })
    
    results = results.sort_values('mi_score', ascending=False)
    
    return results


def create_correlation_report(corr_df: pd.DataFrame, mi_df: pd.DataFrame, threshold: float = 0.15) -> str:
    """
    Create a comprehensive text report of correlation analysis.
    
    Args:
        corr_df: DataFrame with point-biserial correlations
        mi_df: DataFrame with mutual information scores
        threshold: Minimum absolute correlation to be considered significant
    
    Returns:
        String containing the report
    """
    report = []
    report.append("=" * 80)
    report.append("CORRELATION ANALYSIS REPORT")
    report.append("=" * 80)
    report.append("")
    
    # Overall statistics
    total_features = len(corr_df)
    significant_features = len(corr_df[corr_df['abs_correlation'] >= threshold])
    
    report.append(f"Total features analyzed: {total_features}")
    report.append(f"Features with |r| >= {threshold}: {significant_features}")
    report.append("")
    
    # Top correlated features
    report.append("TOP 15 FEATURES BY POINT-BISERIAL CORRELATION:")
    report.append("-" * 80)
    report.append(f"{'Rank':<6} {'Feature':<40} {'Correlation':<15} {'P-value':<12} {'Significant'}")
    report.append("-" * 80)
    
    for idx, row in corr_df.head(15).iterrows():
        sig_marker = "***" if row['p_value'] < 0.001 else "**" if row['p_value'] < 0.01 else "*" if row['p_value'] < 0.05 else ""
        report.append(f"{idx+1:<6} {row['feature']:<40} {row['correlation']:>+.4f}        {row['p_value']:<12.4e} {sig_marker}")
    
    report.append("")
    report.append("")
    
    # Top MI features
    report.append("TOP 15 FEATURES BY MUTUAL INFORMATION:")
    report.append("-" * 80)
    report.append(f"{'Rank':<6} {'Feature':<40} {'MI Score':<12}")
    report.append("-" * 80)
    
    for idx, row in mi_df.head(15).iterrows():
        report.append(f"{idx+1:<6} {row['feature']:<40} {row['mi_score']:>8.4f}")
    
    report.append("")
    report.append("")
    
    # Features that pass threshold
    strong_features = corr_df[corr_df['abs_correlation'] >= threshold]
    
    report.append(f"FEATURES WITH |r| >= {threshold} (RECOMMENDED FOR MODELING):")
    report.append("-" * 80)
    
    if len(strong_features) > 0:
        for idx, row in strong_features.iterrows():
            report.append(f"  • {row['feature']:<40} (r = {row['correlation']:>+.4f}, p = {row['p_value']:.4e})")
    else:
        report.append("  No features meet the threshold.")
    
    report.append("")
    report.append("")
    
    # Key insights
    report.append("KEY INSIGHTS:")
    report.append("-" * 80)
    
    if len(strong_features) > 0:
        best_feature = corr_df.iloc[0]
        report.append(f"  • Best single predictor: {best_feature['feature']} (r = {best_feature['correlation']:+.4f})")
        
        # Analyze feature types
        structural = strong_features[strong_features['feature'].str.contains('mean_logprob|geo_mean|min_logprob|p10|variance|num_tokens')]
        perplexity = strong_features[strong_features['feature'].str.contains('perplexity')]
        delta = strong_features[strong_features['feature'].str.contains('delta')]
        segmented = strong_features[strong_features['feature'].str.contains('values_|keys_|structural_')]
        
        report.append(f"  • Structural signals passing threshold: {len(structural)}")
        report.append(f"  • Perplexity signals passing threshold: {len(perplexity)}")
        report.append(f"  • Delta signals passing threshold: {len(delta)}")
        report.append(f"  • Content-segmented signals passing threshold: {len(segmented)}")
    else:
        report.append("  • No features show strong correlation with correctness.")
        report.append("  • Consider:")
        report.append("    - Collecting more diverse samples")
        report.append("    - Engineering interaction features")
        report.append("    - Checking data quality")
    
    report.append("")
    report.append("=" * 80)
    
    return "\n".join(report)


def create_visualizations(df: pd.DataFrame, corr_df: pd.DataFrame, output_dir: str = '.'):
    """
    Create visualizations for correlation analysis.
    
    Args:
        df: DataFrame with features
        corr_df: DataFrame with correlation results
        output_dir: Directory to save plots
    """
    # Set style
    sns.set_style("whitegrid")
    plt.rcParams['figure.dpi'] = 100
    
    # 1. Correlation bar plot (top 20)
    fig, ax = plt.subplots(figsize=(12, 8))
    top_20 = corr_df.head(20)
    
    colors = ['green' if r > 0 else 'red' for r in top_20['correlation']]
    
    ax.barh(range(len(top_20)), top_20['correlation'], color=colors, alpha=0.7)
    ax.set_yticks(range(len(top_20)))
    ax.set_yticklabels(top_20['feature'], fontsize=9)
    ax.set_xlabel('Point-Biserial Correlation', fontsize=12)
    ax.set_title('Top 20 Features by Correlation with Correctness', fontsize=14, fontweight='bold')
    ax.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    ax.axvline(x=0.15, color='blue', linestyle='--', linewidth=1, label='Threshold (0.15)')
    ax.axvline(x=-0.15, color='blue', linestyle='--', linewidth=1)
    ax.legend()
    ax.invert_yaxis()
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/correlation_barplot.png', dpi=150)
    print(f"Saved: {output_dir}/correlation_barplot.png")
    plt.close()
    
    # 2. Distribution comparison for top feature
    if len(corr_df) > 0:
        top_feature = corr_df.iloc[0]['feature']
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Box plot
        df_vis = df[[top_feature, 'ground_truth_correct']].copy()
        df_vis['Correctness'] = df_vis['ground_truth_correct'].map({0: 'Incorrect', 1: 'Correct'})
        
        sns.boxplot(data=df_vis, x='Correctness', y=top_feature, ax=axes[0], palette=['red', 'green'])
        axes[0].set_title(f'Distribution of {top_feature} by Correctness', fontsize=12, fontweight='bold')
        axes[0].set_ylabel(top_feature, fontsize=11)
        
        # Histogram
        for label, color in [(0, 'red'), (1, 'green')]:
            data = df[df['ground_truth_correct'] == label][top_feature]
            axes[1].hist(data, bins=20, alpha=0.6, label=['Incorrect', 'Correct'][label], color=color)
        
        axes[1].set_xlabel(top_feature, fontsize=11)
        axes[1].set_ylabel('Frequency', fontsize=11)
        axes[1].set_title(f'Histogram of {top_feature}', fontsize=12, fontweight='bold')
        axes[1].legend()
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/top_feature_distribution.png', dpi=150)
        print(f"Saved: {output_dir}/top_feature_distribution.png")
        plt.close()
    
    # 3. Correlation heatmap for top features
    top_features = corr_df.head(15)['feature'].tolist()
    if len(top_features) > 1:
        feature_corr_matrix = df[top_features + ['ground_truth_correct']].corr()
        
        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(feature_corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                   center=0, square=True, linewidths=0.5, ax=ax,
                   cbar_kws={"shrink": 0.8})
        ax.set_title('Correlation Matrix of Top Features', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/correlation_heatmap.png', dpi=150)
        print(f"Saved: {output_dir}/correlation_heatmap.png")
        plt.close()


def main():
    """
    Main analysis pipeline.
    """
    print("=" * 80)
    print("CONFIDENCE METRICS CORRELATION ANALYSIS")
    print("=" * 80)
    print()
    
    # Step 1: Extract features
    print("Step 1: Extracting features from dataset...")
    features_list = process_dataset('results.json')
    df = pd.DataFrame(features_list)
    
    print(f"  ✓ Extracted {len(df)} samples")
    print(f"  ✓ Total features: {len(df.columns) - 3}")  # Exclude file, sample_id, ground_truth_correct
    print()
    
    # Step 2: Calculate correlations
    print("Step 2: Calculating point-biserial correlations...")
    corr_df = calculate_point_biserial_correlations(df)
    print(f"  ✓ Calculated correlations for {len(corr_df)} features")
    print()
    
    # Step 3: Calculate mutual information
    print("Step 3: Calculating mutual information scores...")
    mi_df = calculate_mutual_information(df)
    print(f"  ✓ Calculated MI scores for {len(mi_df)} features")
    print()
    
    # Step 4: Create report
    print("Step 4: Generating report...")
    report = create_correlation_report(corr_df, mi_df, threshold=0.15)
    
    # Save report
    with open('correlation_report.txt', 'w') as f:
        f.write(report)
    print("  ✓ Saved: correlation_report.txt")
    print()
    
    # Print report to console
    print(report)
    print()
    
    # Step 5: Create visualizations
    print("Step 5: Creating visualizations...")
    create_visualizations(df, corr_df)
    print()
    
    # Step 6: Save detailed results
    print("Step 6: Saving detailed results...")
    corr_df.to_csv('correlation_results.csv', index=False)
    print("  ✓ Saved: correlation_results.csv")
    
    mi_df.to_csv('mutual_information_results.csv', index=False)
    print("  ✓ Saved: mutual_information_results.csv")
    
    df.to_csv('extracted_features.csv', index=False)
    print("  ✓ Saved: extracted_features.csv")
    
    print()
    print("=" * 80)
    print("ANALYSIS COMPLETE!")
    print("=" * 80)


if __name__ == "__main__":
    main()
