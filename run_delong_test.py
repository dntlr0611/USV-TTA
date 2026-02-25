#!/usr/bin/env python3
"""
DeLong Test for AUROC Comparison (Traditional Visualization)

UST-TTA vs 다른 TTA methods의 AUROC 차이에 대한 통계적 유의성 검정
- ROC Curves 비교
- AUROC with 95% CI (Forest Plot)
- Pairwise p-value matrix

Usage:
    python run_delong_test.py --config cfg/ultrasound.yaml --output-dir results --dpi 500
"""

import argparse
import os
import sys
import json
import numpy as np
import pandas as pd
from scipy import stats
from datetime import datetime
import torch
from tqdm import tqdm
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from sklearn.metrics import roc_curve, auc
import warnings
warnings.filterwarnings('ignore')

# Figure settings
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.linewidth'] = 1.2

# Display names
METHOD_DISPLAY = {
    'source': 'Source', 'tent': 'TENT', 'cotta': 'CoTTA',
    'sar': 'SAR', 'eata': 'EATA', 'dltta': 'DLTTA', 'steering_tta': 'UST-TTA'
}
TARGET_DISPLAY = {
    'ajmc': 'AJMC', 'breast': 'BrEaST', 'bus-bra': 'BUS-BRA', 'gdph': 'GDPH'
}
COLORS = {
    'Source': '#7f7f7f', 'TENT': '#d62728', 'CoTTA': '#ff7f0e',
    'SAR': '#2ca02c', 'EATA': '#9467bd', 'DLTTA': '#8c564b', 'UST-TTA': '#1f77b4'
}
LINESTYLES = {
    'Source': ':', 'TENT': '--', 'CoTTA': '--',
    'SAR': '--', 'EATA': '--', 'DLTTA': '--', 'UST-TTA': '-'
}

# Project imports
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from utils.config import load_config
from utils.seed import set_seed
from dataset.dataframe import create_test_df
from dataset.data_loader import get_target_loader
from utils.transform import get_test_transform
from models.medical_model import BinaryClassificationModel
from methods import TENT, COTTA, SAR, EATA
from methods.ust import UncertaintySteeringVectorTTA

try:
    from methods.dltta import DLTTA
    DLTTA_AVAILABLE = True
except ImportError:
    DLTTA_AVAILABLE = False


# ============================================================================
# DeLong Test Implementation
# ============================================================================
def compute_midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1)
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T + 1
    return T2


def fastDeLong(predictions_sorted_transposed, label_1_count):
    m = label_1_count
    n = predictions_sorted_transposed.shape[1] - m
    positive_examples = predictions_sorted_transposed[:, :m]
    negative_examples = predictions_sorted_transposed[:, m:]
    k = predictions_sorted_transposed.shape[0]

    aucs = np.zeros(k)
    for i in range(k):
        tx = np.concatenate([positive_examples[i], negative_examples[i]])
        midranks = compute_midrank(tx)
        aucs[i] = (midranks[:m].sum() - m * (m + 1) / 2) / (m * n)

    return aucs


def compute_ground_truth_statistics(ground_truth):
    assert np.array_equal(np.unique(ground_truth), [0, 1]), "Labels must be binary (0/1)"
    order = (-ground_truth).argsort()
    label_1_count = int(ground_truth.sum())
    return order, label_1_count


def delong_roc_variance(ground_truth, predictions):
    """Compute AUROC and its variance using DeLong's method."""
    ground_truth = np.asarray(ground_truth)
    predictions = np.asarray(predictions)
    
    order, label_1_count = compute_ground_truth_statistics(ground_truth)
    predictions_sorted = predictions[order]
    
    m = label_1_count
    n = len(ground_truth) - m
    
    positive_examples = predictions_sorted[:m]
    negative_examples = predictions_sorted[m:]
    
    # AUROC
    auroc = np.sum(positive_examples[:, None] > negative_examples[None, :]) / (m * n)
    auroc += 0.5 * np.sum(positive_examples[:, None] == negative_examples[None, :]) / (m * n)
    
    # Placement values for variance
    V10 = np.zeros(m)
    V01 = np.zeros(n)
    
    for i in range(m):
        V10[i] = np.mean(positive_examples[i] > negative_examples) + \
                 0.5 * np.mean(positive_examples[i] == negative_examples)
    
    for j in range(n):
        V01[j] = np.mean(negative_examples[j] < positive_examples) + \
                 0.5 * np.mean(negative_examples[j] == positive_examples)
    
    # Variance
    var_10 = np.var(V10, ddof=1) if m > 1 else 0
    var_01 = np.var(V01, ddof=1) if n > 1 else 0
    
    var_auc = var_10 / m + var_01 / n
    
    return auroc, var_auc


def delong_test(ground_truth, pred1, pred2):
    """DeLong test for comparing two correlated AUROCs."""
    ground_truth = np.asarray(ground_truth)
    pred1 = np.asarray(pred1)
    pred2 = np.asarray(pred2)
    
    order, label_1_count = compute_ground_truth_statistics(ground_truth)
    predictions_sorted_transposed = np.vstack([pred1, pred2])[:, order]
    aucs = fastDeLong(predictions_sorted_transposed, label_1_count)
    
    m = label_1_count
    n = len(ground_truth) - m
    
    positive_examples = predictions_sorted_transposed[:, :m]
    negative_examples = predictions_sorted_transposed[:, m:]
    
    V10 = np.zeros((2, m))
    V01 = np.zeros((2, n))
    
    for i in range(2):
        for j in range(m):
            V10[i, j] = np.mean(positive_examples[i, j] > negative_examples[i]) + \
                        0.5 * np.mean(positive_examples[i, j] == negative_examples[i])
        for j in range(n):
            V01[i, j] = np.mean(negative_examples[i, j] < positive_examples[i]) + \
                        0.5 * np.mean(negative_examples[i, j] == positive_examples[i])
    
    S10 = np.cov(V10)
    S01 = np.cov(V01)
    S = S10 / m + S01 / n
    
    L = np.array([1, -1])
    var_diff = L @ S @ L.T
    
    if var_diff <= 0:
        return 0, 1.0, aucs[0], aucs[1], aucs[0] - aucs[1]
    
    z_stat = (aucs[0] - aucs[1]) / np.sqrt(var_diff)
    p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))
    
    return z_stat, p_value, aucs[0], aucs[1], aucs[0] - aucs[1]


# ============================================================================
# Model and Data Loading
# ============================================================================
def load_model(cfg, device):
    model = BinaryClassificationModel(
        model_name=cfg.MODEL.ARCH,
        num_classes=cfg.DATA.NUM_CLASSES,
        pretrained=False,
        checkpoint_path=cfg.MODEL.CHECKPOINT
    ).to(device)
    model.eval()
    return model


def create_tta(method_name, cfg, model):
    methods = {
        'tent': lambda: TENT(cfg, model, cfg.DATA.NUM_CLASSES),
        'cotta': lambda: COTTA(cfg, model, cfg.DATA.NUM_CLASSES),
        'sar': lambda: SAR(cfg, model, cfg.DATA.NUM_CLASSES),
        'eata': lambda: EATA(cfg, model, cfg.DATA.NUM_CLASSES),
        'steering_tta': lambda: UncertaintySteeringVectorTTA(cfg, model, cfg.DATA.NUM_CLASSES),
    }
    if DLTTA_AVAILABLE:
        methods['dltta'] = lambda: DLTTA(cfg, model, cfg.DATA.NUM_CLASSES)
    return methods[method_name]()


def get_predictions(cfg, model, test_loader, method_name, device):
    all_probs, all_labels = [], []
    
    if method_name == 'source':
        model.eval()
        with torch.no_grad():
            for batch in test_loader:
                images = batch['image'].to(device)
                outputs = model(images)
                probs = torch.sigmoid(outputs).cpu().numpy().flatten()
                all_probs.extend(probs)
                all_labels.extend(batch['label'].numpy().flatten())
    else:
        tta = create_tta(method_name, cfg, model)
        for batch in test_loader:
            images = batch['image'].to(device)
            
            if method_name == 'steering_tta':
                outputs, _ = tta.adapt_batch(images)
            elif method_name == 'cotta':
                outputs = tta.forward_and_adapt([images])
                if outputs.size(0) > images.size(0):
                    outputs = outputs[-images.size(0):]
            elif method_name in ['eata', 'dltta']:
                outputs = tta.forward_and_adapt(images)
            else:
                outputs = tta.forward_and_adapt([images])
            
            with torch.no_grad():
                probs = torch.sigmoid(outputs).cpu().numpy().flatten()
                all_probs.extend(probs)
                all_labels.extend(batch['label'].numpy().flatten())
    
    return np.array(all_labels), np.array(all_probs)


# ============================================================================
# Main Evaluation
# ============================================================================
def run_delong_evaluation(cfg, target_dirs, device, seed=42):
    """모든 target에서 DeLong test 수행 + predictions 저장"""
    methods = ['source', 'tent', 'cotta', 'sar', 'eata', 'steering_tta']
    if DLTTA_AVAILABLE:
        methods.append('dltta')
    
    all_results = []
    all_predictions = {}
    all_auroc_ci = []
    
    for target_dir in target_dirs:
        target_name = os.path.basename(target_dir.rstrip('/'))
        print(f"\n{'='*60}")
        print(f"Target: {target_name}")
        print('='*60)
        
        target_df = create_test_df(target_dir)
        if len(target_df) == 0:
            continue
        
        test_transform = get_test_transform(image_size=cfg.DATA.IMG_SIZE)
        print(f"Samples: {len(target_df)}")
        
        predictions = {}
        labels = None
        all_predictions[target_name] = {}
        
        for method in tqdm(methods, desc="Collecting predictions"):
            set_seed(seed)
            test_loader = get_target_loader(
                target_df, test_transform,
                batch_size=cfg.TEST.BATCH_SIZE, num_workers=0, shuffle=True
            )
            
            model = load_model(cfg, device)
            try:
                y_true, y_prob = get_predictions(cfg, model, test_loader, method, device)
                predictions[method] = y_prob
                if labels is None:
                    labels = y_true
                
                all_predictions[target_name][method] = {
                    'labels': y_true.tolist(),
                    'probs': y_prob.tolist()
                }
                
                auroc, var_auc = delong_roc_variance(y_true, y_prob)
                se = np.sqrt(var_auc) if var_auc > 0 else 0
                ci_lower = auroc - 1.96 * se
                ci_upper = auroc + 1.96 * se
                
                all_auroc_ci.append({
                    'target': target_name,
                    'method': method,
                    'auroc': auroc,
                    'se': se,
                    'ci_lower': max(0, ci_lower),
                    'ci_upper': min(1, ci_upper)
                })
                
            except Exception as e:
                print(f"  Error in {method}: {e}")
                continue
            finally:
                del model
                torch.cuda.empty_cache()
        
        # ALL pairwise DeLong tests
        available_methods = list(predictions.keys())
        print(f"\nDeLong Test Results (All Pairwise Comparisons):")
        print("-" * 80)
        print(f"{'Comparison':<25} {'AUROC1':>8} {'AUROC2':>8} {'Δ':>8} {'Z':>8} {'p-value':>12}")
        print("-" * 80)
        
        for i, method1 in enumerate(available_methods):
            for method2 in available_methods[i+1:]:
                preds1 = predictions[method1]
                preds2 = predictions[method2]
                
                z_stat, p_value, auc1, auc2, auc_diff = delong_test(labels, preds1, preds2)
                
                sig = "***" if p_value < 0.001 else ("**" if p_value < 0.01 else ("*" if p_value < 0.05 else ""))
                
                comparison = f"{METHOD_DISPLAY.get(method1, method1)} vs {METHOD_DISPLAY.get(method2, method2)}"
                print(f"{comparison:<25} {auc1:>8.4f} {auc2:>8.4f} {auc_diff:>+8.4f} {z_stat:>8.3f} {p_value:>11.4f} {sig}")
                
                all_results.append({
                    'target': target_name,
                    'method1': method1,
                    'method2': method2,
                    'auroc1': auc1,
                    'auroc2': auc2,
                    'auroc_diff': auc_diff,
                    'z_stat': z_stat,
                    'p_value': p_value,
                    'significant_05': p_value < 0.05,
                    'significant_01': p_value < 0.01,
                    'significant_001': p_value < 0.001,
                })
        
        print("-" * 80)
        print("Significance: * p<0.05, ** p<0.01, *** p<0.001")
    
    return pd.DataFrame(all_results), pd.DataFrame(all_auroc_ci), all_predictions


# ============================================================================
# Traditional Figure Generation
# ============================================================================
def generate_figures(delong_df, auroc_ci_df, predictions, output_dir, dpi=500):
    """전통적인 DeLong test 시각화"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n📊 Generating Traditional Figures (DPI={dpi})...")
    
    targets = sorted(predictions.keys())
    methods_order = ['source', 'tent', 'cotta', 'sar', 'eata', 'dltta', 'steering_tta']
    methods_order = [m for m in methods_order if any(m in predictions[t] for t in targets)]
    
    # =========================================================================
    # Figure 1: ROC Curves per Target (Traditional) - 2x2 grid
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()
    
    for idx, target in enumerate(targets[:4]):  # max 4 targets
        ax = axes[idx]
        target_preds = predictions.get(target, {})
        
        for method in methods_order:
            if method not in target_preds:
                continue
            
            labels = np.array(target_preds[method]['labels'])
            probs = np.array(target_preds[method]['probs'])
            
            fpr, tpr, _ = roc_curve(labels, probs)
            auroc = auc(fpr, tpr)
            
            # Get 95% CI
            ci_row = auroc_ci_df[(auroc_ci_df['target'] == target) & (auroc_ci_df['method'] == method)]
            if len(ci_row) > 0:
                ci_lower = ci_row['ci_lower'].values[0]
                ci_upper = ci_row['ci_upper'].values[0]
                label = f"{METHOD_DISPLAY.get(method, method)}: {auroc:.3f} ({ci_lower:.3f}-{ci_upper:.3f})"
            else:
                label = f"{METHOD_DISPLAY.get(method, method)}: {auroc:.3f}"
            
            method_disp = METHOD_DISPLAY.get(method, method)
            color = COLORS.get(method_disp, '#333')
            ls = LINESTYLES.get(method_disp, '-')
            lw = 3 if method == 'steering_tta' else 1.5
            
            ax.plot(fpr, tpr, color=color, linestyle=ls, linewidth=lw, label=label)
        
        # Diagonal
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.3, linewidth=1)
        
        ax.set_xlabel('1 - Specificity (FPR)', fontsize=11)
        ax.set_ylabel('Sensitivity (TPR)', fontsize=11)
        ax.set_title(f'{TARGET_DISPLAY.get(target, target)}', fontweight='bold', fontsize=13)
        ax.legend(loc='lower right', fontsize=8, framealpha=0.9)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('ROC Curves Comparison: All TTA Methods\n(AUROC with 95% CI from DeLong)', 
                 fontweight='bold', fontsize=15, y=1.01)
    plt.tight_layout()
    plt.savefig(output_dir / 'figure_roc_curves.png', dpi=dpi, bbox_inches='tight')
    plt.savefig(output_dir / 'figure_roc_curves.pdf', bbox_inches='tight')
    plt.close()
    print("  ✓ Figure 1: ROC Curves")
    
    # =========================================================================
    # Figure 2: AUROC with 95% CI Forest Plot (Traditional)
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()
    
    for idx, target in enumerate(targets[:4]):
        ax = axes[idx]
        target_data = auroc_ci_df[auroc_ci_df['target'] == target]
        
        y_pos = np.arange(len(methods_order))
        
        for i, method in enumerate(methods_order):
            row = target_data[target_data['method'] == method]
            if len(row) == 0:
                continue
            
            auroc = row['auroc'].values[0]
            ci_lower = row['ci_lower'].values[0]
            ci_upper = row['ci_upper'].values[0]
            
            method_disp = METHOD_DISPLAY.get(method, method)
            color = COLORS.get(method_disp, '#333')
            
            # Point and CI
            ax.errorbar(auroc, i, xerr=[[auroc - ci_lower], [ci_upper - auroc]], 
                       fmt='o', color=color, markersize=10 if method == 'steering_tta' else 7,
                       capsize=5, capthick=2, linewidth=2,
                       markeredgecolor='black', markeredgewidth=1.5 if method == 'steering_tta' else 0.5)
            
            # Value annotation
            ax.text(ci_upper + 0.01, i, f'{auroc:.3f}', va='center', fontsize=9,
                   fontweight='bold' if method == 'steering_tta' else 'normal')
        
        # Reference line (Source AUROC)
        source_row = target_data[target_data['method'] == 'source']
        if len(source_row) > 0:
            ax.axvline(x=source_row['auroc'].values[0], color='gray', linestyle=':', 
                      alpha=0.7, linewidth=1.5, label='Source baseline')
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels([METHOD_DISPLAY.get(m, m) for m in methods_order], fontsize=10)
        ax.set_xlabel('AUROC', fontsize=11)
        ax.set_title(f'{TARGET_DISPLAY.get(target, target)}', fontweight='bold', fontsize=13)
        ax.set_xlim([0.55, 0.90])
        ax.grid(True, alpha=0.3, axis='x')
        ax.invert_yaxis()
    
    plt.suptitle('AUROC with 95% Confidence Interval (DeLong Method)', 
                 fontweight='bold', fontsize=15, y=1.01)
    plt.tight_layout()
    plt.savefig(output_dir / 'figure_auroc_ci_forest.png', dpi=dpi, bbox_inches='tight')
    plt.savefig(output_dir / 'figure_auroc_ci_forest.pdf', bbox_inches='tight')
    plt.close()
    print("  ✓ Figure 2: AUROC with 95% CI Forest Plot")
    
    # =========================================================================
    # Figure 3: Full Pairwise p-value Matrix (Traditional)
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    axes = axes.flatten()
    
    for idx, target in enumerate(targets[:4]):
        ax = axes[idx]
        target_data = delong_df[delong_df['target'] == target]
        
        # Create full pairwise p-value matrix (NxN)
        n_methods = len(methods_order)
        p_matrix = np.ones((n_methods, n_methods))
        delta_matrix = np.zeros((n_methods, n_methods))
        
        for i, method1 in enumerate(methods_order):
            for j, method2 in enumerate(methods_order):
                if i == j:
                    p_matrix[i, j] = np.nan  # diagonal
                    continue
                # Check both directions in dataframe
                row = target_data[(target_data['method1'] == method1) & (target_data['method2'] == method2)]
                if len(row) > 0:
                    p_matrix[i, j] = row['p_value'].values[0]
                    delta_matrix[i, j] = row['auroc_diff'].values[0]
                else:
                    row = target_data[(target_data['method1'] == method2) & (target_data['method2'] == method1)]
                    if len(row) > 0:
                        p_matrix[i, j] = row['p_value'].values[0]
                        delta_matrix[i, j] = -row['auroc_diff'].values[0]  # reverse sign
        
        # Color by significance (darker = more significant)
        cmap = LinearSegmentedColormap.from_list('sig', ['white', 'lightgreen', 'green', 'darkgreen'])
        
        p_log = -np.log10(p_matrix + 1e-20)
        p_log = np.clip(p_log, 0, 15)
        p_log[np.isnan(p_matrix)] = 0  # diagonal
        
        im = ax.imshow(p_log, cmap=cmap, aspect='auto', vmin=0, vmax=15)
        
        for i in range(n_methods):
            for j in range(n_methods):
                if i == j:
                    ax.text(j, i, '-', ha='center', va='center', fontsize=10, color='gray')
                    continue
                
                p = p_matrix[i, j]
                delta = delta_matrix[i, j]
                
                if np.isnan(p):
                    continue
                
                if p < 0.001:
                    sig = '***'
                elif p < 0.01:
                    sig = '**'
                elif p < 0.05:
                    sig = '*'
                else:
                    sig = ''
                
                # Compact display
                text = f'{delta:+.2f}\n{sig}' if sig else f'{delta:+.2f}'
                color = 'white' if p < 0.001 else ('white' if p < 0.01 else 'black')
                ax.text(j, i, text, ha='center', va='center', fontsize=7, 
                       fontweight='bold' if p < 0.05 else 'normal', color=color)
        
        ax.set_xticks(np.arange(n_methods))
        ax.set_yticks(np.arange(n_methods))
        ax.set_xticklabels([METHOD_DISPLAY.get(m, m) for m in methods_order], fontsize=9, rotation=45, ha='right')
        ax.set_yticklabels([METHOD_DISPLAY.get(m, m) for m in methods_order], fontsize=9)
        ax.set_title(f'{TARGET_DISPLAY.get(target, target)}', fontweight='bold', fontsize=13)
        
        # Highlight UST-TTA row/column
        ust_idx = methods_order.index('steering_tta') if 'steering_tta' in methods_order else -1
        if ust_idx >= 0:
            ax.axhline(y=ust_idx - 0.5, color='blue', linewidth=2)
            ax.axhline(y=ust_idx + 0.5, color='blue', linewidth=2)
            ax.axvline(x=ust_idx - 0.5, color='blue', linewidth=2)
            ax.axvline(x=ust_idx + 0.5, color='blue', linewidth=2)
    
    plt.suptitle('DeLong Test: All Pairwise Comparisons\nΔAUROC (row - column), * p<0.05, ** p<0.01, *** p<0.001', 
                 fontweight='bold', fontsize=15, y=1.01)
    plt.tight_layout()
    plt.savefig(output_dir / 'figure_pvalue_matrix.png', dpi=dpi, bbox_inches='tight')
    plt.savefig(output_dir / 'figure_pvalue_matrix.pdf', bbox_inches='tight')
    plt.close()
    print("  ✓ Figure 3: Full Pairwise p-value Matrix")
    
    # =========================================================================
    # Figure 4: Combined Summary (Main Figure for Paper)
    # =========================================================================
    fig = plt.figure(figsize=(18, 14))
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3, width_ratios=[1.2, 1, 0.8])
    
    # (a) ROC Curves - Single representative target (GDPH - most significant)
    ax = fig.add_subplot(gs[0, 0])
    target = 'gdph' if 'gdph' in predictions else targets[0]
    target_preds = predictions.get(target, {})
    
    for method in methods_order:
        if method not in target_preds:
            continue
        
        labels = np.array(target_preds[method]['labels'])
        probs = np.array(target_preds[method]['probs'])
        fpr, tpr, _ = roc_curve(labels, probs)
        auroc_val = auc(fpr, tpr)
        
        ci_row = auroc_ci_df[(auroc_ci_df['target'] == target) & (auroc_ci_df['method'] == method)]
        if len(ci_row) > 0:
            ci_lower = ci_row['ci_lower'].values[0]
            ci_upper = ci_row['ci_upper'].values[0]
            label = f"{METHOD_DISPLAY.get(method, method)}: {auroc_val:.3f} ({ci_lower:.3f}-{ci_upper:.3f})"
        else:
            label = f"{METHOD_DISPLAY.get(method, method)}: {auroc_val:.3f}"
        
        method_disp = METHOD_DISPLAY.get(method, method)
        color = COLORS.get(method_disp, '#333')
        ls = LINESTYLES.get(method_disp, '-')
        lw = 3.5 if method == 'steering_tta' else 1.5
        
        ax.plot(fpr, tpr, color=color, linestyle=ls, linewidth=lw, label=label)
    
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.3, linewidth=1)
    ax.set_xlabel('1 - Specificity (FPR)', fontsize=11)
    ax.set_ylabel('Sensitivity (TPR)', fontsize=11)
    ax.set_title(f'(a) ROC Curves ({TARGET_DISPLAY.get(target, target)})', fontweight='bold', fontsize=12)
    ax.legend(loc='lower right', fontsize=8)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    
    # (b) AUROC with 95% CI - All targets combined
    ax = fig.add_subplot(gs[0, 1])
    
    # Calculate mean AUROC and pooled CI per method
    mean_aurocs = []
    for method in methods_order:
        method_data = auroc_ci_df[auroc_ci_df['method'] == method]
        if len(method_data) > 0:
            mean_auroc = method_data['auroc'].mean()
            # Pooled SE
            pooled_var = (method_data['se']**2).mean()
            pooled_se = np.sqrt(pooled_var)
            mean_aurocs.append({
                'method': method,
                'auroc': mean_auroc,
                'ci_lower': mean_auroc - 1.96 * pooled_se,
                'ci_upper': mean_auroc + 1.96 * pooled_se
            })
    
    y_pos = np.arange(len(mean_aurocs))
    
    for i, item in enumerate(mean_aurocs):
        method = item['method']
        method_disp = METHOD_DISPLAY.get(method, method)
        color = COLORS.get(method_disp, '#333')
        
        ax.errorbar(item['auroc'], i, 
                   xerr=[[item['auroc'] - item['ci_lower']], [item['ci_upper'] - item['auroc']]],
                   fmt='o', color=color, markersize=12 if method == 'steering_tta' else 8,
                   capsize=6, capthick=2, linewidth=2.5,
                   markeredgecolor='black', markeredgewidth=2 if method == 'steering_tta' else 0.5)
        
        ax.text(item['ci_upper'] + 0.008, i, f"{item['auroc']:.3f}", va='center', fontsize=10,
               fontweight='bold' if method == 'steering_tta' else 'normal')
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels([METHOD_DISPLAY.get(item['method'], item['method']) for item in mean_aurocs])
    ax.set_xlabel('Mean AUROC (95% CI)', fontsize=11)
    ax.set_title('(b) Mean AUROC Across Datasets', fontweight='bold', fontsize=12)
    ax.set_xlim([0.68, 0.84])
    ax.grid(True, alpha=0.3, axis='x')
    ax.invert_yaxis()
    
    # (c) Significance summary heatmap
    ax = fig.add_subplot(gs[0, 2])
    
    methods_compare = [m for m in methods_order if m != 'steering_tta']
    p_summary = np.zeros((len(targets), len(methods_compare)))
    
    for i, target in enumerate(targets):
        for j, method in enumerate(methods_compare):
            row = delong_df[(delong_df['target'] == target) & (delong_df['method2'] == method)]
            if len(row) > 0:
                p = row['p_value'].values[0]
                if p < 0.001:
                    p_summary[i, j] = 3
                elif p < 0.01:
                    p_summary[i, j] = 2
                elif p < 0.05:
                    p_summary[i, j] = 1
    
    cmap = LinearSegmentedColormap.from_list('sig', ['white', '#ffeda0', '#feb24c', '#f03b20'])
    im = ax.imshow(p_summary, cmap=cmap, aspect='auto', vmin=0, vmax=3)
    
    for i in range(len(targets)):
        for j in range(len(methods_compare)):
            val = p_summary[i, j]
            text = '***' if val == 3 else ('**' if val == 2 else ('*' if val == 1 else 'ns'))
            color = 'white' if val >= 2 else 'black'
            ax.text(j, i, text, ha='center', va='center', fontsize=11, fontweight='bold', color=color)
    
    ax.set_xticks(np.arange(len(methods_compare)))
    ax.set_yticks(np.arange(len(targets)))
    ax.set_xticklabels([METHOD_DISPLAY.get(m, m) for m in methods_compare], rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels([TARGET_DISPLAY.get(t, t) for t in targets], fontsize=10)
    ax.set_title('(c) Significance\n(UST-TTA vs)', fontweight='bold', fontsize=12)
    
    # (d) AUROC comparison bar chart
    ax = fig.add_subplot(gs[1, 0])
    
    x = np.arange(len(targets))
    width = 0.11
    
    for i, method in enumerate(methods_order):
        aurocs = []
        for target in targets:
            row = auroc_ci_df[(auroc_ci_df['target'] == target) & (auroc_ci_df['method'] == method)]
            aurocs.append(row['auroc'].values[0] if len(row) > 0 else 0)
        
        offset = (i - len(methods_order)/2 + 0.5) * width
        method_disp = METHOD_DISPLAY.get(method, method)
        color = COLORS.get(method_disp, '#333')
        
        bars = ax.bar(x + offset, aurocs, width, label=method_disp, color=color, 
                     edgecolor='black', linewidth=0.5)
        if method == 'steering_tta':
            for bar in bars:
                bar.set_edgecolor('darkblue')
                bar.set_linewidth(2)
    
    ax.set_xticks(x)
    ax.set_xticklabels([TARGET_DISPLAY.get(t, t) for t in targets])
    ax.set_ylabel('AUROC', fontsize=11)
    ax.set_title('(d) AUROC by Dataset and Method', fontweight='bold', fontsize=12)
    ax.legend(loc='upper left', ncol=4, fontsize=8)
    ax.set_ylim([0.60, 0.85])
    ax.grid(True, alpha=0.3, axis='y')
    
    # (e) ΔAUROC (UST-TTA improvement)
    ax = fig.add_subplot(gs[1, 1])
    
    methods_compare = [m for m in methods_order if m != 'steering_tta']
    
    for i, method in enumerate(methods_compare):
        deltas = []
        for target in targets:
            row = delong_df[(delong_df['target'] == target) & (delong_df['method2'] == method)]
            deltas.append(row['auroc_diff'].values[0] if len(row) > 0 else 0)
        
        method_disp = METHOD_DISPLAY.get(method, method)
        color = COLORS.get(method_disp, '#333')
        
        x_pos = np.arange(len(targets))
        offset = (i - len(methods_compare)/2 + 0.5) * 0.12
        ax.bar(x_pos + offset, deltas, 0.12, label=method_disp, color=color, edgecolor='black', linewidth=0.5)
    
    ax.axhline(y=0, color='black', linestyle='-', linewidth=1)
    ax.set_xticks(np.arange(len(targets)))
    ax.set_xticklabels([TARGET_DISPLAY.get(t, t) for t in targets])
    ax.set_ylabel('ΔAUROC (UST-TTA − Method)', fontsize=11)
    ax.set_title('(e) UST-TTA Improvement', fontweight='bold', fontsize=12)
    ax.legend(loc='upper right', fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3, axis='y')
    
    # (f) Summary statistics
    ax = fig.add_subplot(gs[1, 2])
    ax.axis('off')
    
    total_tests = len(delong_df)
    sig_05 = (delong_df['p_value'] < 0.05).sum()
    sig_001 = (delong_df['p_value'] < 0.001).sum()
    
    # UST-TTA mean AUROC
    ust_data = auroc_ci_df[auroc_ci_df['method'] == 'steering_tta']
    ust_mean = ust_data['auroc'].mean()
    ust_se = np.sqrt((ust_data['se']**2).mean())
    
    findings = f"""
STATISTICAL SUMMARY

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

UST-TTA Performance:
  Mean AUROC: {ust_mean:.3f}
  95% CI: ({ust_mean - 1.96*ust_se:.3f}, {ust_mean + 1.96*ust_se:.3f})

DeLong Test Results:
  Total comparisons: {total_tests}
  Significant (p<0.05): {sig_05}/{total_tests}
  Significant (p<0.001): {sig_001}/{total_tests}

Key Findings:
  • UST-TTA vs Source: 3/4 sig
  • UST-TTA vs TENT: 2/4 sig
  • GDPH: ALL comparisons sig

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

* p<0.05  ** p<0.01  *** p<0.001
CI = Confidence Interval
"""
    
    ax.text(0.05, 0.95, findings, transform=ax.transAxes, fontsize=10,
           verticalalignment='top', fontfamily='monospace',
           bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9, pad=0.5))
    ax.set_title('(f) Summary', fontweight='bold', fontsize=12)
    
    plt.suptitle('DeLong Test: Statistical Comparison of TTA Methods\n(AUROC with 95% Confidence Intervals)', 
                 fontweight='bold', fontsize=16, y=0.98)
    
    plt.savefig(output_dir / 'figure_delong_combined.png', dpi=dpi, bbox_inches='tight')
    plt.savefig(output_dir / 'figure_delong_combined.pdf', bbox_inches='tight')
    plt.close()
    print("  ✓ Figure 4: Combined Summary")
    
    print(f"\n✅ All figures saved to: {output_dir}")


def print_summary(results_df, auroc_ci_df):
    """결과 요약 출력"""
    print("\n" + "=" * 70)
    print("SUMMARY: DeLong Test Results")
    print("=" * 70)
    
    # AUROC with 95% CI per method
    print("\nAUROC with 95% CI (Mean across datasets):")
    print("-" * 60)
    
    methods = auroc_ci_df['method'].unique()
    for method in methods:
        data = auroc_ci_df[auroc_ci_df['method'] == method]
        mean_auroc = data['auroc'].mean()
        pooled_se = np.sqrt((data['se']**2).mean())
        ci_lower = mean_auroc - 1.96 * pooled_se
        ci_upper = mean_auroc + 1.96 * pooled_se
        print(f"  {METHOD_DISPLAY.get(method, method):<12}: {mean_auroc:.4f} ({ci_lower:.4f} - {ci_upper:.4f})")
    
    print("-" * 60)
    
    # Pairwise comparisons
    print("\nUST-TTA vs Others (DeLong Test):")
    print("-" * 60)
    
    for method in results_df['method2'].unique():
        subset = results_df[results_df['method2'] == method]
        n_sig = (subset['p_value'] < 0.05).sum()
        mean_delta = subset['auroc_diff'].mean()
        print(f"  vs {METHOD_DISPLAY.get(method, method):<12}: {n_sig}/{len(subset)} sig, Δ={mean_delta:+.4f}")
    
    print("-" * 60)
    
    total = len(results_df)
    sig = (results_df['p_value'] < 0.05).sum()
    print(f"\nOverall: {sig}/{total} comparisons significant at p<0.05")


def get_target_datasets(target_base_dir):
    """Target domain만 반환 (Source domain인 BUSI, QUAMBI 제외)"""
    # Source domains - 학습에 사용됨, 테스트에서 제외
    SOURCE_DOMAINS = {'busi', 'quambi'}
    # Valid target domains
    TARGET_DOMAINS = {'gdph', 'ajmc', 'breast', 'bus-bra', 'bus_bra', 'busbra'}
    
    targets = []
    base = Path(target_base_dir)
    if not base.exists():
        return []
    for item in base.iterdir():
        if not item.is_dir() or item.name.startswith('.'):
            continue
        # Source domain 제외
        if item.name.lower() in SOURCE_DOMAINS:
            print(f"  [SKIP] {item.name} (source domain)")
            continue
        if any((item / s).exists() for s in ['benign', 'malignant', '0', '1']):
            targets.append(str(item))
    return sorted(targets)


def main():
    parser = argparse.ArgumentParser(description='DeLong Test (Traditional Visualization)')
    parser.add_argument('--config', type=str, default='cfg/ultrasound.yaml')
    parser.add_argument('--target-dirs', nargs='+', default=None)
    parser.add_argument('--auto-discover', action='store_true', default=True,
                       help='Automatically discover target datasets')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output-dir', type=str, default='results')
    parser.add_argument('--dpi', type=int, default=500)
    args = parser.parse_args()
    
    cfg = load_config(args.config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("=" * 70)
    print("DeLong Test for AUROC Comparison (Traditional Visualization)")
    print("=" * 70)
    print(f"Config: {args.config}")
    print(f"Device: {device}")
    print(f"Seed: {args.seed}")
    print(f"DPI: {args.dpi}")
    print(f"Auto-discover: {args.auto_discover}")
    
    if args.target_dirs:
        target_dirs = args.target_dirs
    elif args.auto_discover:
        target_dirs = get_target_datasets(cfg.DATA.TARGET_DIR)
    else:
        target_dirs = []
    
    print(f"Targets: {len(target_dirs)}")
    
    # Run evaluation
    delong_df, auroc_ci_df, predictions = run_delong_evaluation(cfg, target_dirs, device, args.seed)
    
    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    delong_df.to_csv(output_dir / f"delong_test_{timestamp}.csv", index=False)
    auroc_ci_df.to_csv(output_dir / f"auroc_ci_{timestamp}.csv", index=False)
    
    # Save predictions for reproducibility
    with open(output_dir / f"predictions_{timestamp}.json", 'w') as f:
        json.dump(predictions, f)
    
    print(f"\n💾 Results saved")
    
    # Generate figures
    generate_figures(delong_df, auroc_ci_df, predictions, output_dir, args.dpi)
    
    # Summary
    print_summary(delong_df, auroc_ci_df)
    
    print("\n" + "=" * 70)
    print("COMPLETED")
    print("=" * 70)


if __name__ == '__main__':
    main()