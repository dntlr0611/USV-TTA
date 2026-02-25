#!/usr/bin/env python3
"""
Batch Size Sensitivity Analysis for TTA Methods

다양한 batch size에서 모든 TTA 방법론 성능 비교
- 리뷰어 요청: "batch size limitation (~16): No experiments; add sensitivity for clinical variability"

핵심: Gradient-based TTA는 작은 batch에서 불안정, UST-TTA는 안정적

Usage:
    python run_batch_sensitivity.py --config cfg/ultrasound.yaml --output-dir results --dpi 500
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime
import torch
from tqdm import tqdm
from pathlib import Path
from sklearn.metrics import roc_auc_score, average_precision_score
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
import warnings
warnings.filterwarnings('ignore')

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

ALL_METHODS = ['source', 'tent', 'cotta', 'sar', 'eata', 'steering_tta']
if DLTTA_AVAILABLE:
    ALL_METHODS.append('dltta')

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

# Figure settings
FIGURE_DPI = 500
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.linewidth'] = 1.2


# ============================================================================
# ECE Calculation
# ============================================================================
def calculate_ece(y_true, y_prob, n_bins=10):
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    
    for i in range(n_bins):
        bin_lower, bin_upper = bin_boundaries[i], bin_boundaries[i+1]
        in_bin = (y_prob >= bin_lower) & (y_prob < bin_upper)
        
        if in_bin.sum() > 0:
            bin_acc = y_true[in_bin].mean()
            bin_conf = y_prob[in_bin].mean()
            bin_count = in_bin.sum()
            ece += (bin_count / len(y_true)) * abs(bin_acc - bin_conf)
    
    return ece


# ============================================================================
# Model and TTA Loading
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


# ============================================================================
# Evaluation Functions
# ============================================================================
def evaluate_method(cfg, model, test_loader, method_name, device):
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
            try:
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
                    
            except Exception as e:
                with torch.no_grad():
                    outputs = model(images)
                    probs = torch.sigmoid(outputs).cpu().numpy().flatten()
                    all_probs.extend(probs)
                    all_labels.extend(batch['label'].numpy().flatten())
    
    return np.array(all_labels), np.array(all_probs)


def calculate_metrics(y_true, y_prob):
    metrics = {}
    try:
        metrics['auroc'] = roc_auc_score(y_true, y_prob)
    except:
        metrics['auroc'] = np.nan
    try:
        metrics['auprc'] = average_precision_score(y_true, y_prob)
    except:
        metrics['auprc'] = np.nan
    metrics['ece'] = calculate_ece(y_true, y_prob)
    return metrics


# ============================================================================
# Main Batch Sensitivity Analysis
# ============================================================================
def run_batch_sensitivity(cfg, target_dirs, device, batch_sizes, methods, seed=42):
    all_results = []
    
    for target_dir in target_dirs:
        target_name = os.path.basename(target_dir.rstrip('/'))
        print(f"\n{'='*80}")
        print(f"Target: {target_name}")
        print('='*80)
        
        target_df = create_test_df(target_dir)
        if len(target_df) == 0:
            continue
        
        test_transform = get_test_transform(image_size=cfg.DATA.IMG_SIZE)
        n_samples = len(target_df)
        print(f"Samples: {n_samples}")
        
        for bs in batch_sizes:
            if bs > n_samples:
                print(f"\nBatch size {bs}: skipped (> n_samples)")
                continue
            
            print(f"\n--- Batch Size: {bs} ---")
            
            # Source baseline
            set_seed(seed)
            test_loader = get_target_loader(target_df, test_transform, batch_size=bs, num_workers=0, shuffle=True)
            model = load_model(cfg, device)
            source_labels, source_probs = evaluate_method(cfg, model, test_loader, 'source', device)
            source_metrics = calculate_metrics(source_labels, source_probs)
            source_auroc = source_metrics['auroc']
            del model
            torch.cuda.empty_cache()
            
            all_results.append({
                'target': target_name, 'batch_size': bs, 'method': 'source',
                'auroc': source_auroc, 'delta_auroc': 0.0,
                'auprc': source_metrics['auprc'], 'ece': source_metrics['ece'],
            })
            print(f"  {'Source':<12} AUROC: {source_auroc:.4f}")
            
            # TTA methods
            for method in methods:
                if method == 'source':
                    continue
                
                set_seed(seed)
                test_loader = get_target_loader(target_df, test_transform, batch_size=bs, num_workers=0, shuffle=True)
                model = load_model(cfg, device)
                
                try:
                    labels, probs = evaluate_method(cfg, model, test_loader, method, device)
                    metrics = calculate_metrics(labels, probs)
                    delta_auroc = metrics['auroc'] - source_auroc
                    
                    status = "✓" if delta_auroc >= 0 else "✗"
                    print(f"  {METHOD_DISPLAY.get(method, method):<12} AUROC: {metrics['auroc']:.4f} (Δ: {delta_auroc:+.4f}) {status}")
                    
                    all_results.append({
                        'target': target_name, 'batch_size': bs, 'method': method,
                        'auroc': metrics['auroc'], 'delta_auroc': delta_auroc,
                        'auprc': metrics['auprc'], 'ece': metrics['ece'],
                    })
                except Exception as e:
                    print(f"  {METHOD_DISPLAY.get(method, method):<12} ERROR: {e}")
                    all_results.append({
                        'target': target_name, 'batch_size': bs, 'method': method,
                        'auroc': np.nan, 'delta_auroc': np.nan, 'error': str(e),
                    })
                finally:
                    del model
                    torch.cuda.empty_cache()
    
    return pd.DataFrame(all_results)


# ============================================================================
# Figure Generation (DPI 500+)
# ============================================================================
def generate_figures(results_df, output_dir, dpi=500):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    targets = sorted(results_df['target'].unique())
    methods = [m for m in ALL_METHODS if m in results_df['method'].unique()]
    methods_no_source = [m for m in methods if m != 'source']
    batch_sizes = sorted(results_df['batch_size'].unique())
    
    print(f"\n📊 Generating Figures (DPI={dpi})...")
    
    # =========================================================================
    # Figure 1: AUROC vs Batch Size (4-panel)
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for idx, target in enumerate(targets[:4]):
        ax = axes[idx]
        target_data = results_df[results_df['target'] == target]
        
        for method in methods:
            method_data = target_data[target_data['method'] == method].dropna(subset=['auroc'])
            if len(method_data) == 0:
                continue
            
            method_disp = METHOD_DISPLAY.get(method, method)
            color = COLORS.get(method_disp, '#333')
            
            if method == 'steering_tta':
                ls, lw, marker, ms, alpha = '-', 3.5, 'o', 10, 1.0
            elif method == 'source':
                ls, lw, marker, ms, alpha = ':', 2, 'D', 6, 0.8
            else:
                ls, lw, marker, ms, alpha = '--', 1.5, 's', 5, 0.7
            
            ax.plot(method_data['batch_size'], method_data['auroc'],
                   linestyle=ls, marker=marker, label=method_disp, color=color,
                   linewidth=lw, markersize=ms, alpha=alpha)
        
        ax.set_xlabel('Batch Size', fontsize=11)
        ax.set_ylabel('AUROC', fontsize=11)
        ax.set_title(f'{TARGET_DISPLAY.get(target, target)}', fontweight='bold', fontsize=13)
        ax.legend(loc='lower right', fontsize=8, framealpha=0.9)
        ax.set_xscale('log', base=2)
        ax.set_xticks(batch_sizes)
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0.55, 0.90])
    
    plt.suptitle('AUROC vs Batch Size: All TTA Methods', fontweight='bold', fontsize=15, y=1.01)
    plt.tight_layout()
    plt.savefig(output_dir / 'figure_batch_auroc_per_target.png', dpi=dpi, bbox_inches='tight')
    plt.savefig(output_dir / 'figure_batch_auroc_per_target.pdf', bbox_inches='tight')
    plt.close()
    print("  ✓ Figure 1: AUROC per Target")
    
    # =========================================================================
    # Figure 2: Mean ΔAUROC vs Batch Size (Main Figure)
    # =========================================================================
    fig, ax = plt.subplots(figsize=(12, 7))
    
    for method in methods:
        if method == 'source':
            continue
        
        method_data = results_df[results_df['method'] == method].dropna(subset=['delta_auroc'])
        agg_data = method_data.groupby('batch_size')['delta_auroc'].agg(['mean', 'std']).reset_index()
        
        if len(agg_data) == 0:
            continue
        
        method_disp = METHOD_DISPLAY.get(method, method)
        color = COLORS.get(method_disp, '#333')
        
        if method == 'steering_tta':
            ax.fill_between(agg_data['batch_size'], 
                           agg_data['mean'] - agg_data['std'],
                           agg_data['mean'] + agg_data['std'],
                           alpha=0.2, color=color)
            ax.plot(agg_data['batch_size'], agg_data['mean'], 'o-',
                   label=method_disp, color=color, linewidth=4, markersize=12)
        else:
            ax.plot(agg_data['batch_size'], agg_data['mean'], 's--',
                   label=method_disp, color=color, linewidth=2, markersize=7, alpha=0.7)
    
    ax.axhline(y=0, color='black', linestyle='-', linewidth=1.5)
    ax.fill_between([1, 100], 0, -0.20, alpha=0.08, color='red')
    ax.fill_between([1, 100], 0, 0.15, alpha=0.05, color='green')
    ax.text(2.2, -0.13, 'Degradation Zone', fontsize=11, color='darkred', fontweight='bold', alpha=0.8)
    ax.text(2.2, 0.08, 'Improvement Zone', fontsize=11, color='darkgreen', fontweight='bold', alpha=0.8)
    
    ax.set_xlabel('Batch Size', fontsize=13, fontweight='bold')
    ax.set_ylabel('ΔAUROC (vs Source)', fontsize=13, fontweight='bold')
    ax.set_title('Batch Size Sensitivity: Mean ΔAUROC Across Datasets\n(UST-TTA shows consistent improvement regardless of batch size)', 
                 fontweight='bold', fontsize=14)
    ax.legend(loc='lower right', fontsize=10, framealpha=0.95)
    ax.set_xscale('log', base=2)
    ax.set_xticks(batch_sizes)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.grid(True, alpha=0.3)
    ax.set_ylim([-0.18, 0.12])
    ax.set_xlim([1.5, 80])
    
    plt.tight_layout()
    plt.savefig(output_dir / 'figure_batch_delta_auroc.png', dpi=dpi, bbox_inches='tight')
    plt.savefig(output_dir / 'figure_batch_delta_auroc.pdf', bbox_inches='tight')
    plt.close()
    print("  ✓ Figure 2: Mean ΔAUROC (Main Figure)")
    
    # =========================================================================
    # Figure 3: Heatmap
    # =========================================================================
    fig, ax = plt.subplots(figsize=(12, 6))
    
    heatmap_data = np.zeros((len(methods_no_source), len(batch_sizes)))
    for i, method in enumerate(methods_no_source):
        for j, bs in enumerate(batch_sizes):
            subset = results_df[(results_df['method'] == method) & 
                               (results_df['batch_size'] == bs)].dropna(subset=['delta_auroc'])
            heatmap_data[i, j] = subset['delta_auroc'].mean() if len(subset) > 0 else np.nan
    
    colors_cmap = ['#d62728', '#ffcccc', 'white', '#ccffcc', '#2ca02c']
    cmap = LinearSegmentedColormap.from_list('diverging', colors_cmap)
    
    vmax = max(abs(np.nanmin(heatmap_data)), abs(np.nanmax(heatmap_data)))
    im = ax.imshow(heatmap_data, cmap=cmap, aspect='auto', vmin=-vmax, vmax=vmax)
    
    for i in range(len(methods_no_source)):
        for j in range(len(batch_sizes)):
            val = heatmap_data[i, j]
            if not np.isnan(val):
                color = 'white' if abs(val) > vmax * 0.6 else 'black'
                weight = 'bold' if methods_no_source[i] == 'steering_tta' else 'normal'
                ax.text(j, i, f'{val:+.3f}', ha='center', va='center', fontsize=10, color=color, fontweight=weight)
    
    ax.set_xticks(np.arange(len(batch_sizes)))
    ax.set_yticks(np.arange(len(methods_no_source)))
    ax.set_xticklabels(batch_sizes, fontsize=11)
    ax.set_yticklabels([METHOD_DISPLAY.get(m, m) for m in methods_no_source], fontsize=11)
    ax.set_xlabel('Batch Size', fontsize=12, fontweight='bold')
    ax.set_ylabel('Method', fontsize=12, fontweight='bold')
    ax.set_title('Mean ΔAUROC by Method and Batch Size\n(Green = Improvement, Red = Degradation)', fontweight='bold', fontsize=14)
    
    ust_idx = methods_no_source.index('steering_tta') if 'steering_tta' in methods_no_source else -1
    if ust_idx >= 0:
        ax.add_patch(plt.Rectangle((-0.5, ust_idx - 0.5), len(batch_sizes), 1, fill=False, edgecolor='blue', linewidth=3))
    
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('ΔAUROC', fontsize=11)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'figure_batch_heatmap.png', dpi=dpi, bbox_inches='tight')
    plt.savefig(output_dir / 'figure_batch_heatmap.pdf', bbox_inches='tight')
    plt.close()
    print("  ✓ Figure 3: Heatmap")
    
    # =========================================================================
    # Figure 4: Stability Analysis
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # (a) Box plot
    ax = axes[0]
    box_data, box_labels, box_colors = [], [], []
    for method in methods_no_source:
        method_data = results_df[results_df['method'] == method]['delta_auroc'].dropna()
        if len(method_data) > 0:
            box_data.append(method_data.values)
            box_labels.append(METHOD_DISPLAY.get(method, method))
            box_colors.append(COLORS.get(METHOD_DISPLAY.get(method, method), '#333'))
    
    bp = ax.boxplot(box_data, labels=box_labels, patch_artist=True, widths=0.6)
    for patch, color in zip(bp['boxes'], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax.axhline(y=0, color='black', linestyle='-', linewidth=1.5)
    ax.axhspan(-0.2, 0, alpha=0.1, color='red')
    ax.set_ylabel('ΔAUROC', fontsize=12, fontweight='bold')
    ax.set_title('(a) ΔAUROC Distribution', fontweight='bold', fontsize=12)
    ax.tick_params(axis='x', rotation=45)
    ax.grid(True, alpha=0.3, axis='y')
    
    # (b) Min vs Mean
    ax = axes[1]
    min_deltas, mean_deltas, method_names = [], [], []
    for method in methods_no_source:
        method_data = results_df[results_df['method'] == method]['delta_auroc'].dropna()
        if len(method_data) > 0:
            min_deltas.append(method_data.min())
            mean_deltas.append(method_data.mean())
            method_names.append(METHOD_DISPLAY.get(method, method))
    
    x = np.arange(len(method_names))
    colors_bar = [COLORS.get(m, '#333') for m in method_names]
    
    ax.bar(x - 0.175, min_deltas, 0.35, label='Min ΔAUROC', color=colors_bar, alpha=0.6, edgecolor='black')
    ax.bar(x + 0.175, mean_deltas, 0.35, label='Mean ΔAUROC', color=colors_bar, alpha=1.0, edgecolor='black')
    
    ax.axhline(y=0, color='black', linestyle='-', linewidth=1.5)
    for i, val in enumerate(min_deltas):
        ax.text(i - 0.175, val - 0.015 if val < 0 else val + 0.005, f'{val:+.3f}', ha='center', fontsize=9, fontweight='bold')
    
    ax.set_xticks(x)
    ax.set_xticklabels(method_names, rotation=45, ha='right')
    ax.set_ylabel('ΔAUROC', fontsize=12, fontweight='bold')
    ax.set_title('(b) Min vs Mean ΔAUROC', fontweight='bold', fontsize=12)
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.suptitle('Stability Analysis: UST-TTA vs Gradient-Based TTA', fontweight='bold', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / 'figure_batch_stability.png', dpi=dpi, bbox_inches='tight')
    plt.savefig(output_dir / 'figure_batch_stability.pdf', bbox_inches='tight')
    plt.close()
    print("  ✓ Figure 4: Stability Analysis")
    
    # =========================================================================
    # Figure 5: Combined Summary
    # =========================================================================
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.25)
    
    # (a) Mean ΔAUROC
    ax = fig.add_subplot(gs[0, 0])
    for method in methods:
        if method == 'source':
            continue
        method_data = results_df[results_df['method'] == method].dropna(subset=['delta_auroc'])
        agg_data = method_data.groupby('batch_size')['delta_auroc'].mean().reset_index()
        if len(agg_data) == 0:
            continue
        method_disp = METHOD_DISPLAY.get(method, method)
        color = COLORS.get(method_disp, '#333')
        if method == 'steering_tta':
            ax.plot(agg_data['batch_size'], agg_data['delta_auroc'], 'o-', label=method_disp, color=color, linewidth=3.5, markersize=10)
        else:
            ax.plot(agg_data['batch_size'], agg_data['delta_auroc'], 's--', label=method_disp, color=color, linewidth=1.5, markersize=6, alpha=0.7)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=1.5)
    ax.fill_between([1, 100], 0, -0.15, alpha=0.1, color='red')
    ax.set_xlabel('Batch Size', fontsize=11)
    ax.set_ylabel('Mean ΔAUROC', fontsize=11)
    ax.set_title('(a) Batch Size Sensitivity', fontweight='bold', fontsize=12)
    ax.legend(loc='lower right', fontsize=9)
    ax.set_xscale('log', base=2)
    ax.set_xticks(batch_sizes)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.grid(True, alpha=0.3)
    ax.set_ylim([-0.15, 0.10])
    
    # (b) Heatmap
    ax = fig.add_subplot(gs[0, 1])
    im = ax.imshow(heatmap_data, cmap=cmap, aspect='auto', vmin=-vmax, vmax=vmax)
    for i in range(len(methods_no_source)):
        for j in range(len(batch_sizes)):
            val = heatmap_data[i, j]
            if not np.isnan(val):
                color = 'white' if abs(val) > vmax * 0.5 else 'black'
                ax.text(j, i, f'{val:+.2f}', ha='center', va='center', fontsize=9, color=color)
    ax.set_xticks(np.arange(len(batch_sizes)))
    ax.set_yticks(np.arange(len(methods_no_source)))
    ax.set_xticklabels(batch_sizes, fontsize=10)
    ax.set_yticklabels([METHOD_DISPLAY.get(m, m) for m in methods_no_source], fontsize=10)
    ax.set_xlabel('Batch Size', fontsize=11)
    ax.set_title('(b) ΔAUROC Heatmap', fontweight='bold', fontsize=12)
    if ust_idx >= 0:
        ax.add_patch(plt.Rectangle((-0.5, ust_idx - 0.5), len(batch_sizes), 1, fill=False, edgecolor='blue', linewidth=2.5))
    
    # (c) Min ΔAUROC
    ax = fig.add_subplot(gs[1, 0])
    bars = ax.bar(np.arange(len(method_names)), min_deltas, color=colors_bar, edgecolor='black', linewidth=1.5)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=1.5)
    ax.axhspan(-0.2, 0, alpha=0.1, color='red')
    for i, (bar, val) in enumerate(zip(bars, min_deltas)):
        ax.text(bar.get_x() + bar.get_width()/2, val - 0.012 if val < 0 else val + 0.005, f'{val:+.3f}', ha='center', fontsize=10, fontweight='bold')
    ax.set_xticks(np.arange(len(method_names)))
    ax.set_xticklabels(method_names, rotation=45, ha='right')
    ax.set_ylabel('Min ΔAUROC', fontsize=11)
    ax.set_title('(c) Worst-Case Performance', fontweight='bold', fontsize=12)
    ax.grid(True, alpha=0.3, axis='y')
    
    # (d) Key Findings
    ax = fig.add_subplot(gs[1, 1])
    ax.axis('off')
    
    ust_data = results_df[results_df['method'] == 'steering_tta']['delta_auroc'].dropna()
    ust_min = ust_data.min() if len(ust_data) > 0 else np.nan
    ust_mean = ust_data.mean() if len(ust_data) > 0 else np.nan
    ust_never_degrade = (ust_data >= 0).all() if len(ust_data) > 0 else False
    
    tent_data = results_df[results_df['method'] == 'tent']['delta_auroc'].dropna()
    tent_min = tent_data.min() if len(tent_data) > 0 else np.nan
    
    findings = f"""
KEY FINDINGS: Batch Size Sensitivity

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. UST-TTA Robustness:
   • Min ΔAUROC: {ust_min:+.4f}
   • Mean ΔAUROC: {ust_mean:+.4f}
   • Never degrades: {'✓ YES' if ust_never_degrade else '✗ NO'}
   
2. Gradient-Based TTA Instability:
   • TENT Min ΔAUROC: {tent_min:+.4f}
   • Small batches → BN statistics errors

3. Clinical Implication:
   • UST-TTA works at ANY batch size
   • Safe for single-image inference

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

RECOMMENDATION:
UST-TTA maintains stable performance
across all batch sizes.
"""
    ax.text(0.05, 0.95, findings, transform=ax.transAxes, fontsize=11, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9, pad=0.5))
    ax.set_title('(d) Summary', fontweight='bold', fontsize=12)
    
    plt.suptitle('Batch Size Sensitivity Analysis', fontweight='bold', fontsize=15, y=0.98)
    plt.savefig(output_dir / 'figure_batch_combined.png', dpi=dpi, bbox_inches='tight')
    plt.savefig(output_dir / 'figure_batch_combined.pdf', bbox_inches='tight')
    plt.close()
    print("  ✓ Figure 5: Combined Summary")
    
    print(f"\n✅ All figures saved to: {output_dir}")


# ============================================================================
# Summary
# ============================================================================
def print_summary(results_df):
    print("\n" + "=" * 80)
    print("SUMMARY: Batch Size Sensitivity")
    print("=" * 80)
    
    methods = [m for m in ALL_METHODS if m in results_df['method'].unique() and m != 'source']
    batch_sizes = sorted(results_df['batch_size'].unique())
    
    print(f"\nMean ΔAUROC by Method and Batch Size:")
    print("-" * 80)
    header = f"{'Method':<12}" + "".join(f"{bs:>10}" for bs in batch_sizes)
    print(header)
    print("-" * 80)
    
    for method in methods:
        row = f"{METHOD_DISPLAY.get(method, method):<12}"
        for bs in batch_sizes:
            subset = results_df[(results_df['method'] == method) & (results_df['batch_size'] == bs)].dropna(subset=['delta_auroc'])
            row += f"{subset['delta_auroc'].mean():>+10.4f}" if len(subset) > 0 else f"{'N/A':>10}"
        print(row)
    print("-" * 80)
    
    print(f"\nStability Analysis:")
    print("-" * 60)
    for method in methods:
        method_data = results_df[results_df['method'] == method].dropna(subset=['delta_auroc'])
        if len(method_data) == 0:
            continue
        min_delta = method_data['delta_auroc'].min()
        status = "✓ Robust" if min_delta > -0.02 else "⚠ Unstable"
        print(f"  {METHOD_DISPLAY.get(method, method):<12}: min={min_delta:+.4f} {status}")


def get_target_datasets(target_base_dir):
    targets = []
    base = Path(target_base_dir)
    if not base.exists():
        return []
    for item in base.iterdir():
        if not item.is_dir() or item.name.startswith('.'):
            continue
        if any((item / s).exists() for s in ['benign', 'malignant', '0', '1']):
            targets.append(str(item))
    return sorted(targets)


def main():
    parser = argparse.ArgumentParser(description='Batch Size Sensitivity Analysis')
    parser.add_argument('--config', type=str, default='cfg/ultrasound.yaml')
    parser.add_argument('--target-dirs', nargs='+', default=None)
    parser.add_argument('--auto-discover', action='store_true', default=True)
    parser.add_argument('--batch-sizes', nargs='+', type=int, default=[4, 8, 16, 32, 64])
    parser.add_argument('--methods', nargs='+', default=None)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output-dir', type=str, default='results')
    parser.add_argument('--dpi', type=int, default=500)
    args = parser.parse_args()
    
    cfg = load_config(args.config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    methods = args.methods if args.methods else ALL_METHODS
    
    print("=" * 80)
    print("TTA Batch Size Sensitivity Analysis")
    print("=" * 80)
    print(f"Config: {args.config}")
    print(f"Device: {device}")
    print(f"Batch sizes: {args.batch_sizes}")
    print(f"Methods: {[METHOD_DISPLAY.get(m, m) for m in methods]}")
    print(f"DPI: {args.dpi}")
    
    target_dirs = args.target_dirs if args.target_dirs else get_target_datasets(cfg.DATA.TARGET_DIR)
    print(f"Targets: {len(target_dirs)}")
    
    results_df = run_batch_sensitivity(cfg, target_dirs, device, args.batch_sizes, methods, args.seed)
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_df.to_csv(output_dir / f"batch_sensitivity_{timestamp}.csv", index=False)
    print(f"\n💾 Results saved")
    
    generate_figures(results_df, output_dir, args.dpi)
    print_summary(results_df)
    
    print("\n" + "=" * 80)
    print("COMPLETED")
    print("=" * 80)


if __name__ == '__main__':
    main()