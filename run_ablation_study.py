#!/usr/bin/env python3
"""
UST-TTA Ablation Study (Journal Style)

각 구성 요소의 기여도를 측정하기 위한 ablation 실험
저널 투고용 Figure 자동 생성 (DPI 500+)

Ablation 항목:
1. w/o Cosine Distance: Distance weight = 0
2. w/o Deviation Ratio: OOD weight = 0
3. w/o EMA: EMA momentum = 0
4. w/o Layer Selection: Start from layer1
5. w/o Selective Steering: Apply to all samples

Figures Generated:
- figure_ablation_heatmap.pdf: ΔAUROC heatmap (Dataset × Configuration)
- figure_ablation_contribution.pdf: Component contribution analysis
- figure_ablation_per_dataset.pdf: Per-dataset line plot

Usage:
    python run_ablation.py --config cfg/ultrasound.yaml --target all
"""

import argparse
import os
import sys
import copy
import torch
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from datetime import datetime
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import warnings
warnings.filterwarnings('ignore')

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from utils.config import load_config
from utils.seed import set_seed
from dataset.dataframe import create_test_df
from dataset.data_loader import get_target_loader
from utils.transform import get_test_transform
from models.medical_model import BinaryClassificationModel
from methods.ust import UncertaintySteeringVectorTTA

# ============================================================================
# Figure Configuration (Journal Style)
# ============================================================================
FIGURE_DPI = 500
FIGURE_FORMAT = ['pdf', 'png']

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.titlesize': 12,
    'axes.labelsize': 11,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 9,
    'axes.linewidth': 1.0,
    'savefig.dpi': FIGURE_DPI,
    'savefig.bbox': 'tight',
})

DATASET_DISPLAY = {'ajmc': 'AJMC', 'breast': 'BrEaST', 'bus-bra': 'BUS-BRA', 'gdph': 'GDPH'}

ABLATION_DISPLAY = {
    'Full': 'Full UST-TTA',
    'w/o Distance': 'w/o Cosine Dist.',
    'w/o OOD': 'w/o Dev. Ratio',
    'w/o EMA': 'w/o EMA',
    'w/o LayerSel': 'w/o Layer Sel.',
    'w/o Selective': 'w/o Selective',
}

ABLATION_SHORT = {
    'Full': 'Full',
    'w/o Distance': 'w/o Dist',
    'w/o OOD': 'w/o OOD',
    'w/o EMA': 'w/o EMA',
    'w/o LayerSel': 'w/o Layer',
    'w/o Selective': 'w/o Sel',
}

# Component categories for grouped visualization
COMPONENT_CATEGORIES = {
    'Uncertainty Estimation': ['w/o Distance', 'w/o OOD'],
    'Steering Mechanism': ['w/o EMA', 'w/o LayerSel'],
    'Adaptation Strategy': ['w/o Selective'],
}

CATEGORY_COLORS = {
    'Uncertainty Estimation': '#1f77b4',
    'Steering Mechanism': '#ff7f0e',
    'Adaptation Strategy': '#2ca02c',
}


def get_ablations():
    return {
        'Full': {},
        'w/o Distance': {'DISTANCE_WEIGHT': 0.0, 'OOD_WEIGHT': 1.0},
        'w/o OOD': {'DISTANCE_WEIGHT': 1.0, 'OOD_WEIGHT': 0.0},
        'w/o EMA': {'EMA_MOMENTUM': 0.0},
        'w/o LayerSel': {'START_STAGE': 'layer1'},
        'w/o Selective': {'DOMAIN_SHIFT_THRESHOLD': 0.0},
    }


def load_model(cfg, device):
    model = BinaryClassificationModel(
        model_name=cfg.MODEL.ARCH,
        num_classes=cfg.DATA.NUM_CLASSES,
        pretrained=False,
        checkpoint_path=cfg.MODEL.CHECKPOINT
    ).to(device)
    model.eval()
    return model


def modify_config(cfg, ablation_opts):
    cfg_copy = copy.deepcopy(cfg)
    if not hasattr(cfg_copy, 'UncertaintySteeringVectorTTA'):
        return cfg_copy
    for key, value in ablation_opts.items():
        setattr(cfg_copy.UncertaintySteeringVectorTTA, key, value)
    return cfg_copy


def evaluate_source(model, loader, device):
    all_probs, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            images = batch['image'].to(device)
            probs = torch.sigmoid(model(images)).cpu().numpy().flatten()
            all_probs.extend(probs)
            all_labels.extend(batch['label'].numpy())
    return {'auroc': roc_auc_score(all_labels, all_probs), 'auprc': average_precision_score(all_labels, all_probs)}


def evaluate_ust(cfg, model, loader, device):
    adapter = UncertaintySteeringVectorTTA(cfg, model, cfg.DATA.NUM_CLASSES)
    all_probs, all_labels = [], []
    for batch in loader:
        images = batch['image'].to(device)
        outputs = adapter.forward_and_adapt(images)
        probs = torch.sigmoid(outputs).cpu().numpy().flatten()
        all_probs.extend(probs)
        all_labels.extend(batch['label'].numpy())
    return {'auroc': roc_auc_score(all_labels, all_probs), 'auprc': average_precision_score(all_labels, all_probs)}


def run_ablation_single_target(cfg, target_name, device, seed=42):
    print(f"\n{'='*70}\nTarget: {target_name}\n{'='*70}")
    
    target_path = os.path.join(cfg.DATA.TARGET_DIR, target_name)
    if not os.path.exists(target_path):
        print(f"  Not found: {target_path}")
        return None
    
    target_df = create_test_df(target_path)
    print(f"  Samples: {len(target_df)}")
    test_transform = get_test_transform(image_size=cfg.DATA.IMG_SIZE)
    
    ablations = get_ablations()
    results = {'target': target_name}
    
    # Source baseline
    set_seed(seed)
    loader = get_target_loader(target_df, test_transform, batch_size=cfg.TEST.BATCH_SIZE, num_workers=0, shuffle=True)
    model = load_model(cfg, device)
    source_results = evaluate_source(model, loader, device)
    results['Source'] = source_results['auroc']
    print(f"\n  {'Source (No TTA)':<20} AUROC: {source_results['auroc']:.4f}")
    
    # Ablations
    for name, opts in ablations.items():
        set_seed(seed)
        loader = get_target_loader(target_df, test_transform, batch_size=cfg.TEST.BATCH_SIZE, num_workers=0, shuffle=True)
        model = load_model(cfg, device)
        cfg_mod = modify_config(cfg, opts)
        ust_results = evaluate_ust(cfg_mod, model, loader, device)
        results[name] = ust_results['auroc']
        
        diff_source = ust_results['auroc'] - source_results['auroc']
        diff_full = ust_results['auroc'] - results.get('Full', ust_results['auroc'])
        print(f"  {name:<20} AUROC: {ust_results['auroc']:.4f} (Δ Source: {diff_source:+.4f}, Δ Full: {diff_full:+.4f})")
    
    return results


def compute_contributions(all_results):
    """각 component의 contribution 계산"""
    ablations = get_ablations()
    columns = ['Source', 'Full'] + [k for k in ablations.keys() if k != 'Full']
    
    avg = {col: np.mean([r[col] for r in all_results if col in r]) for col in columns}
    
    contributions = []
    for name in ablations.keys():
        if name == 'Full':
            continue
        contributions.append({
            'component': name,
            'auroc': avg[name],
            'diff_source': avg[name] - avg['Source'],
            'diff_full': avg[name] - avg['Full'],
            'contribution': avg['Full'] - avg[name],
        })
    contributions.sort(key=lambda x: x['contribution'], reverse=True)
    return contributions, avg


def generate_ablation_figures(all_results, output_dir):
    """저널 스타일 Ablation Figure 생성 (3개)"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    ablations = get_ablations()
    ablation_names = ['Full'] + [k for k in ablations.keys() if k != 'Full']
    targets = [r['target'] for r in all_results]
    
    print(f"\n📊 Generating Ablation Figures (DPI={FIGURE_DPI})...")
    
    # =========================================================================
    # Figure 1: Ablation Heatmap (Dataset × Configuration)
    # =========================================================================
    fig, ax = plt.subplots(figsize=(12, 5))
    
    # Build data matrix: ΔAUROC vs Source
    data = np.zeros((len(targets), len(ablation_names)))
    for i, r in enumerate(all_results):
        for j, abl in enumerate(ablation_names):
            data[i, j] = r.get(abl, np.nan) - r['Source']
    
    # Diverging colormap
    colors_cmap = ['#d62728', '#ffcccc', 'white', '#ccffcc', '#2ca02c']
    cmap = LinearSegmentedColormap.from_list('diverging', colors_cmap)
    vmax = np.nanmax(np.abs(data)) * 1.1
    
    im = ax.imshow(data, cmap=cmap, aspect='auto', vmin=-vmax, vmax=vmax)
    
    # Annotations
    for i in range(len(targets)):
        for j in range(len(ablation_names)):
            val = data[i, j]
            if not np.isnan(val):
                color = 'white' if abs(val) > vmax * 0.6 else 'black'
                weight = 'bold' if ablation_names[j] == 'Full' else 'normal'
                ax.text(j, i, f'{val:+.3f}', ha='center', va='center', 
                       fontsize=10, color=color, fontweight=weight)
    
    ax.set_xticks(np.arange(len(ablation_names)))
    ax.set_yticks(np.arange(len(targets)))
    ax.set_xticklabels([ABLATION_SHORT.get(a, a) for a in ablation_names], rotation=45, ha='right')
    ax.set_yticklabels([DATASET_DISPLAY.get(t, t) for t in targets])
    ax.set_xlabel('Configuration')
    ax.set_ylabel('Dataset')
    ax.set_title('Ablation Study: ΔAUROC vs Source Model', fontweight='bold')
    
    # Highlight Full column
    ax.add_patch(plt.Rectangle((-0.5, -0.5), 1, len(targets), 
                               fill=False, edgecolor='blue', linewidth=2.5))
    
    # Average annotation
    avg_vals = data.mean(axis=0)
    for j, avg in enumerate(avg_vals):
        ax.annotate(f'μ={avg:+.3f}', xy=(j, len(targets) - 0.3), 
                   ha='center', fontsize=8, color='gray')
    
    cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label('ΔAUROC', fontsize=11)
    
    plt.tight_layout()
    for fmt in FIGURE_FORMAT:
        plt.savefig(output_dir / f'figure_ablation_heatmap.{fmt}', 
                   dpi=FIGURE_DPI, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  ✓ figure_ablation_heatmap.pdf")
    
    # =========================================================================
    # Figure 2: Component Contribution (Two-panel)
    # =========================================================================
    contributions, avg = compute_contributions(all_results)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # (a) Contribution by component (dot plot)
    ax = axes[0]
    
    names = [c['component'] for c in contributions]
    contribs = [c['contribution'] for c in contributions]
    x = np.arange(len(names))
    
    # Assign colors by category
    colors = []
    for name in names:
        color_assigned = '#333333'
        for cat, components in COMPONENT_CATEGORIES.items():
            if name in components:
                color_assigned = CATEGORY_COLORS[cat]
                break
        colors.append(color_assigned)
    
    # Dots with error indication
    for i, (name, contrib, color) in enumerate(zip(names, contribs, colors)):
        marker = 'D' if contrib > 0 else 'v'
        ax.scatter([i], [contrib], s=200, c=[color], marker=marker,
                  edgecolors='black', linewidths=2, zorder=3)
        
        # Value annotation
        offset = 0.008 if contrib > 0 else -0.012
        va = 'bottom' if contrib > 0 else 'top'
        ax.annotate(f'{contrib:+.4f}', xy=(i, contrib + offset), 
                   ha='center', va=va, fontsize=10, fontweight='bold')
    
    ax.axhline(y=0, color='black', linestyle='-', linewidth=1)
    ax.axhspan(-0.05, 0, alpha=0.05, color='red')
    ax.axhspan(0, 0.05, alpha=0.05, color='green')
    
    ax.set_xticks(x)
    ax.set_xticklabels([ABLATION_SHORT.get(n, n) for n in names], rotation=45, ha='right')
    ax.set_ylabel('Contribution (Full − Ablated)')
    ax.set_title('(a) Component Contribution', fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Legend for categories
    legend_elements = [plt.Line2D([0], [0], marker='o', color='w', 
                                  markerfacecolor=color, markersize=10, label=cat)
                      for cat, color in CATEGORY_COLORS.items()]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=9)
    
    # (b) ΔAUROC vs Source comparison (horizontal lollipop)
    ax = axes[1]
    
    labels = ['Source', 'Full'] + names
    values = [0, avg['Full'] - avg['Source']] + [c['diff_source'] for c in contributions]
    
    y_pos = np.arange(len(labels))
    colors_bar = ['#7f7f7f', '#1f77b4'] + colors
    
    for i, (label, val, color) in enumerate(zip(labels, values, colors_bar)):
        ax.hlines(y=i, xmin=0, xmax=val, color=color, linewidth=2)
        marker = 'o' if i < 2 else ('D' if val > 0 else 'v')
        size = 150 if i < 2 else 100
        ax.scatter([val], [i], s=size, c=[color], marker=marker,
                  edgecolors='black', linewidths=1.5, zorder=3)
        
        offset = 0.005 if val >= 0 else -0.005
        ha = 'left' if val >= 0 else 'right'
        ax.annotate(f'{val:+.3f}', xy=(val + offset, i), 
                   ha=ha, va='center', fontsize=9, fontweight='bold')
    
    ax.axvline(x=0, color='black', linestyle='-', linewidth=1)
    ax.axvspan(-0.1, 0, alpha=0.05, color='red')
    ax.axvspan(0, 0.1, alpha=0.05, color='green')
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(['Source\n(baseline)'] + ['Full\nUST-TTA'] + 
                       [ABLATION_SHORT.get(n, n) for n in names])
    ax.set_xlabel('ΔAUROC vs Source')
    ax.set_title('(b) Performance vs Source Model', fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    ax.invert_yaxis()
    
    plt.suptitle('Ablation Study: Component Analysis', fontweight='bold', y=1.02)
    plt.tight_layout()
    for fmt in FIGURE_FORMAT:
        plt.savefig(output_dir / f'figure_ablation_contribution.{fmt}', 
                   dpi=FIGURE_DPI, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  ✓ figure_ablation_contribution.pdf")
    
    # =========================================================================
    # Figure 3: Per-Dataset Ablation (Line Plot)
    # =========================================================================
    fig, ax = plt.subplots(figsize=(12, 6))
    
    ablation_order = ['Full', 'w/o Distance', 'w/o OOD', 'w/o EMA', 'w/o LayerSel', 'w/o Selective']
    x = np.arange(len(ablation_order))
    
    markers = ['o', 's', '^', 'D']
    colors_dataset = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    
    for i, r in enumerate(all_results):
        target = r['target']
        target_disp = DATASET_DISPLAY.get(target, target)
        
        values = [r.get(abl, np.nan) for abl in ablation_order]
        ax.plot(x, values, marker=markers[i % len(markers)], 
               color=colors_dataset[i % len(colors_dataset)],
               linewidth=2, markersize=8, label=target_disp)
        
        # Source baseline as horizontal dashed line
        ax.axhline(y=r['Source'], color=colors_dataset[i % len(colors_dataset)],
                  linestyle=':', linewidth=1, alpha=0.5)
    
    ax.set_xticks(x)
    ax.set_xticklabels([ABLATION_SHORT.get(a, a) for a in ablation_order], rotation=45, ha='right')
    ax.set_ylabel('AUROC')
    ax.set_title('Per-Dataset Ablation Results', fontweight='bold')
    ax.legend(loc='lower right', fontsize=10, title='Dataset')
    ax.grid(True, alpha=0.3)
    
    # Highlight Full
    ax.axvspan(-0.3, 0.3, alpha=0.1, color='blue')
    
    plt.tight_layout()
    for fmt in FIGURE_FORMAT:
        plt.savefig(output_dir / f'figure_ablation_per_dataset.{fmt}', 
                   dpi=FIGURE_DPI, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  ✓ figure_ablation_per_dataset.pdf")
    
    print(f"\n✅ All ablation figures saved to: {output_dir}")


def print_summary(all_results):
    ablations = get_ablations()
    columns = ['Source', 'Full'] + [k for k in ablations.keys() if k != 'Full']
    
    print(f"\n{'='*100}\nABLATION RESULTS (AUROC)\n{'='*100}")
    print(f"{'Dataset':<12}" + "".join(f"{c:>14}" for c in columns))
    print("-"*100)
    for r in all_results:
        print(f"{r['target']:<12}" + "".join(f"{r.get(c, 0):>14.4f}" for c in columns))
    print("-"*100)
    print(f"{'Average':<12}" + "".join(f"{np.mean([r.get(c, 0) for r in all_results]):>14.4f}" for c in columns))
    
    contributions, avg = compute_contributions(all_results)
    print(f"\n{'='*80}\nCONTRIBUTION ANALYSIS\n{'='*80}")
    print(f"{'Component':<25} {'AUROC':>10} {'Δ Source':>10} {'Δ Full':>10} {'Contrib':>10}")
    print("-"*80)
    for c in contributions:
        print(f"{c['component']:<25} {c['auroc']:>10.4f} {c['diff_source']:>+10.4f} {c['diff_full']:>+10.4f} {c['contribution']:>10.4f}")


def save_results(all_results, output_dir, config_path):
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    config_name = os.path.basename(config_path).replace('.yaml', '')
    
    ablations = get_ablations()
    columns = ['target', 'Source', 'Full'] + [k for k in ablations.keys() if k != 'Full']
    df = pd.DataFrame(all_results)[[c for c in columns if c in pd.DataFrame(all_results).columns]]
    
    avg_row = {'target': 'Average'}
    for c in columns[1:]:
        if c in df.columns:
            avg_row[c] = df[c].mean()
    df = pd.concat([df, pd.DataFrame([avg_row])], ignore_index=True)
    
    df.to_csv(os.path.join(output_dir, f'ablation_{config_name}_{timestamp}.csv'), index=False, float_format='%.4f')
    print(f"\nResults saved: {output_dir}/ablation_{config_name}_{timestamp}.csv")


def main():
    parser = argparse.ArgumentParser(description='UST-TTA Ablation Study')
    parser.add_argument('--config', type=str, default='cfg/ultrasound.yaml')
    parser.add_argument('--target', type=str, default='all')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output_dir', type=str, default='./results')
    parser.add_argument('--save-figures', action='store_true', default=True)
    args = parser.parse_args()
    
    cfg = load_config(args.config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"{'='*70}\nUST-TTA ABLATION STUDY\n{'='*70}")
    print(f"Config: {args.config}")
    print(f"Figure DPI: {FIGURE_DPI}")
    
    targets = ['ajmc', 'breast', 'bus-bra', 'gdph'] if args.target == 'all' else [args.target]
    
    all_results = []
    for target in targets:
        result = run_ablation_single_target(cfg, target, device, args.seed)
        if result:
            all_results.append(result)
        torch.cuda.empty_cache()
    
    if all_results:
        print_summary(all_results)
        save_results(all_results, args.output_dir, args.config)
        if args.save_figures:
            generate_ablation_figures(all_results, args.output_dir)


if __name__ == '__main__':
    main()