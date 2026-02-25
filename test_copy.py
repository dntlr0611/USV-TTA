# test_full_experiment.py
# 통합 실험 스크립트: 기본 실험 + Threshold Ablation + Bootstrap CI
# 
# 실행:
#   python test_full_experiment.py --auto-discover
#   python test_full_experiment.py --auto-discover --skip-ablation  # ablation 제외
#   python test_full_experiment.py --auto-discover --skip-bootstrap  # bootstrap 제외

import argparse
import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
import sys
import logging
from copy import deepcopy
import gc
from datetime import datetime
import json
import time
import warnings
warnings.filterwarnings('ignore')

import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score, average_precision_score
from scipy import stats

# ============================================================================
# 로깅 설정
# ============================================================================
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
console_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
console_handler.setFormatter(console_formatter)
logger.addHandler(console_handler)


def setup_file_logging(output_dir: str, timestamp: str) -> Path:
    log_dir = Path(output_dir) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"experiment_{timestamp}.log"
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(file_handler)
    return log_file


# Project imports
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '.'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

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

ALL_METHODS = ['tent', 'cotta', 'sar', 'eata', 'steering_tta', 'dltta']

# ============================================================================
# Figure 설정
# ============================================================================
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 11
plt.rcParams['figure.dpi'] = 150

METHOD_DISPLAY = {
    'source': 'Source', 'tent': 'TENT', 'cotta': 'CoTTA',
    'sar': 'SAR', 'eata': 'EATA', 'dltta': 'DLTTA', 'steering_tta': 'UST-TTA'
}

DATASET_DISPLAY = {
    'ajmc': 'AJMC', 'breast': 'BrEaST', 'bus-bra': 'BUS-BRA', 'gdph': 'GDPH'
}

COLORS = {
    'Source': '#7f7f7f', 'TENT': '#d62728', 'CoTTA': '#ff7f0e',
    'SAR': '#2ca02c', 'EATA': '#9467bd', 'DLTTA': '#8c564b',
    'UST-TTA': '#1f77b4', 'benign': '#2ecc71', 'malignant': '#e74c3c',
}


# ============================================================================
# Metrics
# ============================================================================
def calculate_ece(y_true, y_prob, n_bins=10):
    y_true, y_prob = np.array(y_true), np.array(y_prob)
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        in_bin = (y_prob >= bin_boundaries[i]) & (y_prob < bin_boundaries[i+1])
        if in_bin.sum() > 0:
            ece += (in_bin.sum() / len(y_true)) * abs(y_true[in_bin].mean() - y_prob[in_bin].mean())
    return ece


def calculate_metrics(y_true, y_prob):
    y_pred = (np.array(y_prob) > 0.5).astype(int)
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
    }
    try:
        metrics['auroc'] = roc_auc_score(y_true, y_prob)
    except:
        metrics['auroc'] = float('nan')
    try:
        metrics['auprc'] = average_precision_score(y_true, y_prob)
    except:
        metrics['auprc'] = float('nan')
    metrics['ece'] = calculate_ece(y_true, y_prob)
    return metrics


# ============================================================================
# Bootstrap Functions
# ============================================================================
def bootstrap_metric(y_true, y_prob, metric_fn, n_bootstrap=1000, ci=0.95, seed=42):
    np.random.seed(seed)
    y_true, y_prob = np.array(y_true), np.array(y_prob)
    n = len(y_true)
    scores = []
    for _ in range(n_bootstrap):
        idx = np.random.choice(n, size=n, replace=True)
        if len(np.unique(y_true[idx])) < 2:
            continue
        try:
            scores.append(metric_fn(y_true[idx], y_prob[idx]))
        except:
            continue
    scores = np.array(scores)
    alpha = 1 - ci
    return {
        'mean': np.mean(scores),
        'std': np.std(scores),
        'ci_lower': np.percentile(scores, alpha/2 * 100),
        'ci_upper': np.percentile(scores, (1 - alpha/2) * 100),
    }


def paired_bootstrap_test(y_true, y_prob_a, y_prob_b, metric_fn, n_bootstrap=1000, seed=42):
    np.random.seed(seed)
    y_true = np.array(y_true)
    y_prob_a, y_prob_b = np.array(y_prob_a), np.array(y_prob_b)
    n = len(y_true)
    diffs = []
    for _ in range(n_bootstrap):
        idx = np.random.choice(n, size=n, replace=True)
        if len(np.unique(y_true[idx])) < 2:
            continue
        try:
            diffs.append(metric_fn(y_true[idx], y_prob_b[idx]) - metric_fn(y_true[idx], y_prob_a[idx]))
        except:
            continue
    diffs = np.array(diffs)
    p_value = 2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0))
    return {
        'diff_mean': np.mean(diffs),
        'ci_lower': np.percentile(diffs, 2.5),
        'ci_upper': np.percentile(diffs, 97.5),
        'p_value': p_value,
        'significant': p_value < 0.05
    }


# ============================================================================
# Batch-wise Tracker
# ============================================================================
class BatchWiseTracker:
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.cumulative_probs = []
        self.cumulative_labels = []
        self.batch_aurocs = []
        self.batch_times = []
        self.batch_uncertainties = []
        self.batch_steering_rates = []
    
    def add_batch(self, probs, labels, elapsed_time, metadata=None):
        self.cumulative_probs.extend(probs)
        self.cumulative_labels.extend(labels)
        self.batch_times.append(elapsed_time)
        
        if len(self.cumulative_labels) >= 20 and len(np.unique(self.cumulative_labels)) >= 2:
            try:
                self.batch_aurocs.append(roc_auc_score(self.cumulative_labels, self.cumulative_probs))
            except:
                self.batch_aurocs.append(np.nan)
        
        if metadata:
            self.batch_uncertainties.append(metadata.get('avg_uncertainty', np.nan))
            self.batch_steering_rates.append(1.0 if metadata.get('steering_applied', False) else 0.0)
    
    def get_summary(self):
        return {
            'total_samples': len(self.cumulative_labels),
            'total_batches': len(self.batch_times),
            'avg_batch_time_ms': np.mean(self.batch_times) * 1000 if self.batch_times else 0,
            'total_time_s': sum(self.batch_times),
            'final_auroc': self.batch_aurocs[-1] if self.batch_aurocs else np.nan,
            'steering_rate': np.mean(self.batch_steering_rates) if self.batch_steering_rates else np.nan,
            'avg_uncertainty': np.nanmean(self.batch_uncertainties) if self.batch_uncertainties else np.nan,
        }


# ============================================================================
# TTA Evaluator
# ============================================================================
class TTAEvaluator:
    def __init__(self, cfg, device):
        self.cfg = cfg
        self.device = device
    
    def load_model(self):
        model = BinaryClassificationModel(
            model_name=self.cfg.MODEL.ARCH,
            num_classes=self.cfg.DATA.NUM_CLASSES,
            pretrained=False,
            checkpoint_path=self.cfg.MODEL.CHECKPOINT
        ).to(self.device)
        model.eval()
        return model
    
    def evaluate_source(self, model, test_loader, tracker=None):
        model.eval()
        all_probs, all_labels = [], []
        
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Source", leave=False):
                images = batch['image'].to(self.device)
                labels = batch['label'].to(self.device)
                
                torch.cuda.synchronize() if torch.cuda.is_available() else None
                start = time.perf_counter()
                outputs = model(images)
                torch.cuda.synchronize() if torch.cuda.is_available() else None
                elapsed = time.perf_counter() - start
                
                probs = torch.sigmoid(outputs).squeeze(-1)
                batch_probs = probs.cpu().numpy().flatten().tolist()
                batch_labels = labels.cpu().numpy().flatten().tolist()
                
                all_probs.extend(batch_probs)
                all_labels.extend(batch_labels)
                
                if tracker:
                    tracker.add_batch(batch_probs, batch_labels, elapsed)
        
        return all_probs, all_labels
    
    def evaluate_method(self, method_name, model, test_loader, tracker=None, threshold=None):
        """TTA 메서드 평가. threshold는 steering_tta 전용."""
        tta = self._create_tta(method_name, model, threshold)
        all_probs, all_labels = [], []
        
        for batch in tqdm(test_loader, desc=method_name.upper(), leave=False):
            images = batch['image'].to(self.device)
            labels = batch['label'].to(self.device)
            
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            start = time.perf_counter()
            
            metadata = None
            try:
                if method_name == 'steering_tta':
                    outputs, metadata = tta.adapt_batch(images)
                elif method_name == 'cotta':
                    outputs = tta.forward_and_adapt([images])
                    if outputs.size(0) > images.size(0):
                        outputs = outputs[-images.size(0):]
                elif method_name in ['eata', 'dltta']:
                    outputs = tta.forward_and_adapt(images)
                else:
                    outputs = tta.forward_and_adapt([images])
            except Exception as e:
                with torch.no_grad():
                    outputs = model(images)
            
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            elapsed = time.perf_counter() - start
            
            with torch.no_grad():
                probs = torch.sigmoid(outputs).squeeze(-1)
                if probs.dim() == 0:
                    probs = probs.unsqueeze(0)
                batch_probs = probs.cpu().numpy().flatten().tolist()
                batch_labels = labels.cpu().numpy().flatten().tolist()
                
                all_probs.extend(batch_probs)
                all_labels.extend(batch_labels)
                
                if tracker:
                    tracker.add_batch(batch_probs, batch_labels, elapsed, metadata)
        
        return all_probs, all_labels
    
    def _create_tta(self, method_name, model, threshold=None):
        if method_name == 'steering_tta' and threshold is not None:
            # Threshold override
            if not hasattr(self.cfg, 'UncertaintySteeringVectorTTA'):
                from types import SimpleNamespace
                self.cfg.UncertaintySteeringVectorTTA = SimpleNamespace()
            self.cfg.UncertaintySteeringVectorTTA.DOMAIN_SHIFT_THRESHOLD = threshold
        
        methods = {
            'tent': lambda: TENT(self.cfg, model, self.cfg.DATA.NUM_CLASSES),
            'cotta': lambda: COTTA(self.cfg, model, self.cfg.DATA.NUM_CLASSES),
            'sar': lambda: SAR(self.cfg, model, self.cfg.DATA.NUM_CLASSES),
            'eata': lambda: EATA(self.cfg, model, self.cfg.DATA.NUM_CLASSES),
            'steering_tta': lambda: UncertaintySteeringVectorTTA(self.cfg, model, self.cfg.DATA.NUM_CLASSES),
        }
        if DLTTA_AVAILABLE:
            methods['dltta'] = lambda: DLTTA(self.cfg, model, self.cfg.DATA.NUM_CLASSES)
        return methods[method_name]()


# ============================================================================
# Figure Generator (확장)
# ============================================================================
class FigureGenerator:
    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.figures_dir = output_dir / "figures"
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        self.predictions = {}
        self.trackers = {}
        self.results_df = None
        self.ablation_df = None
        self.bootstrap_df = None
    
    def add_predictions(self, target, method, y_true, y_prob):
        self.predictions[(target.lower(), method.lower())] = {
            'y_true': np.array(y_true).flatten(),
            'y_prob': np.array(y_prob).flatten()
        }
    
    def add_tracker(self, target, method, tracker):
        self.trackers[(target.lower(), method.lower())] = tracker
    
    def set_results_df(self, df):
        self.results_df = df.copy()
        self.results_df['method_display'] = self.results_df['method'].map(METHOD_DISPLAY)
        self.results_df['dataset_display'] = self.results_df['target'].map(DATASET_DISPLAY)
    
    def set_ablation_df(self, df):
        self.ablation_df = df.copy()
    
    def set_bootstrap_df(self, df):
        self.bootstrap_df = df.copy()
    
    def save_predictions(self):
        """Predictions JSON 저장"""
        pred_dir = self.output_dir / "predictions"
        pred_dir.mkdir(exist_ok=True)
        
        combined = {}
        for (target, method), data in self.predictions.items():
            if target not in combined:
                combined[target] = {}
            combined[target][method] = {
                'y_true': [float(x) for x in data['y_true']],
                'y_prob': [float(x) for x in data['y_prob']]
            }
        
        with open(self.output_dir / "all_predictions.json", 'w') as f:
            json.dump(combined, f, indent=2)
        logger.info(f"Predictions saved: {self.output_dir / 'all_predictions.json'}")
    
    def generate_all(self):
        logger.info("\n📊 Generating Figures...")
        
        if self.results_df is not None:
            self._figure_auroc()
            self._figure_ece_all()
        
        self._figure_inference_time()
        
        targets = set(t for t, m in self.trackers.keys())
        for target in targets:
            self._figure_batch_auroc(target)
            self._figure_uncertainty_history(target)
            self._figure_prediction_dist(target)
            self._figure_calibration(target)
        
        if self.ablation_df is not None:
            self._figure_ablation()
        
        if self.bootstrap_df is not None:
            self._figure_bootstrap_ci()
        
        self._generate_latex_tables()
        self._save_summary_json()
        
        logger.info(f"✓ Figures saved: {self.figures_dir}")
    
    def _figure_auroc(self):
        df = self.results_df[self.results_df['method'] != 'source']
        pivot = self.results_df.pivot(index='dataset_display', columns='method_display', values='auroc')
        
        dataset_order = ['AJMC', 'BrEaST', 'BUS-BRA', 'GDPH']
        method_order = ['Source', 'TENT', 'CoTTA', 'SAR', 'EATA', 'DLTTA', 'UST-TTA']
        
        datasets = [d for d in dataset_order if d in pivot.index]
        methods = [m for m in method_order if m in pivot.columns]
        pivot = pivot.loc[datasets, methods]
        
        fig, ax = plt.subplots(figsize=(14, 6))
        x = np.arange(len(datasets))
        width = 0.11
        
        for i, method in enumerate(methods):
            offset = (i - len(methods)/2 + 0.5) * width
            bars = ax.bar(x + offset, pivot[method].values, width, label=method,
                         color=COLORS.get(method, '#333'), edgecolor='black', linewidth=0.5)
            if method == 'UST-TTA':
                for bar in bars:
                    bar.set_linewidth(2)
        
        for i, ds in enumerate(datasets):
            ax.hlines(pivot.loc[ds, 'Source'], i-0.4, i+0.4, colors='gray', linestyles='--', linewidth=1.5, alpha=0.7)
        
        ax.set_xlabel('Dataset')
        ax.set_ylabel('AUROC')
        ax.set_title('AUROC Comparison Across Target Datasets', fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(datasets)
        ax.legend(loc='upper right', ncol=4, fontsize=9)
        ax.set_ylim([0.5, 0.95])
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(self.figures_dir / 'figure_auroc.png', dpi=300, bbox_inches='tight')
        plt.savefig(self.figures_dir / 'figure_auroc.pdf', bbox_inches='tight')
        plt.close()
        logger.info("  ✓ Figure: AUROC")
    
    def _figure_ece_all(self):
        pivot = self.results_df.pivot(index='dataset_display', columns='method_display', values='ece')
        
        dataset_order = ['AJMC', 'BrEaST', 'BUS-BRA', 'GDPH']
        method_order = ['Source', 'TENT', 'CoTTA', 'SAR', 'EATA', 'DLTTA', 'UST-TTA']
        
        datasets = [d for d in dataset_order if d in pivot.index]
        methods = [m for m in method_order if m in pivot.columns]
        pivot = pivot.loc[datasets, methods]
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.flatten()
        
        for idx, ds in enumerate(datasets):
            if idx >= len(axes):
                break
            ax = axes[idx]
            values = pivot.loc[ds].values
            colors = [COLORS.get(m, '#333') for m in methods]
            
            bars = ax.bar(methods, values, color=colors, edgecolor='black')
            best_idx = np.argmin(values)
            bars[best_idx].set_edgecolor('green')
            bars[best_idx].set_linewidth(3)
            
            for bar, val in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                       f'{val:.3f}', ha='center', fontsize=9, fontweight='bold')
            
            ax.set_ylabel('ECE ↓')
            ax.set_title(ds, fontweight='bold')
            ax.set_ylim([0, max(values) * 1.2])
            ax.tick_params(axis='x', rotation=45)
            ax.grid(True, alpha=0.3, axis='y')
        
        plt.suptitle('Expected Calibration Error (ECE) Comparison', fontweight='bold')
        plt.tight_layout()
        plt.savefig(self.figures_dir / 'figure_ece_all.png', dpi=300, bbox_inches='tight')
        plt.savefig(self.figures_dir / 'figure_ece_all.pdf', bbox_inches='tight')
        plt.close()
        logger.info("  ✓ Figure: ECE")
    
    def _figure_inference_time(self):
        time_data = {}
        for (target, method), tracker in self.trackers.items():
            if method not in time_data:
                time_data[method] = {}
            time_data[method][target] = tracker.get_summary()['avg_batch_time_ms']
        
        if not time_data:
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # (a) Bar chart
        ax = axes[0]
        methods = list(time_data.keys())
        method_displays = [METHOD_DISPLAY.get(m, m) for m in methods]
        avg_times = [np.mean(list(time_data[m].values())) for m in methods]
        
        colors = [COLORS.get(METHOD_DISPLAY.get(m, m), '#333') for m in methods]
        bars = ax.bar(method_displays, avg_times, color=colors, edgecolor='black', linewidth=1.5)
        
        for i, m in enumerate(methods):
            if m == 'steering_tta':
                bars[i].set_edgecolor('green')
                bars[i].set_linewidth(3)
        
        for bar, val in zip(bars, avg_times):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                   f'{val:.1f}', ha='center', fontsize=10, fontweight='bold')
        
        ax.set_ylabel('Average Inference Time (ms/batch)')
        ax.set_title('(a) Inference Time Comparison', fontweight='bold')
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, alpha=0.3, axis='y')
        
        # (b) Computational cost breakdown
        ax = axes[1]
        method_info = {
            'Source': {'forward': 1, 'backward': 0},
            'TENT': {'forward': 1, 'backward': 1},
            'CoTTA': {'forward': 2, 'backward': 1},
            'SAR': {'forward': 1, 'backward': 1},
            'EATA': {'forward': 1, 'backward': 1},
            'UST-TTA': {'forward': 2, 'backward': 0},
        }
        
        y_pos = np.arange(len(method_info))
        method_names = list(method_info.keys())
        forwards = [method_info[m]['forward'] for m in method_names]
        backwards = [method_info[m]['backward'] for m in method_names]
        
        bar_colors = [COLORS.get(m, '#333') for m in method_names]
        
        ax.barh(y_pos, forwards, height=0.4, label='Forward Pass', color=bar_colors, alpha=0.8, edgecolor='black')
        ax.barh(y_pos + 0.4, backwards, height=0.4, label='Backward Pass', color=bar_colors, alpha=0.4, hatch='///', edgecolor='black')
        
        ax.set_yticks(y_pos + 0.2)
        ax.set_yticklabels(method_names)
        ax.set_xlabel('Number of Passes')
        ax.set_title('(b) Computational Cost Breakdown', fontweight='bold')
        ax.legend(loc='lower right')
        ax.set_xlim([0, 3])
        ax.grid(True, alpha=0.3, axis='x')
        
        ax.axhspan(y_pos[-1] - 0.1, y_pos[-1] + 0.6, alpha=0.2, color='blue')
        ax.annotate('No Backprop!', xy=(2.5, y_pos[-1] + 0.2), fontsize=11, color='blue', fontweight='bold',
                   bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
        
        plt.suptitle('Inference Time Analysis', fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(self.figures_dir / 'figure_inference_time.png', dpi=300, bbox_inches='tight')
        plt.savefig(self.figures_dir / 'figure_inference_time.pdf', bbox_inches='tight')
        plt.close()
        logger.info("  ✓ Figure: Inference Time")
    
    def _figure_batch_auroc(self, target):
        methods_to_plot = ['source', 'tent', 'cotta', 'steering_tta']
        available = [m for m in methods_to_plot if (target.lower(), m) in self.trackers]
        
        if len(available) < 2:
            return
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        for method in available:
            tracker = self.trackers[(target.lower(), method)]
            aurocs = tracker.batch_aurocs
            if not aurocs:
                continue
            
            method_display = METHOD_DISPLAY.get(method, method)
            color = COLORS.get(method_display, '#333')
            lw = 3 if method == 'steering_tta' else 2
            ls = '-' if method in ['source', 'steering_tta'] else '--'
            
            ax.plot(range(len(aurocs)), aurocs, label=method_display, color=color, linewidth=lw, linestyle=ls)
            ax.scatter([len(aurocs)-1], [aurocs[-1]], color=color, s=80, zorder=5)
            ax.annotate(f'{aurocs[-1]:.3f}', xy=(len(aurocs)-1, aurocs[-1]),
                       xytext=(5, 0), textcoords='offset points', fontsize=10, fontweight='bold', color=color)
        
        # TENT collapse shading
        if 'tent' in available and 'source' in available:
            tent_aurocs = self.trackers[(target.lower(), 'tent')].batch_aurocs
            source_aurocs = self.trackers[(target.lower(), 'source')].batch_aurocs
            if tent_aurocs and source_aurocs and tent_aurocs[-1] < source_aurocs[-1] - 0.03:
                ax.fill_between(range(len(tent_aurocs)), tent_aurocs,
                               [source_aurocs[-1]] * len(tent_aurocs),
                               alpha=0.2, color='red', label='TENT Degradation')
        
        ax.axhline(y=0.5, color='gray', linestyle=':', linewidth=1, alpha=0.5, label='Random')
        ax.set_xlabel('Batch Index')
        ax.set_ylabel('Cumulative AUROC')
        ax.set_title(f'Batch-wise Cumulative AUROC on {DATASET_DISPLAY.get(target.lower(), target)}', fontweight='bold')
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0.4, 1.0])
        
        plt.tight_layout()
        plt.savefig(self.figures_dir / f'figure_batch_auroc_{target.lower()}.png', dpi=300, bbox_inches='tight')
        plt.savefig(self.figures_dir / f'figure_batch_auroc_{target.lower()}.pdf', bbox_inches='tight')
        plt.close()
        logger.info(f"  ✓ Figure: Batch-wise AUROC ({target})")
    
    def _figure_uncertainty_history(self, target):
        key = (target.lower(), 'steering_tta')
        if key not in self.trackers:
            return
        
        tracker = self.trackers[key]
        if not tracker.batch_uncertainties:
            return
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        # (a) Uncertainty
        ax = axes[0]
        uncertainties = tracker.batch_uncertainties
        ax.plot(range(len(uncertainties)), uncertainties, color=COLORS['UST-TTA'], linewidth=2)
        ax.fill_between(range(len(uncertainties)), uncertainties, alpha=0.3, color=COLORS['UST-TTA'])
        ax.axhline(y=np.nanmean(uncertainties), color='red', linestyle='--', label=f'Mean: {np.nanmean(uncertainties):.3f}')
        ax.set_xlabel('Batch Index')
        ax.set_ylabel('Average Uncertainty')
        ax.set_title('(a) Uncertainty Over Batches', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # (b) Steering Rate
        ax = axes[1]
        steering_rates = tracker.batch_steering_rates
        if steering_rates:
            cumulative_rate = np.cumsum(steering_rates) / (np.arange(len(steering_rates)) + 1)
            ax.plot(range(len(steering_rates)), cumulative_rate, color=COLORS['UST-TTA'], linewidth=2)
            ax.fill_between(range(len(steering_rates)), cumulative_rate, alpha=0.3, color=COLORS['UST-TTA'])
            ax.axhline(y=np.mean(steering_rates), color='red', linestyle='--', label=f'Overall: {np.mean(steering_rates)*100:.1f}%')
            ax.set_xlabel('Batch Index')
            ax.set_ylabel('Cumulative Steering Rate')
            ax.set_title('(b) Steering Application Rate', fontweight='bold')
            ax.set_ylim([0, 1.05])
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # (c) AUROC progression
        ax = axes[2]
        aurocs = tracker.batch_aurocs
        if aurocs:
            ax.plot(range(len(aurocs)), aurocs, color=COLORS['UST-TTA'], linewidth=2)
            ax.fill_between(range(len(aurocs)), aurocs, alpha=0.3, color=COLORS['UST-TTA'])
            ax.set_xlabel('Batch Index')
            ax.set_ylabel('Cumulative AUROC')
            ax.set_title('(c) AUROC Progression', fontweight='bold')
            ax.grid(True, alpha=0.3)
        
        plt.suptitle(f'UST-TTA Adaptation Dynamics on {DATASET_DISPLAY.get(target.lower(), target)}', fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(self.figures_dir / f'figure_uncertainty_{target.lower()}.png', dpi=300, bbox_inches='tight')
        plt.savefig(self.figures_dir / f'figure_uncertainty_{target.lower()}.pdf', bbox_inches='tight')
        plt.close()
        logger.info(f"  ✓ Figure: Uncertainty ({target})")
    
    def _figure_prediction_dist(self, target):
        methods_to_plot = ['source', 'tent', 'cotta', 'steering_tta']
        available = [m for m in methods_to_plot if (target.lower(), m) in self.predictions]
        if len(available) < 2:
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()
        source_auroc = None
        
        for idx, method in enumerate(methods_to_plot):
            ax = axes[idx]
            key = (target.lower(), method)
            
            if key not in self.predictions:
                ax.set_visible(False)
                continue
            
            probs = self.predictions[key]['y_prob']
            labels = self.predictions[key]['y_true']
            
            bins = np.linspace(0, 1, 50)
            ax.hist(probs[labels == 0], bins=bins, alpha=0.7, label=f'Benign (n={(labels==0).sum()})',
                   color=COLORS['benign'], density=True)
            ax.hist(probs[labels == 1], bins=bins, alpha=0.7, label=f'Malignant (n={(labels==1).sum()})',
                   color=COLORS['malignant'], density=True)
            
            auroc = roc_auc_score(labels, probs)
            method_display = METHOD_DISPLAY.get(method, method)
            
            if method == 'source':
                source_auroc = auroc
                title = f'{method_display}\nAUROC: {auroc:.3f}'
            else:
                delta = auroc - source_auroc if source_auroc else 0
                title = f'{method_display}\nAUROC: {auroc:.3f} ({delta:+.3f})'
            
            if method == 'steering_tta':
                ax.set_facecolor('#f0f8ff')
            
            ax.set_title(title, fontweight='bold')
            ax.set_xlabel('Predicted Probability')
            ax.set_ylabel('Density')
            ax.legend(loc='upper center', fontsize=9)
            ax.set_xlim([0, 1])
            ax.grid(True, alpha=0.3)
        
        plt.suptitle(f'Prediction Distribution on {DATASET_DISPLAY.get(target.lower(), target)}', fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(self.figures_dir / f'figure_prediction_{target.lower()}.png', dpi=300, bbox_inches='tight')
        plt.savefig(self.figures_dir / f'figure_prediction_{target.lower()}.pdf', bbox_inches='tight')
        plt.close()
        logger.info(f"  ✓ Figure: Prediction Distribution ({target})")
    
    def _figure_calibration(self, target):
        methods_to_plot = ['source', 'tent', 'cotta', 'steering_tta']
        available = [m for m in methods_to_plot if (target.lower(), m) in self.predictions]
        if len(available) < 2:
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        ax = axes[0]
        ax.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Perfect')
        
        ece_values = {}
        for method in available:
            probs = self.predictions[(target.lower(), method)]['y_prob']
            labels = self.predictions[(target.lower(), method)]['y_true']
            method_display = METHOD_DISPLAY.get(method, method)
            
            prob_true, prob_pred = calibration_curve(labels, probs, n_bins=10, strategy='uniform')
            ece = calculate_ece(labels, probs)
            ece_values[method_display] = ece
            
            marker = 'o' if method == 'steering_tta' else 's'
            lw = 3 if method == 'steering_tta' else 2
            ax.plot(prob_pred, prob_true, f'{marker}-', color=COLORS.get(method_display, '#333'),
                   linewidth=lw, markersize=7, label=f'{method_display} (ECE={ece:.3f})')
        
        ax.set_xlabel('Mean Predicted Probability')
        ax.set_ylabel('Fraction of Positives')
        ax.set_title('(a) Reliability Diagram', fontweight='bold')
        ax.legend(loc='lower right', fontsize=9)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        
        ax = axes[1]
        methods_list = list(ece_values.keys())
        eces = list(ece_values.values())
        colors = [COLORS.get(m, '#333') for m in methods_list]
        
        bars = ax.bar(methods_list, eces, color=colors, edgecolor='black', linewidth=1.5)
        if 'UST-TTA' in methods_list:
            idx = methods_list.index('UST-TTA')
            bars[idx].set_edgecolor('green')
            bars[idx].set_linewidth(3)
        
        for bar, ece in zip(bars, eces):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.008,
                   f'{ece:.3f}', ha='center', fontsize=11, fontweight='bold')
        
        ax.set_ylabel('ECE ↓')
        ax.set_title('(b) Calibration Error', fontweight='bold')
        ax.set_ylim([0, max(eces) * 1.25])
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.suptitle(f'Calibration Analysis ({DATASET_DISPLAY.get(target.lower(), target)})', fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(self.figures_dir / f'figure_calibration_{target.lower()}.png', dpi=300, bbox_inches='tight')
        plt.savefig(self.figures_dir / f'figure_calibration_{target.lower()}.pdf', bbox_inches='tight')
        plt.close()
        logger.info(f"  ✓ Figure: Calibration ({target})")
    
    def _figure_ablation(self):
        if self.ablation_df is None or len(self.ablation_df) == 0:
            return
        
        df = self.ablation_df
        targets = df['target'].unique()
        thresholds = sorted([t for t in df['threshold'].unique() if t != 'source'])
        
        if len(thresholds) < 2:
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        colors = plt.cm.tab10(np.linspace(0, 1, len(targets)))
        
        # (a) AUROC vs Threshold
        ax = axes[0, 0]
        for i, target in enumerate(targets):
            target_df = df[(df['target'] == target) & (df['threshold'] != 'source')]
            source_auroc = df[(df['target'] == target) & (df['threshold'] == 'source')]['auroc'].values
            if len(source_auroc) > 0:
                ax.axhline(y=source_auroc[0], color=colors[i], linestyle='--', alpha=0.5)
            if len(target_df) > 0:
                ax.plot(target_df['threshold'], target_df['auroc'], 'o-', color=colors[i], label=target, linewidth=2, markersize=8)
        
        ax.set_xlabel('Threshold (τ)')
        ax.set_ylabel('AUROC')
        ax.set_title('(a) AUROC vs Threshold', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # (b) Steering Rate vs Threshold
        ax = axes[0, 1]
        for i, target in enumerate(targets):
            target_df = df[(df['target'] == target) & (df['threshold'] != 'source')]
            if len(target_df) > 0 and 'steering_rate' in target_df.columns:
                ax.plot(target_df['threshold'], target_df['steering_rate'] * 100, 'o-', color=colors[i], label=target, linewidth=2, markersize=8)
        
        ax.set_xlabel('Threshold (τ)')
        ax.set_ylabel('Steering Rate (%)')
        ax.set_title('(b) Steering Rate vs Threshold', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 105])
        
        # (c) ECE vs Threshold
        ax = axes[1, 0]
        for i, target in enumerate(targets):
            target_df = df[(df['target'] == target) & (df['threshold'] != 'source')]
            source_ece = df[(df['target'] == target) & (df['threshold'] == 'source')]['ece'].values
            if len(source_ece) > 0:
                ax.axhline(y=source_ece[0], color=colors[i], linestyle='--', alpha=0.5)
            if len(target_df) > 0:
                ax.plot(target_df['threshold'], target_df['ece'], 'o-', color=colors[i], label=target, linewidth=2, markersize=8)
        
        ax.set_xlabel('Threshold (τ)')
        ax.set_ylabel('ECE ↓')
        ax.set_title('(c) ECE vs Threshold', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # (d) Trade-off
        ax = axes[1, 1]
        for i, target in enumerate(targets):
            target_df = df[(df['target'] == target) & (df['threshold'] != 'source')]
            if len(target_df) > 0 and 'steering_rate' in target_df.columns:
                ax.scatter(target_df['steering_rate'] * 100, target_df['auroc'], c=[colors[i]] * len(target_df), s=100, label=target)
                for _, row in target_df.iterrows():
                    ax.annotate(f"{row['threshold']:.1f}", (row['steering_rate'] * 100, row['auroc']),
                               textcoords="offset points", xytext=(5, 5), fontsize=8)
        
        ax.set_xlabel('Steering Rate (%)')
        ax.set_ylabel('AUROC')
        ax.set_title('(d) AUROC vs Steering Rate Trade-off', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.suptitle('Threshold Ablation Study', fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(self.figures_dir / 'figure_ablation_threshold.png', dpi=300, bbox_inches='tight')
        plt.savefig(self.figures_dir / 'figure_ablation_threshold.pdf', bbox_inches='tight')
        plt.close()
        logger.info("  ✓ Figure: Threshold Ablation")
    
    def _figure_bootstrap_ci(self):
        if self.bootstrap_df is None or len(self.bootstrap_df) == 0:
            return
        
        df = self.bootstrap_df
        targets = df['target'].unique()
        
        fig, axes = plt.subplots(1, len(targets), figsize=(5*len(targets), 6))
        if len(targets) == 1:
            axes = [axes]
        
        for idx, target in enumerate(targets):
            ax = axes[idx]
            target_df = df[df['target'] == target]
            
            method_order = ['source', 'tent', 'cotta', 'sar', 'eata', 'steering_tta']
            methods_present = [m for m in method_order if m in target_df['method'].values]
            
            for i, method in enumerate(methods_present):
                row = target_df[target_df['method'] == method].iloc[0]
                mean = row['auroc_mean']
                ci_lower = row['auroc_ci_lower']
                ci_upper = row['auroc_ci_upper']
                
                method_display = METHOD_DISPLAY.get(method, method)
                color = COLORS.get(method_display, '#333')
                ax.bar(i, mean, color=color, alpha=0.8, edgecolor='black', linewidth=1.5)
                ax.errorbar(i, mean, yerr=[[mean - ci_lower], [ci_upper - mean]],
                           fmt='none', color='black', capsize=5, capthick=2)
            
            ax.set_xticks(range(len(methods_present)))
            ax.set_xticklabels([METHOD_DISPLAY.get(m, m) for m in methods_present], rotation=45, ha='right')
            ax.set_ylabel('AUROC')
            ax.set_title(DATASET_DISPLAY.get(target, target), fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')
            ax.set_ylim([0.5, 1.0])
        
        plt.suptitle('AUROC with 95% Bootstrap CI', fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(self.figures_dir / 'figure_bootstrap_ci.png', dpi=300, bbox_inches='tight')
        plt.savefig(self.figures_dir / 'figure_bootstrap_ci.pdf', bbox_inches='tight')
        plt.close()
        logger.info("  ✓ Figure: Bootstrap CI")
    
    def _generate_latex_tables(self):
        if self.results_df is None:
            return
        
        tables_dir = self.output_dir / "tables"
        tables_dir.mkdir(exist_ok=True)
        
        for metric in ['auroc', 'ece']:
            try:
                pivot = self.results_df.pivot(index='dataset_display', columns='method_display', values=metric)
                
                dataset_order = ['AJMC', 'BrEaST', 'BUS-BRA', 'GDPH']
                method_order = ['Source', 'TENT', 'CoTTA', 'SAR', 'EATA', 'DLTTA', 'UST-TTA']
                
                datasets = [d for d in dataset_order if d in pivot.index]
                methods = [m for m in method_order if m in pivot.columns]
                pivot = pivot.loc[datasets, methods]
                
                rows = []
                for ds in datasets:
                    vals = pivot.loc[ds]
                    best = vals.min() if metric == 'ece' else vals.max()
                    row = ds
                    for m in methods:
                        v = vals[m]
                        row += f" & \\textbf{{{v:.3f}}}" if v == best else f" & {v:.3f}"
                    rows.append(row + " \\\\")
                
                header = " & ".join(["Dataset"] + methods) + " \\\\"
                latex = f"""\\begin{{table}}[ht]
\\centering
\\caption{{{metric.upper()} comparison}}
\\begin{{tabular}}{{l{'c' * len(methods)}}}
\\toprule
{header}
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}"""
                
                with open(tables_dir / f'table_{metric}.tex', 'w') as f:
                    f.write(latex)
            except Exception as e:
                logger.warning(f"Failed to generate {metric} table: {e}")
        
        logger.info("  ✓ LaTeX tables")
    
    def _save_summary_json(self):
        summary = {
            'timestamp': datetime.now().isoformat(),
            'trackers': {},
            'metrics': {}
        }
        
        for (target, method), tracker in self.trackers.items():
            if target not in summary['trackers']:
                summary['trackers'][target] = {}
            summary['trackers'][target][method] = tracker.get_summary()
        
        if self.results_df is not None:
            summary['metrics'] = self.results_df.to_dict('records')
        
        with open(self.figures_dir / 'summary.json', 'w') as f:
            json.dump(summary, f, indent=2, default=str)


# ============================================================================
# Main Experiment Runner
# ============================================================================
def run_full_experiment(cfg, target_dirs, device, args, timestamp):
    """전체 실험 실행: 기본 + Ablation + Bootstrap"""
    
    output_dir = Path(args.output_dir)
    evaluator = TTAEvaluator(cfg, device)
    figure_gen = FigureGenerator(output_dir)
    
    # 1. 기본 실험
    logger.info("\n" + "="*60)
    logger.info("PHASE 1: Basic Evaluation")
    logger.info("="*60)
    
    selected_methods = [m for m in ALL_METHODS if m != 'dltta' or DLTTA_AVAILABLE]
    all_results = []
    
    for target_dir in target_dirs:
        target_name = os.path.basename(target_dir.rstrip('/'))
        logger.info(f"\n🎯 Target: {target_name}")
        
        try:
            target_df = create_test_df(target_dir)
            if len(target_df) == 0:
                continue
            test_transform = get_test_transform(image_size=cfg.DATA.IMG_SIZE)
            logger.info(f"  Samples: {len(target_df)}")
        except Exception as e:
            logger.error(f"  Failed: {e}")
            continue
        
        # Source
        set_seed(args.seed)
        test_loader = get_target_loader(target_df, test_transform, batch_size=cfg.TEST.BATCH_SIZE, num_workers=0, shuffle=True)
        source_tracker = BatchWiseTracker()
        
        model = evaluator.load_model()
        source_probs, source_labels = evaluator.evaluate_source(model, test_loader, source_tracker)
        del model
        torch.cuda.empty_cache()
        gc.collect()
        
        source_metrics = calculate_metrics(source_labels, source_probs)
        all_results.append({'target': target_name, 'method': 'source', **source_metrics,
                          'avg_time_ms': source_tracker.get_summary()['avg_batch_time_ms']})
        
        figure_gen.add_predictions(target_name, 'source', source_labels, source_probs)
        figure_gen.add_tracker(target_name, 'source', source_tracker)
        
        logger.info(f"  Source: AUROC={source_metrics['auroc']:.4f}, ECE={source_metrics['ece']:.4f}")
        
        # TTA methods
        for method in selected_methods:
            set_seed(args.seed)
            test_loader = get_target_loader(target_df, test_transform, batch_size=cfg.TEST.BATCH_SIZE, num_workers=0, shuffle=True)
            method_tracker = BatchWiseTracker()
            
            model = evaluator.load_model()
            try:
                method_probs, method_labels = evaluator.evaluate_method(method, model, test_loader, method_tracker)
            except Exception as e:
                logger.error(f"  {method}: {e}")
                del model
                torch.cuda.empty_cache()
                gc.collect()
                continue
            del model
            torch.cuda.empty_cache()
            gc.collect()
            
            method_metrics = calculate_metrics(method_labels, method_probs)
            summary = method_tracker.get_summary()
            all_results.append({'target': target_name, 'method': method, **method_metrics,
                              'avg_time_ms': summary['avg_batch_time_ms'],
                              'steering_rate': summary.get('steering_rate', np.nan)})
            
            figure_gen.add_predictions(target_name, method, method_labels, method_probs)
            figure_gen.add_tracker(target_name, method, method_tracker)
            
            delta = method_metrics['auroc'] - source_metrics['auroc']
            logger.info(f"  {method.upper()}: AUROC={method_metrics['auroc']:.4f} ({delta:+.4f}), ECE={method_metrics['ece']:.4f}")
    
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(output_dir / f'results_{timestamp}.csv', index=False)
    figure_gen.set_results_df(results_df)
    
    # 2. Threshold Ablation
    if not args.skip_ablation:
        logger.info("\n" + "="*60)
        logger.info("PHASE 2: Threshold Ablation")
        logger.info("="*60)
        
        ablation_results = []
        thresholds = [0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8]
        
        for target_dir in target_dirs:
            target_name = os.path.basename(target_dir.rstrip('/'))
            logger.info(f"\n🎯 Target: {target_name}")
            
            try:
                target_df = create_test_df(target_dir)
                test_transform = get_test_transform(image_size=cfg.DATA.IMG_SIZE)
            except:
                continue
            
            # Source baseline for ablation
            source_row = results_df[(results_df['target'] == target_name) & (results_df['method'] == 'source')]
            if len(source_row) > 0:
                ablation_results.append({
                    'target': target_name, 'threshold': 'source',
                    'auroc': source_row['auroc'].values[0],
                    'ece': source_row['ece'].values[0],
                    'steering_rate': 0.0
                })
            
            for threshold in thresholds:
                set_seed(args.seed)
                test_loader = get_target_loader(target_df, test_transform, batch_size=cfg.TEST.BATCH_SIZE, num_workers=0, shuffle=True)
                tracker = BatchWiseTracker()
                
                model = evaluator.load_model()
                try:
                    probs, labels = evaluator.evaluate_method('steering_tta', model, test_loader, tracker, threshold=threshold)
                except Exception as e:
                    logger.warning(f"  τ={threshold}: Failed - {e}")
                    del model
                    torch.cuda.empty_cache()
                    gc.collect()
                    continue
                del model
                torch.cuda.empty_cache()
                gc.collect()
                
                metrics = calculate_metrics(labels, probs)
                summary = tracker.get_summary()
                
                ablation_results.append({
                    'target': target_name, 'threshold': threshold,
                    'auroc': metrics['auroc'], 'ece': metrics['ece'],
                    'steering_rate': summary.get('steering_rate', np.nan)
                })
                
                logger.info(f"  τ={threshold:.2f}: AUROC={metrics['auroc']:.4f}, Steering={summary.get('steering_rate', 0)*100:.1f}%")
        
        ablation_df = pd.DataFrame(ablation_results)
        ablation_df.to_csv(output_dir / f'ablation_{timestamp}.csv', index=False)
        figure_gen.set_ablation_df(ablation_df)
    
    # 3. Bootstrap CI
    if not args.skip_bootstrap:
        logger.info("\n" + "="*60)
        logger.info("PHASE 3: Bootstrap CI")
        logger.info("="*60)
        
        bootstrap_results = []
        comparison_results = []
        
        targets = set(t for t, m in figure_gen.predictions.keys())
        methods = set(m for t, m in figure_gen.predictions.keys())
        
        for target in sorted(targets):
            logger.info(f"\n🎯 Target: {target}")
            
            for method in sorted(methods):
                key = (target, method)
                if key not in figure_gen.predictions:
                    continue
                
                y_true = figure_gen.predictions[key]['y_true']
                y_prob = figure_gen.predictions[key]['y_prob']
                
                auroc_ci = bootstrap_metric(y_true, y_prob, roc_auc_score, n_bootstrap=args.n_bootstrap)
                ece_ci = bootstrap_metric(y_true, y_prob, calculate_ece, n_bootstrap=args.n_bootstrap)
                
                bootstrap_results.append({
                    'target': target, 'method': method,
                    'auroc_mean': auroc_ci['mean'], 'auroc_std': auroc_ci['std'],
                    'auroc_ci_lower': auroc_ci['ci_lower'], 'auroc_ci_upper': auroc_ci['ci_upper'],
                    'ece_mean': ece_ci['mean'], 'ece_std': ece_ci['std'],
                    'ece_ci_lower': ece_ci['ci_lower'], 'ece_ci_upper': ece_ci['ci_upper'],
                })
                
                logger.info(f"  {method}: AUROC={auroc_ci['mean']:.3f} [{auroc_ci['ci_lower']:.3f}, {auroc_ci['ci_upper']:.3f}]")
            
            # Paired test: UST-TTA vs Source
            if (target, 'steering_tta') in figure_gen.predictions and (target, 'source') in figure_gen.predictions:
                ust = figure_gen.predictions[(target, 'steering_tta')]
                src = figure_gen.predictions[(target, 'source')]
                
                comp = paired_bootstrap_test(src['y_true'], src['y_prob'], ust['y_prob'], roc_auc_score, args.n_bootstrap)
                comparison_results.append({
                    'target': target, 'comparison': 'UST vs Source',
                    'diff_mean': comp['diff_mean'], 'ci_lower': comp['ci_lower'], 'ci_upper': comp['ci_upper'],
                    'p_value': comp['p_value'], 'significant': comp['significant']
                })
                sig = "✓" if comp['significant'] else "✗"
                logger.info(f"  UST vs Source: Δ={comp['diff_mean']:+.3f}, p={comp['p_value']:.3f} {sig}")
        
        bootstrap_df = pd.DataFrame(bootstrap_results)
        bootstrap_df.to_csv(output_dir / f'bootstrap_{timestamp}.csv', index=False)
        figure_gen.set_bootstrap_df(bootstrap_df)
        
        comparison_df = pd.DataFrame(comparison_results)
        comparison_df.to_csv(output_dir / f'bootstrap_comparison_{timestamp}.csv', index=False)
    
    # 4. Generate all figures
    logger.info("\n" + "="*60)
    logger.info("PHASE 4: Generate Figures")
    logger.info("="*60)
    
    figure_gen.save_predictions()
    figure_gen.generate_all()
    
    return results_df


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
    parser = argparse.ArgumentParser(description='Full TTA Experiment')
    parser.add_argument('--config', type=str, default='cfg/ultrasound.yaml')
    parser.add_argument('--target-dirs', nargs='+')
    parser.add_argument('--auto-discover', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output-dir', type=str, default='results')
    parser.add_argument('--skip-ablation', action='store_true', help='Skip threshold ablation')
    parser.add_argument('--skip-bootstrap', action='store_true', help='Skip bootstrap CI')
    parser.add_argument('--n-bootstrap', type=int, default=1000, help='Bootstrap iterations')
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    setup_file_logging(args.output_dir, timestamp)
    
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    logger.info("\n" + "="*60)
    logger.info("🚀 FULL TTA EXPERIMENT")
    logger.info("="*60)
    logger.info(f"Timestamp: {timestamp}")
    logger.info(f"Device: {device}")
    logger.info(f"Ablation: {'Skip' if args.skip_ablation else 'Yes'}")
    logger.info(f"Bootstrap: {'Skip' if args.skip_bootstrap else f'Yes (n={args.n_bootstrap})'}")
    
    if args.auto_discover:
        target_dirs = get_target_datasets(cfg.DATA.TARGET_DIR)
    else:
        target_dirs = args.target_dirs or []
    
    if not target_dirs:
        logger.error("No target directories found")
        return
    
    logger.info(f"Targets: {len(target_dirs)}")
    logger.info("="*60)
    
    results = run_full_experiment(cfg, target_dirs, device, args, timestamp)
    
    logger.info("\n" + "="*60)
    logger.info("🎉 EXPERIMENT COMPLETE")
    logger.info(f"Results: {args.output_dir}/")
    logger.info("="*60)


if __name__ == "__main__":
    main()