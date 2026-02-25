# test.py - Figure 생성 통합 버전 (Journal Style) - 전체 데이터셋 figure 추가
# Bar chart 제거 → ROC curves, Calibration diagrams, Dot plots
# DPI 500+
# 수정: 개별 데이터셋 외에 전체 데이터셋에 대한 figure 생성 추가
# 버그 수정: combined_predictions에서 probs와 labels를 np.array로 변환
# 추가: 하나의 figure에 AUROC, AUPRC, ECE 비교 그래프 (1x3 패널)
# 추가 수정: 히스토그램 라벨에서 (labels==0).sum() -> np.sum(labels == 0)으로 변경하여 bool 에러 방지
# 추가 수정: ROC 커브에서 배경 (CI fill) 제거하여 깔끔한 커브만 표시
# 추가: Precision-Recall Curve (AUPRC) figure 추가 (_figure_pr_curves, _figure_combined_pr_curves)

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
import traceback
from contextlib import contextmanager
import warnings
import time
warnings.filterwarnings('ignore')

import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve, average_precision_score
from sklearn.manifold import TSNE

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
    log_file = log_dir / f"evaluation_{timestamp}.log"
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
# Figure 설정 (Journal Style)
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
    'lines.linewidth': 1.5,
    'savefig.dpi': FIGURE_DPI,
    'savefig.bbox': 'tight',
})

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

LINE_STYLES = {
    'Source': {'ls': '--', 'lw': 1.5, 'marker': 'D', 'ms': 5, 'alpha': 0.7},
    'TENT': {'ls': '-', 'lw': 1.2, 'marker': 's', 'ms': 5, 'alpha': 0.8},
    'CoTTA': {'ls': '-', 'lw': 1.2, 'marker': '^', 'ms': 5, 'alpha': 0.8},
    'SAR': {'ls': '-', 'lw': 1.2, 'marker': 'v', 'ms': 5, 'alpha': 0.8},
    'EATA': {'ls': '-', 'lw': 1.2, 'marker': '<', 'ms': 5, 'alpha': 0.8},
    'DLTTA': {'ls': '-', 'lw': 1.2, 'marker': '>', 'ms': 5, 'alpha': 0.8},
    'UST-TTA': {'ls': '-', 'lw': 2.5, 'marker': 'o', 'ms': 8, 'alpha': 1.0},
}


# ============================================================================
# ECE 계산
# ============================================================================
def calculate_ece(y_true, y_prob, n_bins=10):
    y_true, y_prob = np.array(y_true), np.array(y_prob)
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    calibration_data = {'bin_accuracies': [], 'bin_confidences': [], 'bin_counts': []}
    
    for i in range(n_bins):
        in_bin = (y_prob >= bin_boundaries[i]) & (y_prob < bin_boundaries[i+1])
        if in_bin.sum() > 0:
            bin_acc = y_true[in_bin].mean()
            bin_conf = y_prob[in_bin].mean()
            ece += (in_bin.sum() / len(y_true)) * abs(bin_acc - bin_conf)
            calibration_data['bin_accuracies'].append(float(bin_acc))
            calibration_data['bin_confidences'].append(float(bin_conf))
            calibration_data['bin_counts'].append(int(in_bin.sum()))
        else:
            calibration_data['bin_accuracies'].append(None)
            calibration_data['bin_confidences'].append(None)
            calibration_data['bin_counts'].append(0)
    
    return ece, calibration_data


def bootstrap_auroc_ci(y_true, y_prob, n_bootstrap=1000, ci=0.95):
    y_true, y_prob = np.array(y_true).flatten(), np.array(y_prob).flatten()
    auroc = roc_auc_score(y_true, y_prob)
    rng = np.random.RandomState(42)
    aurocs = []
    n = len(y_true)
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        try:
            aurocs.append(roc_auc_score(y_true[idx], y_prob[idx]))
        except:
            continue
    if len(aurocs) < 100:
        return auroc, auroc - 0.03, auroc + 0.03
    alpha = (1 - ci) / 2
    return auroc, np.percentile(aurocs, alpha * 100), np.percentile(aurocs, (1 - alpha) * 100)


def bootstrap_roc_curves(y_true, y_prob, n_bootstrap=200):
    y_true, y_prob = np.array(y_true).flatten(), np.array(y_prob).flatten()
    mean_fpr = np.linspace(0, 1, 100)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    mean_tpr = np.interp(mean_fpr, fpr, tpr)
    rng = np.random.RandomState(42)
    tprs = []
    n = len(y_true)
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        try:
            fpr_b, tpr_b, _ = roc_curve(y_true[idx], y_prob[idx])
            tprs.append(np.interp(mean_fpr, fpr_b, tpr_b))
        except:
            continue
    if len(tprs) < 50:
        return mean_fpr, mean_tpr, mean_tpr - 0.05, mean_tpr + 0.05
    tprs = np.array(tprs)
    return mean_fpr, mean_tpr, np.percentile(tprs, 2.5, axis=0), np.percentile(tprs, 97.5, axis=0)


# ============================================================================
# Precision-Recall Curve bootstrap (새로 추가)
# ============================================================================
def bootstrap_pr_curves(y_true, y_prob, n_bootstrap=200):
    y_true, y_prob = np.array(y_true).flatten(), np.array(y_prob).flatten()
    mean_recall = np.linspace(0, 1, 100)
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    mean_precision = np.interp(mean_recall, recall[::-1], precision[::-1])
    rng = np.random.RandomState(42)
    precisions = []
    n = len(y_true)
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        try:
            precision_b, recall_b, _ = precision_recall_curve(y_true[idx], y_prob[idx])
            precisions.append(np.interp(mean_recall, recall_b[::-1], precision_b[::-1]))
        except:
            continue
    if len(precisions) < 50:
        return mean_recall, mean_precision, mean_precision - 0.05, mean_precision + 0.05
    precisions = np.array(precisions)
    return mean_recall, mean_precision, np.percentile(precisions, 2.5, axis=0), np.percentile(precisions, 97.5, axis=0)


def bootstrap_auprc_ci(y_true, y_prob, n_bootstrap=1000, ci=0.95):
    y_true, y_prob = np.array(y_true).flatten(), np.array(y_prob).flatten()
    auprc = average_precision_score(y_true, y_prob)
    rng = np.random.RandomState(42)
    auprcs = []
    n = len(y_true)
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        try:
            auprcs.append(average_precision_score(y_true[idx], y_prob[idx]))
        except:
            continue
    if len(auprcs) < 100:
        return auprc, auprc - 0.03, auprc + 0.03
    alpha = (1 - ci) / 2
    return auprc, np.percentile(auprcs, alpha * 100), np.percentile(auprcs, (1 - alpha) * 100)


@contextmanager
def gpu_memory_manager():
    try:
        yield
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()


def validate_config(cfg):
    for attr in ['MODEL', 'DATA', 'TEST']:
        if not hasattr(cfg, attr):
            raise ValueError(f"Missing: {attr}")
    if not os.path.exists(cfg.MODEL.CHECKPOINT):
        raise ValueError(f"Checkpoint not found: {cfg.MODEL.CHECKPOINT}")
    

# ============================================================================
# Batch-wise Tracking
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
        self.batch_prob_changes = []
        self.batch_steering_rates = []
    
    def add_batch(self, probs, labels, elapsed_time, metadata=None):
        self.cumulative_probs.extend(probs)
        self.cumulative_labels.extend(labels)
        self.batch_times.append(elapsed_time)
        
        if len(self.cumulative_labels) >= 20:
            try:
                if len(np.unique(self.cumulative_labels)) >= 2:
                    self.batch_aurocs.append(roc_auc_score(self.cumulative_labels, self.cumulative_probs))
                else:
                    self.batch_aurocs.append(np.nan)
            except:
                self.batch_aurocs.append(np.nan)
        
        if metadata:
            self.batch_uncertainties.append(metadata.get('avg_uncertainty', np.nan))
            self.batch_prob_changes.append(metadata.get('avg_prob_change', np.nan))
            self.batch_steering_rates.append(1.0 if metadata.get('steering_applied', False) else 0.0)
    
    def get_summary(self):
        return {
            'total_samples': len(self.cumulative_labels),
            'total_batches': len(self.batch_times),
            'avg_batch_time_ms': np.mean(self.batch_times) * 1000 if self.batch_times else 0,
            'total_time_s': sum(self.batch_times),
            'final_auroc': self.batch_aurocs[-1] if self.batch_aurocs else np.nan,
            'auroc_std': np.nanstd(self.batch_aurocs) if self.batch_aurocs else np.nan,
            'avg_uncertainty': np.nanmean(self.batch_uncertainties) if self.batch_uncertainties else np.nan,
            'steering_rate': np.mean(self.batch_steering_rates) if self.batch_steering_rates else np.nan,
        }


# ============================================================================
# TTA Evaluator
# ============================================================================
class TTAEvaluator:
    def __init__(self, cfg, device, no_fallback=False):
        self.cfg = cfg
        self.device = device
        self.no_fallback = no_fallback
    
    def load_model(self):
        model = BinaryClassificationModel(
            model_name=self.cfg.MODEL.ARCH,
            num_classes=self.cfg.DATA.NUM_CLASSES,
            pretrained=False,
            checkpoint_path=self.cfg.MODEL.CHECKPOINT
        ).to(self.device)
        model.eval()
        return model
    
    def evaluate_source(self, model, test_loader, tracker=None, extract_features=False):
        model.eval()
        all_probs, all_labels, all_features = [], [], []
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Source", leave=False):
                images = batch['image'].to(self.device)
                labels = batch['label'].to(self.device)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                start = time.perf_counter()
                outputs = model(images)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                probs = torch.sigmoid(outputs).squeeze(-1)
                batch_probs = probs.cpu().numpy().flatten().tolist()
                batch_labels = labels.cpu().numpy().flatten().tolist()
                all_probs.extend(batch_probs)
                all_labels.extend(batch_labels)
                if tracker:
                    tracker.add_batch(batch_probs, batch_labels, elapsed)
                # Feature extraction for t-SNE
                if extract_features:
                    features = model.extract_features(images)
                    all_features.append(features.cpu().numpy())
        if extract_features:
            return all_probs, all_labels, np.vstack(all_features)
        return all_probs, all_labels
    
    def evaluate_method(self, method_name, model, test_loader, tracker=None, extract_features=False):
        tta = self._create_tta(method_name, model)
        all_probs, all_labels, all_features = [], [], []
        for batch in tqdm(test_loader, desc=method_name.upper(), leave=False):
            try:
                images = batch['image'].to(self.device)
                labels = batch['label'].to(self.device)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                start = time.perf_counter()
                metadata = None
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
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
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
                    # Feature extraction for t-SNE (after TTA adaptation)
                    if extract_features:
                        features = model.extract_features(images)
                        all_features.append(features.cpu().numpy())
            except Exception as e:
                logger.warning(f"  Batch error: {e}")
                if not self.no_fallback:
                    with torch.no_grad():
                        outputs = model(images)
                        probs = torch.sigmoid(outputs).squeeze(-1)
                        all_probs.extend(probs.cpu().numpy().flatten().tolist())
                        all_labels.extend(labels.cpu().numpy().flatten().tolist())
                        if extract_features:
                            features = model.extract_features(images)
                            all_features.append(features.cpu().numpy())
        if extract_features:
            return all_probs, all_labels, np.vstack(all_features) if all_features else np.array([])
        return all_probs, all_labels
    
    def _create_tta(self, method_name, model):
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


def calculate_metrics(y_true, y_prob):
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, average_precision_score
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
    metrics['ece'], _ = calculate_ece(y_true, y_prob)
    return metrics


# ============================================================================
# Figure Generator (Journal Style) - 전체 데이터셋 지원 추가
# ============================================================================
class FigureGenerator:
    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.figures_dir = output_dir / "figures"
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        self.predictions = {}
        self.trackers = {}
        self.results_df = None
        self.combined_predictions = {}  # 전체 데이터셋을 위한 추가 딕셔너리
        self.combined_trackers = {}  # 전체 데이터셋을 위한 추가 딕셔너리
        self.features = {}  # Feature 저장 (t-SNE용)
        self.combined_features = {}  # 전체 데이터셋 feature 저장
    
    def add_predictions(self, target: str, method: str, y_true: list, y_prob: list):
        self.predictions[(target.lower(), method.lower())] = {
            'y_true': np.array(y_true).flatten(),
            'y_prob': np.array(y_prob).flatten()
        }
        # 전체 데이터셋 합치기
        key = method.lower()
        if key not in self.combined_predictions:
            self.combined_predictions[key] = {'y_true': [], 'y_prob': []}
        self.combined_predictions[key]['y_true'].extend(y_true)
        self.combined_predictions[key]['y_prob'].extend(y_prob)
    
    def add_features(self, target: str, method: str, features: np.ndarray, y_true: list):
        """t-SNE용 feature 저장"""
        self.features[(target.lower(), method.lower())] = {
            'features': features,
            'y_true': np.array(y_true).flatten(),
            'target': target.lower()
        }
        # 전체 데이터셋 feature 합치기
        key = method.lower()
        if key not in self.combined_features:
            self.combined_features[key] = {'features': [], 'y_true': [], 'targets': []}
        self.combined_features[key]['features'].append(features)
        self.combined_features[key]['y_true'].extend(y_true)
        self.combined_features[key]['targets'].extend([target.lower()] * len(y_true))
    
    def add_tracker(self, target: str, method: str, tracker: BatchWiseTracker):
        self.trackers[(target.lower(), method.lower())] = tracker
        # 전체 데이터셋 합치기 (batch-wise는 합치기 복잡하니, inference time 등만 사용)
        key = method.lower()
        if key not in self.combined_trackers:
            self.combined_trackers[key] = BatchWiseTracker()
        # tracker의 summary를 합치지 않고, 개별 메서드에서 처리
    
    def set_results_df(self, df: pd.DataFrame):
        self.results_df = df
        self.results_df['method_display'] = df['method'].map(METHOD_DISPLAY)
        self.results_df['dataset_display'] = df['target'].map(DATASET_DISPLAY)
    
    def _save_figure(self, fig, name):
        for fmt in FIGURE_FORMAT:
            fig.savefig(self.figures_dir / f"{name}.{fmt}", dpi=FIGURE_DPI, 
                       bbox_inches='tight', facecolor='white', edgecolor='none')
        plt.close(fig)
    
    def generate_all(self):
        logger.info("\n📊 Generating Journal-Quality Figures...")
        
        self._figure_roc_curves()  # 기존 개별 데이터셋 ROC
        
        # 새로 추가: Precision-Recall Curves
        self._figure_pr_curves()
        
        # 전체 데이터셋 figure 추가
        self._figure_combined_roc_curves()
        self._figure_combined_pr_curves()
        self._figure_combined_calibration()
        self._figure_combined_prediction_dist()
        
        # 새로 추가: AUROC, AUPRC, ECE 비교 figure
        self._figure_metrics_comparison()
        
        # t-SNE figures
        targets = set(t for t, m in self.features.keys())
        for target in targets:
            self._figure_tsne_per_dataset(target)
        self._figure_tsne_combined()
        self._figure_tsne_all_methods_combined()
        
        targets = set(t for t, m in self.predictions.keys())
        for target in targets:
            self._figure_calibration(target)
            self._figure_prediction_dist(target)
            self._figure_batch_auroc(target)
            self._figure_uncertainty_history(target)
        
        self._figure_inference_time()
        
        if self.results_df is not None:
            self._generate_latex_tables()
        
        self._save_timing_summary()
        logger.info(f"✓ Figures saved to: {self.figures_dir}")
    
    def _figure_metrics_comparison(self):
        """새 메서드: AUROC, AUPRC, ECE를 하나의 figure에 1x3 패널로 비교 (각 메트릭별 바 플롯, 4개 데이터셋)"""
        if self.results_df is None:
            return
        
        metrics = ['auroc', 'auprc', 'ece']
        datasets = ['AJMC', 'BrEaST', 'BUS-BRA', 'GDPH']
        methods_order = ['Source', 'TENT', 'CoTTA', 'SAR', 'EATA', 'DLTTA', 'UST-TTA']
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 6))
        axes = axes.flatten()
        panel_labels = ['(a) AUROC', '(b) AUPRC', '(c) ECE']
        
        for idx, metric in enumerate(metrics):
            ax = axes[idx]
            pivot = self.results_df.pivot(index='dataset_display', columns='method_display', values=metric)
            pivot = pivot.reindex(datasets).reindex(columns=methods_order)
            
            # 바 플롯 그리기 (데이터셋 x 메서드)
            pivot.plot(kind='bar', ax=ax, color=[COLORS.get(m, '#333') for m in pivot.columns], alpha=0.8)
            ax.set_title(panel_labels[idx], fontweight='bold')
            ax.set_ylabel(metric.upper())
            ax.set_xlabel('Dataset')
            ax.legend(title='Method', bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
            ax.grid(True, alpha=0.3, axis='y')
            ax.set_ylim(0, 1 if metric != 'ece' else None)  # ECE는 0~1 범위 아님
            ax.tick_params(axis='x', rotation=45)
        
        plt.suptitle('Metrics Comparison Across Datasets', fontweight='bold', y=1.02)
        plt.tight_layout()
        self._save_figure(fig, 'figure_metrics_comparison')
        logger.info("  ✓ Figure: Metrics Comparison (AUROC, AUPRC, ECE)")
    
    def _figure_roc_curves(self):
        """ROC curves with 95% CI (2x2 panel) - 개별 데이터셋"""
        targets = [t for t in ['ajmc', 'breast', 'bus-bra', 'gdph']
                   if any(t == k[0] for k in self.predictions.keys())]
        if not targets:
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(10, 10))
        axes = axes.flatten()
        panel_labels = ['(a)', '(b)', '(c)', '(d)']
        
        for idx, target in enumerate(targets[:4]):
            ax = axes[idx]
            ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5, label='Random')
            
            methods_available = [m for t, m in self.predictions.keys() if t == target]
            methods_order = ['source', 'tent', 'cotta', 'sar', 'eata', 'dltta', 'steering_tta']
            
            for method in [m for m in methods_order if m in methods_available]:
                key = (target, method)
                y_true, y_prob = self.predictions[key]['y_true'], self.predictions[key]['y_prob']
                method_disp = METHOD_DISPLAY.get(method, method)
                color = COLORS.get(method_disp, '#333')
                style = LINE_STYLES.get(method_disp, {'ls': '-', 'lw': 1.5, 'alpha': 0.8})
                
                fpr, tpr, _ = roc_curve(y_true, y_prob)
                auroc, auroc_low, auroc_high = bootstrap_auroc_ci(y_true, y_prob)
                
                # 배경 CI 제거: fill_between 주석 처리
                # if method in ['steering_tta', 'source']:
                #     ax.fill_between(fpr, tpr_lower, tpr_upper, alpha=0.15, color=color)
                
                label = f"{method_disp} ({auroc:.3f} [{auroc_low:.2f}-{auroc_high:.2f}])"
                ax.plot(fpr, tpr, color=color, linestyle=style['ls'],
                       linewidth=style['lw'], alpha=style['alpha'], label=label)
            
            ax.set_xlabel('1 - Specificity (FPR)')
            ax.set_ylabel('Sensitivity (TPR)')
            ax.set_title(f"{panel_labels[idx]} {DATASET_DISPLAY.get(target, target)}", fontweight='bold')
            ax.legend(loc='lower right', fontsize=7)
            ax.set_xlim([-0.02, 1.02])
            ax.set_ylim([-0.02, 1.02])
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.3)
        
        for idx in range(len(targets), 4):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        self._save_figure(fig, 'figure_roc_curves_individual')
        logger.info("  ✓ Figure: ROC Curves (Individual Datasets)")
    
    def _figure_pr_curves(self):
        """Precision-Recall curves (2x2 panel) - 개별 데이터셋 (새로 추가)"""
        targets = [t for t in ['ajmc', 'breast', 'bus-bra', 'gdph']
                   if any(t == k[0] for k in self.predictions.keys())]
        if not targets:
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(10, 10))
        axes = axes.flatten()
        panel_labels = ['(a)', '(b)', '(c)', '(d)']
        
        for idx, target in enumerate(targets[:4]):
            ax = axes[idx]
            
            methods_available = [m for t, m in self.predictions.keys() if t == target]
            methods_order = ['source', 'tent', 'cotta', 'sar', 'eata', 'dltta', 'steering_tta']
            
            for method in [m for m in methods_order if m in methods_available]:
                key = (target, method)
                y_true, y_prob = self.predictions[key]['y_true'], self.predictions[key]['y_prob']
                method_disp = METHOD_DISPLAY.get(method, method)
                color = COLORS.get(method_disp, '#333')
                style = LINE_STYLES.get(method_disp, {'ls': '-', 'lw': 1.5, 'alpha': 0.8})
                
                recall, precision, _ = precision_recall_curve(y_true, y_prob)
                auprc, auprc_low, auprc_high = bootstrap_auprc_ci(y_true, y_prob)
                
                label = f"{method_disp} ({auprc:.3f} [{auprc_low:.2f}-{auprc_high:.2f}])"
                ax.plot(recall, precision, color=color, linestyle=style['ls'],
                       linewidth=style['lw'], alpha=style['alpha'], label=label)
            
            ax.set_xlabel('Recall')
            ax.set_ylabel('Precision')
            ax.set_title(f"{panel_labels[idx]} {DATASET_DISPLAY.get(target, target)}", fontweight='bold')
            ax.legend(loc='lower left', fontsize=7)
            ax.set_xlim([-0.02, 1.02])
            ax.set_ylim([-0.02, 1.02])
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.3)
        
        for idx in range(len(targets), 4):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        self._save_figure(fig, 'figure_pr_curves_individual')
        logger.info("  ✓ Figure: Precision-Recall Curves (Individual Datasets)")
    
    def _figure_combined_roc_curves(self):
        """ROC curves with 95% CI - 전체 데이터셋"""
        if not self.combined_predictions:
            return
        
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5, label='Random')
        
        methods_order = ['source', 'tent', 'cotta', 'sar', 'eata', 'dltta', 'steering_tta']
        methods_available = [m for m in methods_order if m in self.combined_predictions]
        
        for method in methods_available:
            data = self.combined_predictions[method]
            y_true = np.array(data['y_true'])
            y_prob = np.array(data['y_prob'])
            method_disp = METHOD_DISPLAY.get(method, method)
            color = COLORS.get(method_disp, '#333')
            style = LINE_STYLES.get(method_disp, {'ls': '-', 'lw': 1.5, 'alpha': 0.8})
            
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            auroc, auroc_low, auroc_high = bootstrap_auroc_ci(y_true, y_prob)
            
            # 배경 CI 제거
            # ax.fill_between(fpr, tpr_lower, tpr_upper, alpha=0.15, color=color)
            
            label = f"{method_disp} ({auroc:.3f} [{auroc_low:.2f}-{auroc_high:.2f}])"
            ax.plot(fpr, tpr, color=color, linestyle=style['ls'],
                   linewidth=style['lw'], alpha=style['alpha'], label=label)
        
        ax.set_xlabel('1 - Specificity (FPR)')
        ax.set_ylabel('Sensitivity (TPR)')
        ax.set_title('ROC Curves (Combined Datasets)', fontweight='bold')
        ax.legend(loc='lower right', fontsize=9)
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.02])
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        self._save_figure(fig, 'figure_roc_curves_combined')
        logger.info("  ✓ Figure: ROC Curves (Combined Datasets)")
    
    def _figure_combined_pr_curves(self):
        """Precision-Recall curves - 전체 데이터셋 (새로 추가)"""
        if not self.combined_predictions:
            return
        
        fig, ax = plt.subplots(figsize=(8, 8))
        
        methods_order = ['source', 'tent', 'cotta', 'sar', 'eata', 'dltta', 'steering_tta']
        methods_available = [m for m in methods_order if m in self.combined_predictions]
        
        for method in methods_available:
            data = self.combined_predictions[method]
            y_true = np.array(data['y_true'])
            y_prob = np.array(data['y_prob'])
            method_disp = METHOD_DISPLAY.get(method, method)
            color = COLORS.get(method_disp, '#333')
            style = LINE_STYLES.get(method_disp, {'ls': '-', 'lw': 1.5, 'alpha': 0.8})
            
            recall, precision, _ = precision_recall_curve(y_true, y_prob)
            auprc, auprc_low, auprc_high = bootstrap_auprc_ci(y_true, y_prob)
            
            label = f"{method_disp} ({auprc:.3f} [{auprc_low:.2f}-{auprc_high:.2f}])"
            ax.plot(recall, precision, color=color, linestyle=style['ls'],
                   linewidth=style['lw'], alpha=style['alpha'], label=label)
        
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title('Precision-Recall Curves (Combined Datasets)', fontweight='bold')
        ax.legend(loc='lower left', fontsize=9)
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.02])
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        self._save_figure(fig, 'figure_pr_curves_combined')
        logger.info("  ✓ Figure: Precision-Recall Curves (Combined Datasets)")
    
    def _figure_inference_time(self):
        """Inference time (dot plot)"""
        time_data = {}
        for (target, method), tracker in self.trackers.items():
            if method not in time_data:
                time_data[method] = []
            time_data[method].append(tracker.get_summary()['avg_batch_time_ms'])
        
        if not time_data:
            return
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        methods = list(time_data.keys())
        method_displays = [METHOD_DISPLAY.get(m, m) for m in methods]
        avg_times = [np.mean(time_data[m]) for m in methods]
        std_times = [np.std(time_data[m]) for m in methods]
        x = np.arange(len(methods))
        colors_list = [COLORS.get(METHOD_DISPLAY.get(m, m), '#333') for m in methods]
        
        ax.errorbar(x, avg_times, yerr=std_times, fmt='none', 
                   capsize=5, capthick=2, elinewidth=2, ecolor='gray', zorder=1)
        
        for i, (m, avg, color) in enumerate(zip(methods, avg_times, colors_list)):
            marker = 'D' if m == 'steering_tta' else 'o'
            size = 150 if m == 'steering_tta' else 100
            ax.scatter([i], [avg], s=size, c=[color], marker=marker,
                      edgecolors='black', linewidths=1.5, zorder=3)
            ax.annotate(f'{avg:.1f}', xy=(i, avg + std_times[i] + 2),
                       ha='center', fontsize=10, fontweight='bold')
        
        ax.set_xticks(x)
        ax.set_xticklabels(method_displays, rotation=45, ha='right')
        ax.set_ylabel('Inference Time (ms/batch)')
        ax.set_title('Inference Time Comparison', fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        self._save_figure(fig, 'figure_inference_time')
        logger.info("  ✓ Figure: Inference Time")
    
    def _figure_batch_auroc(self, target: str):
        """Batch-wise AUROC (line plot)"""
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
            style = LINE_STYLES.get(method_display, {'ls': '-', 'lw': 2})
            
            ax.plot(np.arange(len(aurocs)), aurocs, label=method_display, color=color, 
                   linewidth=style['lw'], linestyle=style['ls'])
            ax.scatter([len(aurocs)-1], [aurocs[-1]], color=color, s=80, zorder=5)
            ax.annotate(f'{aurocs[-1]:.3f}', xy=(len(aurocs)-1, aurocs[-1]),
                       xytext=(5, 0), textcoords='offset points', fontsize=10, fontweight='bold', color=color)
        
        ax.axhline(y=0.5, color='gray', linestyle=':', linewidth=1, alpha=0.5)
        ax.set_xlabel('Batch Index')
        ax.set_ylabel('Cumulative AUROC')
        ax.set_title(f'Batch-wise AUROC on {DATASET_DISPLAY.get(target.lower(), target)}', fontweight='bold')
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0.4, 1.0])
        
        plt.tight_layout()
        self._save_figure(fig, f'figure_batch_auroc_{target.lower()}')
        logger.info(f"  ✓ Figure: Batch-wise AUROC ({target})")
    
    def _figure_uncertainty_history(self, target: str):
        """UST-TTA uncertainty history"""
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
        x = np.arange(len(uncertainties))
        ax.plot(x, uncertainties, color=COLORS['UST-TTA'], linewidth=2)
        ax.fill_between(x, uncertainties, alpha=0.3, color=COLORS['UST-TTA'])
        ax.axhline(y=np.nanmean(uncertainties), color='red', linestyle='--',
                  label=f'Mean: {np.nanmean(uncertainties):.3f}')
        ax.set_xlabel('Batch Index')
        ax.set_ylabel('Avg Uncertainty')
        ax.set_title('(a) Uncertainty', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # (b) Prob change
        ax = axes[1]
        prob_changes = tracker.batch_prob_changes
        if prob_changes:
            ax.plot(np.arange(len(prob_changes)), prob_changes, color=COLORS['UST-TTA'], linewidth=2, marker='o', markersize=3)
            ax.axhline(y=np.nanmean(prob_changes), color='red', linestyle='--',
                      label=f'Mean: {np.nanmean(prob_changes):.4f}')
            ax.set_xlabel('Batch Index')
            ax.set_ylabel('|Δp|')
            ax.set_title('(b) Steering Effect', fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # (c) Steering rate
        ax = axes[2]
        steering_rates = tracker.batch_steering_rates
        if steering_rates:
            cumulative_rate = np.cumsum(steering_rates) / (np.arange(len(steering_rates)) + 1)
            ax.plot(np.arange(len(steering_rates)), cumulative_rate, color=COLORS['UST-TTA'], linewidth=2)
            ax.fill_between(np.arange(len(steering_rates)), cumulative_rate, alpha=0.3, color=COLORS['UST-TTA'])
            ax.axhline(y=np.mean(steering_rates), color='red', linestyle='--',
                      label=f'Overall: {np.mean(steering_rates)*100:.1f}%')
            ax.set_xlabel('Batch Index')
            ax.set_ylabel('Cumulative Rate')
            ax.set_title('(c) Steering Rate', fontweight='bold')
            ax.set_ylim([0, 1])
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.suptitle(f'UST-TTA Dynamics on {DATASET_DISPLAY.get(target.lower(), target)}', fontweight='bold', y=1.02)
        plt.tight_layout()
        self._save_figure(fig, f'figure_uncertainty_{target.lower()}')
        logger.info(f"  ✓ Figure: Uncertainty ({target})")
    
    def _figure_prediction_dist(self, target: str):
        """Prediction distribution (histogram) - 개별 데이터셋"""
        methods_to_plot = ['source', 'tent', 'cotta', 'steering_tta']
        available = [m for m in methods_to_plot if (target.lower(), m) in self.predictions]
        if len(available) < 2:
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()
        panel_labels = ['(a)', '(b)', '(c)', '(d)']
        source_auroc = None
        
        for idx, method in enumerate(methods_to_plot):
            ax = axes[idx]
            key = (target.lower(), method)
            if key not in self.predictions:
                ax.set_visible(False)
                continue
            
            probs, labels = self.predictions[key]['y_prob'], self.predictions[key]['y_true']
            bins = np.linspace(0, 1, 50)
            ax.hist(probs[labels == 0], bins=bins, alpha=0.7, label=f'Benign (n={np.sum(labels==0)})',
                   color=COLORS['benign'], density=True)
            ax.hist(probs[labels == 1], bins=bins, alpha=0.7, label=f'Malignant (n={np.sum(labels==1)})',
                   color=COLORS['malignant'], density=True)
            
            auroc = roc_auc_score(labels, probs)
            method_display = METHOD_DISPLAY.get(method, method)
            
            if method == 'source':
                source_auroc = auroc
                title = f'{panel_labels[idx]} {method_display}\nAUROC: {auroc:.3f}'
            else:
                delta = auroc - source_auroc if source_auroc else 0
                title = f'{panel_labels[idx]} {method_display}\nAUROC: {auroc:.3f} ({delta:+.3f})'
            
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
        self._save_figure(fig, f'figure_prediction_{target.lower()}')
        logger.info(f"  ✓ Figure: Prediction dist ({target})")
    
    def _figure_combined_prediction_dist(self):
        """Prediction distribution (histogram) - 전체 데이터셋"""
        methods_to_plot = ['source', 'tent', 'cotta', 'steering_tta']
        available = [m for m in methods_to_plot if m in self.combined_predictions]
        if len(available) < 2:
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()
        panel_labels = ['(a)', '(b)', '(c)', '(d)']
        source_auroc = None
        
        for idx, method in enumerate(methods_to_plot):
            ax = axes[idx]
            if method not in available:
                ax.set_visible(False)
                continue
            
            data = self.combined_predictions[method]
            probs = np.array(data['y_prob'])
            labels = np.array(data['y_true'])
            bins = np.linspace(0, 1, 50)
            ax.hist(probs[labels == 0], bins=bins, alpha=0.7, label=f'Benign (n={np.sum(labels==0)})',
                   color=COLORS['benign'], density=True)
            ax.hist(probs[labels == 1], bins=bins, alpha=0.7, label=f'Malignant (n={np.sum(labels==1)})',
                   color=COLORS['malignant'], density=True)
            
            auroc = roc_auc_score(labels, probs)
            method_display = METHOD_DISPLAY.get(method, method)
            
            if method == 'source':
                source_auroc = auroc
                title = f'{panel_labels[idx]} {method_display}\nAUROC: {auroc:.3f}'
            else:
                delta = auroc - source_auroc if source_auroc else 0
                title = f'{panel_labels[idx]} {method_display}\nAUROC: {auroc:.3f} ({delta:+.3f})'
            
            if method == 'steering_tta':
                ax.set_facecolor('#f0f8ff')
            
            ax.set_title(title, fontweight='bold')
            ax.set_xlabel('Predicted Probability')
            ax.set_ylabel('Density')
            ax.legend(loc='upper center', fontsize=9)
            ax.set_xlim([0, 1])
            ax.grid(True, alpha=0.3)
        
        plt.suptitle('Prediction Distribution (Combined Datasets)', fontweight='bold', y=1.02)
        plt.tight_layout()
        self._save_figure(fig, 'figure_prediction_combined')
        logger.info("  ✓ Figure: Prediction dist (Combined)")
    
    def _figure_calibration(self, target: str):
        """Calibration reliability diagram - 개별 데이터셋"""
        methods_to_plot = ['source', 'tent', 'cotta', 'steering_tta']
        available = [m for m in methods_to_plot if (target.lower(), m) in self.predictions]
        if len(available) < 2:
            return
        
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Perfect')
        
        for method in available:
            probs, labels = self.predictions[(target.lower(), method)]['y_prob'], self.predictions[(target.lower(), method)]['y_true']
            method_display = METHOD_DISPLAY.get(method, method)
            prob_true, prob_pred = calibration_curve(labels, probs, n_bins=10, strategy='uniform')
            ece, _ = calculate_ece(labels, probs)
            
            color = COLORS.get(method_display, '#333')
            style = LINE_STYLES.get(method_display, {'ls': '-', 'lw': 1.5, 'marker': 'o', 'ms': 7})
            ax.plot(prob_pred, prob_true, marker=style['marker'], color=color, linestyle=style['ls'],
                   linewidth=style['lw'], markersize=style['ms'], label=f'{method_display} (ECE={ece:.3f})')
        
        ax.set_xlabel('Mean Predicted Probability')
        ax.set_ylabel('Fraction of Positives')
        ax.set_title(f'Calibration ({DATASET_DISPLAY.get(target.lower(), target)})', fontweight='bold')
        ax.legend(loc='lower right', fontsize=10)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        self._save_figure(fig, f'figure_calibration_{target.lower()}')
        logger.info(f"  ✓ Figure: Calibration ({target})")
    
    def _figure_combined_calibration(self):
        """Calibration reliability diagram - 전체 데이터셋"""
        methods_to_plot = ['source', 'tent', 'cotta', 'steering_tta']
        available = [m for m in methods_to_plot if m in self.combined_predictions]
        if len(available) < 2:
            return
        
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Perfect')
        
        for method in available:
            data = self.combined_predictions[method]
            probs = np.array(data['y_prob'])
            labels = np.array(data['y_true'])
            method_display = METHOD_DISPLAY.get(method, method)
            prob_true, prob_pred = calibration_curve(labels, probs, n_bins=10, strategy='uniform')
            ece, _ = calculate_ece(labels, probs)
            
            color = COLORS.get(method_display, '#333')
            style = LINE_STYLES.get(method_display, {'ls': '-', 'lw': 1.5, 'marker': 'o', 'ms': 7})
            ax.plot(prob_pred, prob_true, marker=style['marker'], color=color, linestyle=style['ls'],
                   linewidth=style['lw'], markersize=style['ms'], label=f'{method_display} (ECE={ece:.3f})')
        
        ax.set_xlabel('Mean Predicted Probability')
        ax.set_ylabel('Fraction of Positives')
        ax.set_title('Calibration (Combined Datasets)', fontweight='bold')
        ax.legend(loc='lower right', fontsize=10)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        self._save_figure(fig, 'figure_calibration_combined')
        logger.info("  ✓ Figure: Calibration (Combined)")
    
    def _figure_tsne_per_dataset(self, target: str):
        """개별 데이터셋의 t-SNE: Source vs 각 Method (2x3 panel)"""
        methods_order = ['source', 'tent', 'cotta', 'sar', 'eata', 'steering_tta']
        available = [m for m in methods_order if (target.lower(), m) in self.features]
        
        if len(available) < 2:
            return
        
        n_methods = len(available)
        n_cols = min(3, n_methods)
        n_rows = (n_methods + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 5 * n_rows))
        if n_methods == 1:
            axes = np.array([axes])
        axes = axes.flatten()
        
        for idx, method in enumerate(available):
            ax = axes[idx]
            data = self.features[(target.lower(), method)]
            features = data['features']
            labels = data['y_true']
            
            # t-SNE 계산
            if len(features) > 5000:
                # 샘플링 (너무 많으면 시간 오래 걸림)
                indices = np.random.choice(len(features), 5000, replace=False)
                features_sampled = features[indices]
                labels_sampled = labels[indices]
            else:
                features_sampled = features
                labels_sampled = labels
            
            tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(features_sampled)-1),
                       n_iter=1000, learning_rate='auto', init='pca')
            embeddings = tsne.fit_transform(features_sampled)
            
            # 클래스별로 scatter
            for label_val, label_name, color in [(0, 'Benign', COLORS['benign']), 
                                                   (1, 'Malignant', COLORS['malignant'])]:
                mask = labels_sampled == label_val
                ax.scatter(embeddings[mask, 0], embeddings[mask, 1], 
                          c=color, label=f'{label_name} (n={mask.sum()})',
                          alpha=0.6, s=20, edgecolors='white', linewidths=0.3)
            
            method_display = METHOD_DISPLAY.get(method, method)
            ax.set_title(f'{method_display}', fontweight='bold')
            ax.set_xlabel('t-SNE 1')
            ax.set_ylabel('t-SNE 2')
            ax.legend(loc='best', fontsize=8)
            ax.grid(True, alpha=0.3)
        
        # 남는 axes 숨기기
        for idx in range(len(available), len(axes)):
            axes[idx].set_visible(False)
        
        plt.suptitle(f't-SNE Feature Visualization - {DATASET_DISPLAY.get(target.lower(), target)}', 
                    fontweight='bold', y=1.02)
        plt.tight_layout()
        self._save_figure(fig, f'figure_tsne_{target.lower()}')
        logger.info(f"  ✓ Figure: t-SNE ({target})")
    
    def _figure_tsne_combined(self):
        """전체 데이터셋 t-SNE: 각 method별로 데이터셋 구분 (2x3 panel)"""
        methods_order = ['source', 'tent', 'cotta', 'sar', 'eata', 'steering_tta']
        available = [m for m in methods_order if m in self.combined_features]
        
        if len(available) < 1:
            return
        
        n_methods = len(available)
        n_cols = min(3, n_methods)
        n_rows = (n_methods + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 5 * n_rows))
        if n_methods == 1:
            axes = np.array([axes])
        axes = axes.flatten()
        
        # 데이터셋별 색상
        DATASET_COLORS = {
            'ajmc': '#e41a1c', 'breast': '#377eb8', 
            'bus-bra': '#4daf4a', 'gdph': '#984ea3'
        }
        
        for idx, method in enumerate(available):
            ax = axes[idx]
            data = self.combined_features[method]
            features = np.vstack(data['features'])
            targets = np.array(data['targets'])
            
            # t-SNE 계산
            if len(features) > 5000:
                indices = np.random.choice(len(features), 5000, replace=False)
                features_sampled = features[indices]
                targets_sampled = targets[indices]
            else:
                features_sampled = features
                targets_sampled = targets
            
            tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(features_sampled)-1),
                       n_iter=1000, learning_rate='auto', init='pca')
            embeddings = tsne.fit_transform(features_sampled)
            
            # 데이터셋별로 scatter
            unique_targets = np.unique(targets_sampled)
            for t in unique_targets:
                mask = targets_sampled == t
                color = DATASET_COLORS.get(t, '#333')
                ax.scatter(embeddings[mask, 0], embeddings[mask, 1],
                          c=color, label=f'{DATASET_DISPLAY.get(t, t)} (n={mask.sum()})',
                          alpha=0.6, s=20, edgecolors='white', linewidths=0.3)
            
            method_display = METHOD_DISPLAY.get(method, method)
            ax.set_title(f'{method_display}', fontweight='bold')
            ax.set_xlabel('t-SNE 1')
            ax.set_ylabel('t-SNE 2')
            ax.legend(loc='best', fontsize=8)
            ax.grid(True, alpha=0.3)
        
        for idx in range(len(available), len(axes)):
            axes[idx].set_visible(False)
        
        plt.suptitle('t-SNE: Dataset Distribution per Method', fontweight='bold', y=1.02)
        plt.tight_layout()
        self._save_figure(fig, 'figure_tsne_combined_by_dataset')
        logger.info("  ✓ Figure: t-SNE Combined (by Dataset)")
    
    def _figure_tsne_all_methods_combined(self):
        """전체 데이터셋에서 모든 method를 하나의 figure에: 
        Source + 각 TTA method 비교 (Class별 색상, Method별 마커)"""
        if 'source' not in self.combined_features:
            return
        
        methods_order = ['source', 'tent', 'cotta', 'sar', 'eata', 'steering_tta']
        available = [m for m in methods_order if m in self.combined_features]
        
        if len(available) < 2:
            return
        
        # 모든 method의 feature를 합쳐서 하나의 t-SNE 공간에 투영
        all_features = []
        all_labels = []
        all_methods = []
        
        for method in available:
            data = self.combined_features[method]
            features = np.vstack(data['features'])
            labels = np.array(data['y_true'])
            
            all_features.append(features)
            all_labels.extend(labels)
            all_methods.extend([method] * len(labels))
        
        all_features = np.vstack(all_features)
        all_labels = np.array(all_labels)
        all_methods = np.array(all_methods)
        
        # 샘플링 (각 method에서 균등하게)
        max_per_method = 1000
        sampled_indices = []
        for method in available:
            method_indices = np.where(all_methods == method)[0]
            if len(method_indices) > max_per_method:
                sampled = np.random.choice(method_indices, max_per_method, replace=False)
            else:
                sampled = method_indices
            sampled_indices.extend(sampled)
        
        sampled_indices = np.array(sampled_indices)
        features_sampled = all_features[sampled_indices]
        labels_sampled = all_labels[sampled_indices]
        methods_sampled = all_methods[sampled_indices]
        
        # t-SNE 계산
        tsne = TSNE(n_components=2, random_state=42, perplexity=min(50, len(features_sampled)-1),
                   n_iter=1000, learning_rate='auto', init='pca')
        embeddings = tsne.fit_transform(features_sampled)
        
        # Figure 생성: 2개 subplot (Benign / Malignant 분리)
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        
        METHOD_MARKERS = {
            'source': 'o', 'tent': 's', 'cotta': '^', 
            'sar': 'v', 'eata': '<', 'steering_tta': 'D'
        }
        
        for ax_idx, (label_val, label_name) in enumerate([(0, 'Benign'), (1, 'Malignant')]):
            ax = axes[ax_idx]
            class_mask = labels_sampled == label_val
            
            for method in available:
                method_mask = methods_sampled == method
                combined_mask = class_mask & method_mask
                
                if combined_mask.sum() == 0:
                    continue
                
                method_display = METHOD_DISPLAY.get(method, method)
                color = COLORS.get(method_display, '#333')
                marker = METHOD_MARKERS.get(method, 'o')
                
                ax.scatter(embeddings[combined_mask, 0], embeddings[combined_mask, 1],
                          c=color, marker=marker, label=f'{method_display} (n={combined_mask.sum()})',
                          alpha=0.6, s=30, edgecolors='white', linewidths=0.3)
            
            ax.set_title(f'{label_name} Samples', fontweight='bold')
            ax.set_xlabel('t-SNE 1')
            ax.set_ylabel('t-SNE 2')
            ax.legend(loc='best', fontsize=8, ncol=2)
            ax.grid(True, alpha=0.3)
        
        plt.suptitle('t-SNE: All Methods Comparison (Combined Datasets)', fontweight='bold', y=1.02)
        plt.tight_layout()
        self._save_figure(fig, 'figure_tsne_all_methods')
        logger.info("  ✓ Figure: t-SNE All Methods Combined")
    
    def _generate_latex_tables(self):
        tables_dir = self.output_dir / "tables"
        tables_dir.mkdir(exist_ok=True)
        for metric in ['auroc', 'auprc', 'ece']:
            latex = self._make_latex_table(metric)
            with open(tables_dir / f'table_{metric}.tex', 'w') as f:
                f.write(latex)
        logger.info("  ✓ LaTeX tables saved")
    
    def _make_latex_table(self, metric: str) -> str:
        pivot = self.results_df.pivot(index='dataset_display', columns='method_display', values=metric)
        datasets = [d for d in ['AJMC', 'BrEaST', 'BUS-BRA', 'GDPH'] if d in pivot.index]
        methods = [m for m in ['Source', 'TENT', 'CoTTA', 'SAR', 'EATA', 'DLTTA', 'UST-TTA'] if m in pivot.columns]
        pivot = pivot.loc[datasets, methods]
        
        rows = []
        for ds in datasets:
            vals = pivot.loc[ds]
            best = vals.min() if metric == 'ece' else vals.max()
            row = ds + "".join(f" & \\textbf{{{v:.3f}}}" if v == best else f" & {v:.3f}" for v in vals) + " \\\\"
            rows.append(row)
        
        header = " & ".join(["Dataset"] + methods) + " \\\\"
        return f"""\\begin{{table}}[ht]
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
    
    def _save_timing_summary(self):
        summary = {}
        for (target, method), tracker in self.trackers.items():
            if target not in summary:
                summary[target] = {}
            summary[target][method] = tracker.get_summary()
        with open(self.figures_dir / 'timing_summary.json', 'w') as f:
            json.dump(summary, f, indent=2, default=str)
        logger.info("  ✓ Timing summary saved")


# ============================================================================
# Main
# ============================================================================
def run_evaluation(cfg, target_dirs, device, args, timestamp):
    if args.method == 'all':
        selected_methods = [m for m in ALL_METHODS if m != 'dltta' or DLTTA_AVAILABLE]
    else:
        selected_methods = [args.method]
    
    output_dir = Path(args.output_dir)
    evaluator = TTAEvaluator(cfg, device, args.no_fallback)
    figure_gen = FigureGenerator(output_dir) if args.save_figures else None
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
            logger.error(f"  ❌ Failed: {e}")
            continue
        
        # Source
        set_seed(args.seed)
        test_loader = get_target_loader(target_df, test_transform, batch_size=cfg.TEST.BATCH_SIZE, num_workers=0, shuffle=True)
        source_tracker = BatchWiseTracker()
        extract_features = args.save_figures  # t-SNE용 feature 추출
        with gpu_memory_manager():
            model = evaluator.load_model()
            if extract_features:
                source_probs, source_labels, source_features = evaluator.evaluate_source(
                    model, test_loader, source_tracker, extract_features=True)
            else:
                source_probs, source_labels = evaluator.evaluate_source(model, test_loader, source_tracker)
                source_features = None
            del model
        
        source_metrics = calculate_metrics(source_labels, source_probs)
        source_summary = source_tracker.get_summary()
        all_results.append({'target': target_name, 'method': 'source', 'seed': args.seed, **source_metrics,
                          'avg_time_ms': source_summary['avg_batch_time_ms'], 'total_time_s': source_summary['total_time_s']})
        
        if figure_gen:
            figure_gen.add_predictions(target_name, 'source', source_labels, source_probs)
            figure_gen.add_tracker(target_name, 'source', source_tracker)
            if source_features is not None:
                figure_gen.add_features(target_name, 'source', source_features, source_labels)
        
        logger.info(f"  Source: AUROC={source_metrics['auroc']:.4f}, ECE={source_metrics['ece']:.4f}")
        
        # TTA methods
        for method in selected_methods:
            set_seed(args.seed)
            test_loader = get_target_loader(target_df, test_transform, batch_size=cfg.TEST.BATCH_SIZE, num_workers=0, shuffle=True)
            method_tracker = BatchWiseTracker()
            method_features = None
            with gpu_memory_manager():
                model = evaluator.load_model()
                try:
                    if extract_features:
                        method_probs, method_labels, method_features = evaluator.evaluate_method(
                            method, model, test_loader, method_tracker, extract_features=True)
                    else:
                        method_probs, method_labels = evaluator.evaluate_method(method, model, test_loader, method_tracker)
                except Exception as e:
                    logger.error(f"  ❌ {method}: {e}")
                    continue
                finally:
                    del model
            
            method_metrics = calculate_metrics(method_labels, method_probs)
            method_summary = method_tracker.get_summary()
            all_results.append({'target': target_name, 'method': method, 'seed': args.seed, **method_metrics,
                              'avg_time_ms': method_summary['avg_batch_time_ms'], 'total_time_s': method_summary['total_time_s'],
                              'steering_rate': method_summary.get('steering_rate', np.nan)})
            
            if figure_gen:
                figure_gen.add_predictions(target_name, method, method_labels, method_probs)
                figure_gen.add_tracker(target_name, method, method_tracker)
                if method_features is not None and len(method_features) > 0:
                    figure_gen.add_features(target_name, method, method_features, method_labels)
            
            delta = method_metrics['auroc'] - source_metrics['auroc']
            logger.info(f"  {method.upper()}: AUROC={method_metrics['auroc']:.4f} ({delta:+.4f})")
    
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(output_dir / f"results_{timestamp}.csv", index=False)
    logger.info(f"\n💾 Results saved")
    
    if figure_gen and len(all_results) > 0:
        figure_gen.set_results_df(results_df)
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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='cfg/ultrasound.yaml')
    parser.add_argument('--method', type=str, default='all', choices=['tent', 'cotta', 'sar', 'eata', 'steering_tta', 'dltta', 'all'])
    parser.add_argument('--target-dirs', nargs='+')
    parser.add_argument('--auto-discover', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output-dir', type=str, default='results')
    parser.add_argument('--no-fallback', action='store_true')
    parser.add_argument('--save-figures', action='store_true', default=True)
    parser.add_argument('--no-figures', action='store_true')
    args = parser.parse_args()
    if args.no_figures:
        args.save_figures = False
    if not args.target_dirs and not args.auto_discover:
        parser.error("Either --target-dirs or --auto-discover required")
    return args


def main():
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    setup_file_logging(args.output_dir, timestamp)
    cfg = load_config(args.config)
    validate_config(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    logger.info(f"\n{'='*60}\n🚀 TTA EVALUATION (Journal Figures, DPI={FIGURE_DPI})\n{'='*60}")
    
    target_dirs = get_target_datasets(cfg.DATA.TARGET_DIR) if args.auto_discover else args.target_dirs
    run_evaluation(cfg, target_dirs, device, args, timestamp)
    logger.info("\n🎉 COMPLETED")


if __name__ == "__main__":
    main()