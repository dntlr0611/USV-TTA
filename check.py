# experiments/batch_level_decision.py

import argparse
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from datetime import datetime
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
import logging
import gc
from typing import Dict, List, Optional, Tuple

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils.config import load_config
from utils.seed import set_seed
from dataset.dataframe import create_test_df
from dataset.data_loader import get_target_loader
from utils.transform import get_test_transform
from models.medical_model import BinaryClassificationModel

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)


# ============================================================
# Batch-level Steering Applicability Metrics
# ============================================================

class SteeringApplicabilityAnalyzer:
    """Batch 통계로 steering 적용 여부를 결정하는 지표 계산"""
    
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.model.eval()
        
        self.source_bn_stats = self._extract_bn_statistics()
        self.bn_layer_names = list(self.source_bn_stats.keys())
        self.steering_layers = [n for n in self.bn_layer_names if 'layer3' in n or 'layer4' in n]
        
        if not self.steering_layers:
            self.steering_layers = self.bn_layer_names[len(self.bn_layer_names)//2:]
    
    def _extract_bn_statistics(self) -> Dict:
        bn_stats = {}
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
                mean = module.running_mean.clone().detach().to(self.device)
                var = module.running_var.clone().detach().to(self.device)
                std = torch.sqrt(var + 1e-5)
                bn_stats[name] = {'mean': mean, 'std': std}
        return bn_stats
    
    def _get_activations(self, batch: torch.Tensor) -> Dict[str, torch.Tensor]:
        acts = {}
        hooks = []
        
        def make_hook(name):
            def hook(m, inp, out):
                acts[name] = out.detach().mean(dim=[2, 3]) if out.dim() == 4 else out.detach()
            return hook
        
        for name in self.steering_layers:
            for n, module in self.model.named_modules():
                if n == name:
                    hooks.append(module.register_forward_hook(make_hook(name)))
                    break
        
        with torch.no_grad():
            self.model(batch)
        
        for h in hooks:
            h.remove()
        return acts
    
    def compute_metrics(self, loader) -> Dict[str, float]:
        """전체 데이터셋에 대한 applicability metrics 계산"""
        
        all_sample_cosine_dists = []  # Per-sample average cosine distance
        all_predictions = []
        all_confidences = []
        all_activations = {name: [] for name in self.steering_layers}
        
        for batch in loader:
            images = batch['image'].to(self.device)
            
            with torch.no_grad():
                outputs = self.model(images)
                probs = torch.sigmoid(outputs).squeeze(-1)
                if probs.dim() == 0:
                    probs = probs.unsqueeze(0)
            
            activations = self._get_activations(images)
            
            # Per-sample cosine distances (average across layers)
            batch_dists = []
            for name, feat in activations.items():
                src_mean = self.source_bn_stats[name]['mean']
                dist = 1.0 - F.cosine_similarity(feat, src_mean.unsqueeze(0), dim=1)
                batch_dists.append(dist)
                all_activations[name].append(feat.cpu())
            
            # Average across layers for each sample
            avg_dist = torch.stack(batch_dists).mean(dim=0)
            all_sample_cosine_dists.extend(avg_dist.cpu().numpy().tolist())
            
            all_predictions.extend(probs.cpu().numpy().tolist())
            conf = torch.abs(probs - 0.5)
            all_confidences.extend(conf.cpu().numpy().tolist())
        
        cosine_dists = np.array(all_sample_cosine_dists)
        predictions = np.array(all_predictions)
        confidences = np.array(all_confidences)
        
        # Concatenate activations
        for name in self.steering_layers:
            all_activations[name] = torch.cat(all_activations[name], dim=0)
        
        # ============================================================
        # Compute Applicability Metrics
        # ============================================================
        
        metrics = {}
        
        # 1. Domain Shift Magnitude
        metrics['cosine_dist_mean'] = cosine_dists.mean()
        metrics['cosine_dist_std'] = cosine_dists.std()
        metrics['cosine_dist_range'] = cosine_dists.max() - cosine_dists.min()
        
        # 2. Prediction Uncertainty
        metrics['pred_confidence_mean'] = confidences.mean()
        metrics['pred_confidence_std'] = confidences.std()
        metrics['low_conf_ratio'] = (confidences < 0.2).mean()
        
        # 3. Prediction Distribution
        metrics['pred_mean'] = predictions.mean()
        metrics['pred_std'] = predictions.std()
        metrics['pred_entropy'] = -np.mean(predictions * np.log(predictions + 1e-8) + 
                                        (1 - predictions) * np.log(1 - predictions + 1e-8))
        
        # 4. Steering Vector Characteristics
        q30 = np.percentile(cosine_dists, 30)
        q70 = np.percentile(cosine_dists, 70)
        src_mask = cosine_dists <= q30
        tgt_mask = cosine_dists >= q70
        
        sv_magnitudes = []
        for name in self.steering_layers:
            acts = all_activations[name].numpy()
            if src_mask.sum() > 0 and tgt_mask.sum() > 0:
                src_mean = acts[src_mask].mean(axis=0)
                tgt_mean = acts[tgt_mask].mean(axis=0)
                sv = tgt_mean - src_mean
                sv_magnitudes.append(np.linalg.norm(sv))
        
        metrics['sv_magnitude_mean'] = np.mean(sv_magnitudes) if sv_magnitudes else 0
        metrics['sv_magnitude_std'] = np.std(sv_magnitudes) if sv_magnitudes else 0
        
        # 5. Distribution Separation
        metrics['quantile_gap'] = q70 - q30
        metrics['iqr_ratio'] = (q70 - q30) / (cosine_dists.std() + 1e-8)
        
        # 6. Combined Applicability Scores
        metrics['applicability_v1'] = (
            metrics['cosine_dist_mean'] * (1 - metrics['pred_confidence_mean'])
        )
        metrics['applicability_v2'] = (
            metrics['sv_magnitude_mean'] * metrics['low_conf_ratio']
        )
        metrics['applicability_v3'] = (
            metrics['pred_entropy'] * metrics['cosine_dist_mean']
        )
        metrics['applicability_v4'] = (
            metrics['cosine_dist_range'] * metrics['pred_std']
        )
        
        return metrics


class BatchLevelSteeringTTA:
    """Batch-level decision으로 steering 적용 여부 결정"""
    
    def __init__(self, model, device, apply_steering: bool = True):
        self.model = model
        self.device = device
        self.apply_steering = apply_steering
        
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False
        
        self.source_bn_stats = self._extract_bn_statistics()
        self.bn_layer_names = list(self.source_bn_stats.keys())
        self.steering_layers = [n for n in self.bn_layer_names if 'layer3' in n or 'layer4' in n]
        
        if not self.steering_layers:
            self.steering_layers = self.bn_layer_names[len(self.bn_layer_names)//2:]
        
        self.steering_strength = 0.4
        self.quantile_low = 0.3
        self.quantile_high = 0.7
        self.ema_momentum = 0.9
        self.ema_steering_vectors = None
    
    def _extract_bn_statistics(self) -> Dict:
        bn_stats = {}
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
                mean = module.running_mean.clone().detach().to(self.device)
                var = module.running_var.clone().detach().to(self.device)
                std = torch.sqrt(var + 1e-5)
                bn_stats[name] = {'mean': mean, 'std': std}
        return bn_stats
    
    def _get_activations(self, batch: torch.Tensor) -> Dict[str, torch.Tensor]:
        acts = {}
        hooks = []
        
        def make_hook(name):
            def hook(m, inp, out):
                acts[name] = out.detach().mean(dim=[2, 3]) if out.dim() == 4 else out.detach()
            return hook
        
        for name in self.steering_layers:
            for n, module in self.model.named_modules():
                if n == name:
                    hooks.append(module.register_forward_hook(make_hook(name)))
                    break
        
        with torch.no_grad():
            self.model(batch)
        
        for h in hooks:
            h.remove()
        return acts
    
    def _compute_uncertainty(self, activations: Dict[str, torch.Tensor]) -> torch.Tensor:
        all_distances = []
        for name, feat in activations.items():
            src_mean = self.source_bn_stats[name]['mean']
            dist = 1.0 - F.cosine_similarity(feat, src_mean.unsqueeze(0), dim=1)
            all_distances.append(dist)
        
        all_dists = torch.stack(all_distances)
        global_scale = all_dists.flatten().median().item()
        
        scores = []
        for dist in all_distances:
            shift_score = torch.sigmoid((dist - global_scale) / 0.5)
            scores.append(shift_score)
        
        return torch.stack(scores).mean(dim=0)
    
    def _compute_steering_vectors(self, activations, uncertainty):
        src_mask = uncertainty <= torch.quantile(uncertainty, self.quantile_low)
        tgt_mask = uncertainty >= torch.quantile(uncertainty, self.quantile_high)
        
        if src_mask.sum() < 2 or tgt_mask.sum() < 2:
            return None
        
        sv = {}
        for name, act in activations.items():
            sv[name] = act[tgt_mask].mean(dim=0) - act[src_mask].mean(dim=0)
        return sv
    
    def _update_ema(self, current_sv):
        if current_sv is None:
            return self.ema_steering_vectors
        
        if self.ema_steering_vectors is None:
            self.ema_steering_vectors = {k: v.clone() for k, v in current_sv.items()}
        else:
            for k in current_sv:
                self.ema_steering_vectors[k] = (
                    self.ema_momentum * self.ema_steering_vectors[k] +
                    (1 - self.ema_momentum) * current_sv[k]
                )
        return self.ema_steering_vectors
    
    def _apply_steering(self, batch, sv):
        if sv is None or not self.apply_steering:
            with torch.no_grad():
                return self.model(batch)
        
        hooks = []
        
        def make_hook(s_vec, idx):
            def hook(m, inp, out):
                if s_vec is None:
                    return out
                eff_str = self.steering_strength * max(1.0 - idx * 0.05, 0.7)
                r_hat = F.normalize(s_vec, p=2, dim=0, eps=1e-8)
                
                if out.dim() == 4:
                    r_hat_4d = r_hat.view(1, -1, 1, 1)
                    proj = (out * r_hat_4d).sum(dim=1, keepdim=True)
                    out = out - eff_str * proj * r_hat_4d
                else:
                    proj = (out * r_hat).sum(dim=1, keepdim=True)
                    out = out - eff_str * proj * r_hat
                return out
            return hook
        
        for idx, name in enumerate(self.steering_layers):
            for n, module in self.model.named_modules():
                if n == name:
                    hooks.append(module.register_forward_hook(make_hook(sv.get(name), idx)))
                    break
        
        with torch.no_grad():
            output = self.model(batch)
        
        for h in hooks:
            h.remove()
        
        return output
    
    def adapt_batch(self, batch: torch.Tensor) -> torch.Tensor:
        batch = batch.to(self.device)
        
        if not self.apply_steering:
            with torch.no_grad():
                return self.model(batch)
        
        activations = self._get_activations(batch)
        uncertainty = self._compute_uncertainty(activations)
        
        current_sv = self._compute_steering_vectors(activations, uncertainty)
        ema_sv = self._update_ema(current_sv)
        
        return self._apply_steering(batch, ema_sv)
    
    def reset(self):
        self.ema_steering_vectors = None


def clear_memory():
    gc.collect()
    torch.cuda.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def run_with_decision(cfg, target_dir: str, device, apply_steering: bool) -> Tuple[Dict, np.ndarray, np.ndarray]:
    """Steering 적용/미적용으로 평가"""
    target_name = Path(target_dir).name
    
    test_df = create_test_df(target_dir)
    transform = get_test_transform(image_size=cfg.DATA.IMG_SIZE)
    loader = get_target_loader(
        test_df, transform,
        batch_size=getattr(cfg.TEST, 'BATCH_SIZE', 32),
        num_workers=0, shuffle=False
    )
    
    model = BinaryClassificationModel(
        model_name=getattr(cfg.MODEL, 'ARCH', 'resnet50'),
        num_classes=getattr(cfg.DATA, 'NUM_CLASSES', 1),
        pretrained=False,
        checkpoint_path=getattr(cfg.MODEL, 'CHECKPOINT', None)
    ).to(device)
    
    tta = BatchLevelSteeringTTA(model, device, apply_steering=apply_steering)
    
    all_probs, all_labels = [], []
    
    for batch in loader:
        images = batch['image'].to(device)
        labels = batch['label']
        
        outputs = tta.adapt_batch(images)
        probs = torch.sigmoid(outputs).squeeze(-1)
        if probs.dim() == 0:
            probs = probs.unsqueeze(0)
        
        all_probs.extend(probs.cpu().numpy().flatten().tolist())
        all_labels.extend(labels.numpy().flatten().tolist())
    
    probs = np.array(all_probs)
    labels = np.array(all_labels)
    preds = (probs > 0.5).astype(int)
    
    del model, tta
    clear_memory()
    
    return {
        'target': target_name,
        'apply_steering': apply_steering,
        'auroc': roc_auc_score(labels, probs),
        'f1': f1_score(labels, preds),
        'accuracy': accuracy_score(labels, preds),
    }, probs, labels


def compute_applicability_metrics(cfg, target_dir: str, device) -> Dict:
    """데이터셋의 applicability metrics 계산"""
    target_name = Path(target_dir).name
    
    test_df = create_test_df(target_dir)
    transform = get_test_transform(image_size=cfg.DATA.IMG_SIZE)
    loader = get_target_loader(
        test_df, transform,
        batch_size=getattr(cfg.TEST, 'BATCH_SIZE', 32),
        num_workers=0, shuffle=False
    )
    
    model = BinaryClassificationModel(
        model_name=getattr(cfg.MODEL, 'ARCH', 'resnet50'),
        num_classes=getattr(cfg.DATA, 'NUM_CLASSES', 1),
        pretrained=False,
        checkpoint_path=getattr(cfg.MODEL, 'CHECKPOINT', None)
    ).to(device)
    
    analyzer = SteeringApplicabilityAnalyzer(model, device)
    metrics = analyzer.compute_metrics(loader)
    metrics['target'] = target_name
    
    del model, analyzer
    clear_memory()
    
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='cfg/ultrasound.yaml')
    parser.add_argument('--auto-discover', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output-dir', type=str, default='results/batch_level_decision')
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    cfg = load_config(args.config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    clear_memory()
    
    if args.auto_discover:
        base = Path(getattr(cfg.DATA, 'TARGET_DIR', './data/target'))
        target_dirs = sorted([str(d) for d in base.iterdir() 
                              if d.is_dir() and not d.name.startswith('.')])
    else:
        target_dirs = []
    
    logger.info("=" * 90)
    logger.info("BATCH-LEVEL STEERING DECISION EXPERIMENT")
    logger.info("=" * 90)
    
    # ============================================================
    # Phase 1: Compute Applicability Metrics for each dataset
    # ============================================================
    
    logger.info("\n" + "=" * 90)
    logger.info("PHASE 1: Computing Applicability Metrics")
    logger.info("=" * 90)
    
    all_metrics = []
    
    for target_dir in target_dirs:
        target_name = Path(target_dir).name
        logger.info(f"\nAnalyzing: {target_name}")
        
        set_seed(args.seed)
        metrics = compute_applicability_metrics(cfg, target_dir, device)
        all_metrics.append(metrics)
        
        logger.info(f"  cosine_dist_mean: {metrics['cosine_dist_mean']:.4f}")
        logger.info(f"  pred_confidence_mean: {metrics['pred_confidence_mean']:.4f}")
        logger.info(f"  sv_magnitude_mean: {metrics['sv_magnitude_mean']:.4f}")
        logger.info(f"  applicability_v1: {metrics['applicability_v1']:.4f}")
    
    metrics_df = pd.DataFrame(all_metrics)
    
    # ============================================================
    # Phase 2: Evaluate with and without steering
    # ============================================================
    
    logger.info("\n" + "=" * 90)
    logger.info("PHASE 2: Evaluating Steering Effect")
    logger.info("=" * 90)
    
    results = []
    
    for target_dir in target_dirs:
        target_name = Path(target_dir).name
        logger.info(f"\nEvaluating: {target_name}")
        
        # Without steering (Source)
        set_seed(args.seed)
        result_no, _, _ = run_with_decision(cfg, target_dir, device, apply_steering=False)
        results.append(result_no)
        logger.info(f"  No steering: {result_no['auroc']:.4f}")
        
        # With steering
        set_seed(args.seed)
        result_yes, _, _ = run_with_decision(cfg, target_dir, device, apply_steering=True)
        results.append(result_yes)
        
        delta = result_yes['auroc'] - result_no['auroc']
        sign = '+' if delta >= 0 else ''
        logger.info(f"  With steering: {result_yes['auroc']:.4f} ({sign}{delta:.4f})")
    
    results_df = pd.DataFrame(results)
    
    # ============================================================
    # Phase 3: Find Best Decision Metric
    # ============================================================
    
    logger.info("\n" + "=" * 90)
    logger.info("PHASE 3: Finding Best Decision Metric")
    logger.info("=" * 90)
    
    # Compute steering benefit for each dataset
    steering_benefit = {}
    for target_dir in target_dirs:
        target_name = Path(target_dir).name
        no_steer = results_df[(results_df['target'] == target_name) & 
                              (results_df['apply_steering'] == False)]['auroc'].values[0]
        with_steer = results_df[(results_df['target'] == target_name) & 
                                (results_df['apply_steering'] == True)]['auroc'].values[0]
        steering_benefit[target_name] = with_steer - no_steer
    
    metrics_df['steering_benefit'] = metrics_df['target'].map(steering_benefit)
    metrics_df['should_apply'] = metrics_df['steering_benefit'] > 0
    
    logger.info("\nSteering Benefit per Dataset:")
    logger.info("-" * 60)
    for _, row in metrics_df.iterrows():
        benefit = row['steering_benefit']
        sign = '+' if benefit >= 0 else ''
        decision = "✅ APPLY" if benefit > 0 else "❌ SKIP"
        logger.info(f"  {row['target']:<12}: {sign}{benefit:.4f} → {decision}")
    
    # Find metrics that correlate with steering benefit
    logger.info("\n" + "-" * 60)
    logger.info("Correlation with Steering Benefit:")
    logger.info("-" * 60)
    
    metric_cols = [c for c in metrics_df.columns 
                   if c not in ['target', 'steering_benefit', 'should_apply']]
    
    correlations = []
    for col in metric_cols:
        corr = metrics_df[col].corr(metrics_df['steering_benefit'])
        correlations.append((col, corr))
        logger.info(f"  {col:<25}: {corr:+.4f}")
    
    correlations.sort(key=lambda x: abs(x[1]), reverse=True)
    
    logger.info("\n" + "-" * 60)
    logger.info("Top 5 Correlated Metrics:")
    logger.info("-" * 60)
    for col, corr in correlations[:5]:
        logger.info(f"  {col:<25}: {corr:+.4f}")
    
    # ============================================================
    # Phase 4: Test Decision Rules
    # ============================================================
    
    logger.info("\n" + "=" * 90)
    logger.info("PHASE 4: Testing Decision Rules")
    logger.info("=" * 90)
    
    # Test various decision rules
    decision_rules = []
    
    # Rule 1: Based on best correlated metric
    best_metric = correlations[0][0]
    for percentile in [25, 50, 75]:
        threshold = np.percentile(metrics_df[best_metric], percentile)
        # If positive correlation, apply when metric > threshold
        # If negative correlation, apply when metric < threshold
        if correlations[0][1] > 0:
            decisions = metrics_df[best_metric] > threshold
        else:
            decisions = metrics_df[best_metric] < threshold
        
        correct = (decisions == metrics_df['should_apply']).sum()
        total = len(metrics_df)
        
        decision_rules.append({
            'rule': f'{best_metric} (p{percentile})',
            'threshold': threshold,
            'accuracy': correct / total,
            'decisions': decisions.tolist(),
        })
    
    # Rule 2: Based on multiple metrics
    for app_metric in ['applicability_v1', 'applicability_v2', 'applicability_v3', 'applicability_v4']:
        median_val = metrics_df[app_metric].median()
        decisions = metrics_df[app_metric] > median_val
        correct = (decisions == metrics_df['should_apply']).sum()
        
        decision_rules.append({
            'rule': f'{app_metric} > median',
            'threshold': median_val,
            'accuracy': correct / len(metrics_df),
            'decisions': decisions.tolist(),
        })
    
    # Rule 3: Low confidence ratio
    median_low_conf = metrics_df['low_conf_ratio'].median()
    decisions = metrics_df['low_conf_ratio'] > median_low_conf
    correct = (decisions == metrics_df['should_apply']).sum()
    decision_rules.append({
        'rule': 'low_conf_ratio > median',
        'threshold': median_low_conf,
        'accuracy': correct / len(metrics_df),
        'decisions': decisions.tolist(),
    })
    
    # Rule 4: Prediction entropy
    median_entropy = metrics_df['pred_entropy'].median()
    decisions = metrics_df['pred_entropy'] > median_entropy
    correct = (decisions == metrics_df['should_apply']).sum()
    decision_rules.append({
        'rule': 'pred_entropy > median',
        'threshold': median_entropy,
        'accuracy': correct / len(metrics_df),
        'decisions': decisions.tolist(),
    })
    
    logger.info("\nDecision Rule Performance:")
    logger.info("-" * 80)
    logger.info(f"{'Rule':<40} {'Threshold':<12} {'Accuracy':<10}")
    logger.info("-" * 80)
    
    for rule in sorted(decision_rules, key=lambda x: x['accuracy'], reverse=True):
        logger.info(f"{rule['rule']:<40} {rule['threshold']:<12.4f} {rule['accuracy']*100:<9.1f}%")
    
    # ============================================================
    # Phase 5: Simulate Best Decision Rule
    # ============================================================
    
    logger.info("\n" + "=" * 90)
    logger.info("PHASE 5: Simulating with Best Decision Rule")
    logger.info("=" * 90)
    
    best_rule = max(decision_rules, key=lambda x: x['accuracy'])
    logger.info(f"\nBest Rule: {best_rule['rule']}")
    logger.info(f"Decision Accuracy: {best_rule['accuracy']*100:.1f}%")
    
    # Compute expected AUROC with this rule
    expected_results = []
    for i, row in metrics_df.iterrows():
        target = row['target']
        decision = best_rule['decisions'][i]
        
        no_steer = results_df[(results_df['target'] == target) & 
                              (results_df['apply_steering'] == False)]['auroc'].values[0]
        with_steer = results_df[(results_df['target'] == target) & 
                                (results_df['apply_steering'] == True)]['auroc'].values[0]
        
        selected_auroc = with_steer if decision else no_steer
        optimal_auroc = max(no_steer, with_steer)
        
        expected_results.append({
            'target': target,
            'decision': 'APPLY' if decision else 'SKIP',
            'ground_truth': 'APPLY' if row['should_apply'] else 'SKIP',
            'correct': decision == row['should_apply'],
            'selected_auroc': selected_auroc,
            'optimal_auroc': optimal_auroc,
            'no_steer_auroc': no_steer,
            'with_steer_auroc': with_steer,
        })
    
    expected_df = pd.DataFrame(expected_results)
    
    logger.info("\nPer-Dataset Results with Best Rule:")
    logger.info("-" * 100)
    logger.info(f"{'Target':<12} {'Decision':<10} {'Truth':<10} {'Correct':<10} {'Selected':<12} {'Optimal':<12} {'Gap':<10}")
    logger.info("-" * 100)
    
    for _, row in expected_df.iterrows():
        gap = row['selected_auroc'] - row['optimal_auroc']
        correct_mark = "✅" if row['correct'] else "❌"
        logger.info(f"{row['target']:<12} {row['decision']:<10} {row['ground_truth']:<10} {correct_mark:<10} "
                   f"{row['selected_auroc']:.4f}       {row['optimal_auroc']:.4f}       {gap:+.4f}")
    
    # Summary
    avg_selected = expected_df['selected_auroc'].mean()
    avg_optimal = expected_df['optimal_auroc'].mean()
    avg_no_steer = expected_df['no_steer_auroc'].mean()
    avg_with_steer = expected_df['with_steer_auroc'].mean()
    
    logger.info("\n" + "=" * 90)
    logger.info("FINAL SUMMARY")
    logger.info("=" * 90)
    logger.info(f"\nAlways No Steering:     {avg_no_steer:.4f}")
    logger.info(f"Always With Steering:   {avg_with_steer:.4f}")
    logger.info(f"Optimal (Oracle):       {avg_optimal:.4f}")
    logger.info(f"With Decision Rule:     {avg_selected:.4f}")
    logger.info(f"\nGap to Optimal:         {avg_selected - avg_optimal:+.4f}")
    logger.info(f"Improvement vs Always:  {avg_selected - avg_with_steer:+.4f}")
    
    # Save results
    metrics_df.to_csv(output_dir / f'applicability_metrics_{timestamp}.csv', index=False)
    results_df.to_csv(output_dir / f'steering_results_{timestamp}.csv', index=False)
    expected_df.to_csv(output_dir / f'decision_simulation_{timestamp}.csv', index=False)
    
    logger.info(f"\n💾 Results saved to {output_dir}")


if __name__ == "__main__":
    main()