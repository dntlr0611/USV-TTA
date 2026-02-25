"""
BI-RADS 4a, 4b, 4c 전용 TTA Method 비교
기존 birad_calibration_auroc.py 구조 기반
"""

import argparse
import os
import sys
import torch
import numpy as np
import pandas as pd
from pathlib import Path
import logging
from sklearn.metrics import brier_score_loss, roc_auc_score
from collections import Counter
import gc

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

# TTA Methods
from methods.ust import UncertaintySteeringVectorTTA
from methods import TENT, COTTA, SAR, EATA

try:
    from methods.dltta import DLTTA
    DLTTA_AVAILABLE = True
except ImportError:
    DLTTA_AVAILABLE = False

from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)


def setup_logging(output_dir):
    """파일 로깅 설정"""
    log_dir = Path(output_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"birad_4abc_{timestamp}.log"
    
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))
    logger.addHandler(file_handler)
    
    return log_file

METHOD_DISPLAY = {
    'source': 'Source', 'tent': 'TENT', 'cotta': 'CoTTA',
    'sar': 'SAR', 'eata': 'EATA', 'dltta': 'DLTTA', 'steering_tta': 'UST-TTA'
}

TARGET_BIRADS = ['4a', '4b', '4c']


def compute_ece(labels, probs, n_bins=10):
    n_samples = len(labels)
    if n_samples < 20:
        return None
    
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    
    for i in range(n_bins):
        in_bin = (probs >= bin_boundaries[i]) & (probs < bin_boundaries[i+1])
        if in_bin.sum() > 0:
            bin_acc = labels[in_bin].mean()
            bin_conf = probs[in_bin].mean()
            ece += (in_bin.sum() / n_samples) * abs(bin_acc - bin_conf)
    
    return float(ece)


def check_class_distribution(labels):
    unique_classes = np.unique(labels)
    class_counts = Counter(labels.tolist())
    return {
        'unique_classes': unique_classes.tolist(),
        'class_counts': dict(class_counts),
        'is_single_class': len(unique_classes) == 1,
    }


def compute_metrics(labels, probs):
    labels = np.array(labels)
    probs = np.array(probs)
    
    metrics = {
        'n_samples': len(labels),
        'n_benign': int((labels == 0).sum()),
        'n_malignant': int((labels == 1).sum()),
    }
    
    try:
        metrics['brier'] = float(brier_score_loss(labels, probs))
    except:
        metrics['brier'] = None
    
    if len(np.unique(labels)) >= 2:
        try:
            metrics['auroc'] = float(roc_auc_score(labels, probs))
        except:
            metrics['auroc'] = None
    else:
        metrics['auroc'] = None
    
    metrics['ece'] = compute_ece(labels, probs)
    
    return metrics


def bootstrap_compare_brier(labels, probs_a, probs_b, n_bootstrap=1000, seed=42):
    np.random.seed(seed)
    labels = np.array(labels)
    probs_a = np.array(probs_a)
    probs_b = np.array(probs_b)
    n = len(labels)
    
    diffs = []
    for _ in range(n_bootstrap):
        idx = np.random.choice(n, size=n, replace=True)
        try:
            score_a = brier_score_loss(labels[idx], probs_a[idx])
            score_b = brier_score_loss(labels[idx], probs_b[idx])
            diffs.append(score_b - score_a)
        except:
            continue
    
    if len(diffs) < n_bootstrap * 0.5:
        return None
    
    diffs = np.array(diffs)
    n_pos = np.sum(diffs > 0)
    n_neg = np.sum(diffs < 0)
    p_lower = (n_neg + 1) / (len(diffs) + 1)
    p_upper = (n_pos + 1) / (len(diffs) + 1)
    p_value = 2 * min(p_lower, p_upper)
    
    return {
        'diff': float(np.mean(diffs)),
        'ci_lower': float(np.percentile(diffs, 2.5)),
        'ci_upper': float(np.percentile(diffs, 97.5)),
        'p_value': float(np.clip(p_value, 0, 1)),
        'significant': not (np.percentile(diffs, 2.5) <= 0 <= np.percentile(diffs, 97.5))
    }


def evaluate_birad(birad_dir, cfg, device, method_name='source', seed=42):
    """
    단일 BI-RADS + 단일 Method 평가
    기존 birad_calibration_auroc.py의 evaluate_birad 구조 유지
    """
    set_seed(seed)
    
    df = create_test_df(birad_dir)
    if len(df) == 0:
        return None, None
    
    test_transform = get_test_transform(image_size=cfg.DATA.IMG_SIZE)
    
    # shuffle=True, drop_last=True (마지막 불완전 배치 제거)
    loader = get_target_loader(
        df, test_transform,
        batch_size=cfg.TEST.BATCH_SIZE,
        num_workers=0,
        shuffle=True,
        drop_last=True
    )
    
    # 모델 로드
    model = BinaryClassificationModel(
        model_name=cfg.MODEL.ARCH,
        num_classes=cfg.DATA.NUM_CLASSES,
        checkpoint_path=cfg.MODEL.CHECKPOINT
    ).to(device)
    
    # TTA method 생성
    tta_method = None
    if method_name == 'steering_tta':
        tta_method = UncertaintySteeringVectorTTA(cfg, model, cfg.DATA.NUM_CLASSES)
    elif method_name == 'tent':
        tta_method = TENT(cfg, model, cfg.DATA.NUM_CLASSES)
    elif method_name == 'cotta':
        tta_method = COTTA(cfg, model, cfg.DATA.NUM_CLASSES)
    elif method_name == 'sar':
        tta_method = SAR(cfg, model, cfg.DATA.NUM_CLASSES)
    elif method_name == 'eata':
        tta_method = EATA(cfg, model, cfg.DATA.NUM_CLASSES)
    elif method_name == 'dltta' and DLTTA_AVAILABLE:
        tta_method = DLTTA(cfg, model, cfg.DATA.NUM_CLASSES)
    
    # Source는 eval mode
    if method_name == 'source':
        model.eval()
    
    all_probs = []
    all_labels = []
    
    for batch in loader:
        images = batch['image'].to(device).float()  # ByteTensor → FloatTensor
        labels = batch['label'].to(device)
        
        # batch_size=1이면 TTA train mode에서 BatchNorm 에러 → eval mode로 처리
        if images.size(0) <= 1 and method_name not in ['source', 'steering_tta']:
            model.eval()
            with torch.no_grad():
                outputs = model(images)
        else:
            try:
                if method_name == 'source':
                    with torch.no_grad():
                        outputs = model(images)
                elif method_name == 'steering_tta':
                    outputs, _ = tta_method.adapt_batch(images)
                elif method_name == 'cotta':
                    outputs = tta_method.forward_and_adapt([images])
                    if outputs.size(0) > images.size(0):
                        outputs = outputs[-images.size(0):]
                elif method_name in ['eata', 'dltta']:
                    outputs = tta_method.forward_and_adapt(images)
                else:  # tent, sar
                    outputs = tta_method.forward_and_adapt([images])
            except Exception as e:
                # Fallback: eval mode로 처리
                model.eval()
                with torch.no_grad():
                    outputs = model(images)
        
        with torch.no_grad():
            probs = torch.sigmoid(outputs).squeeze(-1)
            if probs.dim() == 0:
                probs = probs.unsqueeze(0)
            all_probs.extend(probs.cpu().numpy().flatten().tolist())
            all_labels.extend(labels.cpu().numpy().flatten().tolist())
    
    # Cleanup
    del model
    if tta_method is not None:
        del tta_method
    torch.cuda.empty_cache()
    gc.collect()
    
    metrics = compute_metrics(all_labels, all_probs)
    raw_data = {'labels': np.array(all_labels), 'probs': np.array(all_probs)}
    
    return metrics, raw_data


def find_dataset_folders(base_dir):
    base_path = Path(base_dir)
    dataset_folders = {}
    for item in sorted(base_path.iterdir()):
        if item.is_dir():
            dataset_folders[item.name] = str(item)
    return dataset_folders


def find_birad_folders(base_dir):
    base_path = Path(base_dir)
    birad_folders = {}
    for item in sorted(base_path.iterdir()):
        if item.is_dir() and item.name.lower().startswith('birads_'):
            birad_grade = item.name.replace('birads_', '').replace('BIRADS_', '')
            birad_folders[birad_grade] = str(item)
    return birad_folders


def main():
    parser = argparse.ArgumentParser(description='BI-RADS 4a/4b/4c TTA Comparison')
    parser.add_argument('--config', type=str, default='cfg/ultrasound.yaml')
    parser.add_argument('--target-dir', type=str,
                       default='/data_local/code/tta_study/birad/birads_classification_all')
    parser.add_argument('--output', type=str, default='birad_4abc_comparison.csv')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n-bootstrap', type=int, default=1000)
    parser.add_argument('--skip-bootstrap', action='store_true')
    parser.add_argument('--methods', nargs='+', 
                       default=['source', 'tent', 'cotta', 'sar', 'eata', 'steering_tta'])
    args = parser.parse_args()
    
    if DLTTA_AVAILABLE and 'dltta' not in args.methods:
        args.methods.append('dltta')
    
    cfg = load_config(args.config)
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 로그 파일 설정
    output_path = Path(args.output)
    log_dir = output_path.parent if output_path.parent != Path('.') else Path('.')
    log_file = setup_logging(log_dir)
    
    logger.info("="*80)
    logger.info("🏥 BI-RADS 4a/4b/4c TTA Comparison")
    logger.info("="*80)
    logger.info(f"Log: {log_file}")
    logger.info(f"Target: {args.target_dir}")
    logger.info(f"Methods: {[METHOD_DISPLAY.get(m, m) for m in args.methods]}")
    logger.info(f"Target BI-RADS: {TARGET_BIRADS}")
    logger.info(f"Device: {device}")
    logger.info("")
    
    dataset_folders = find_dataset_folders(args.target_dir)
    if not dataset_folders:
        logger.error(f"❌ No datasets found: {args.target_dir}")
        return
    
    logger.info(f"Datasets: {list(dataset_folders.keys())}")
    
    all_results = []
    all_raw_data = {}
    
    for dataset_name, dataset_dir in dataset_folders.items():
        logger.info(f"\n{'='*60}")
        logger.info(f"📁 Dataset: {dataset_name}")
        logger.info(f"{'='*60}")
        
        birad_folders = find_birad_folders(dataset_dir)
        if not birad_folders:
            logger.warning(f"  No BI-RADS folders found")
            continue
        
        logger.info(f"  BI-RADS: {list(birad_folders.keys())}")
        
        for birad_grade, birad_dir in sorted(birad_folders.items()):
            # 4a, 4b, 4c만 처리
            if birad_grade not in TARGET_BIRADS:
                continue
            
            logger.info(f"\n  {'─'*40}")
            logger.info(f"  🔍 BI-RADS {birad_grade}")
            logger.info(f"  {'─'*40}")
            
            method_results = {}
            
            for method in args.methods:
                try:
                    metrics, raw_data = evaluate_birad(
                        birad_dir, cfg, device, method, args.seed
                    )
                except Exception as e:
                    logger.info(f"    {METHOD_DISPLAY.get(method, method):8s}... ❌ {e}")
                    continue
                
                if metrics is None:
                    logger.info(f"    {METHOD_DISPLAY.get(method, method):8s}... ⚠️ No data")
                    continue
                
                method_results[method] = metrics
                all_raw_data[(dataset_name, birad_grade, method)] = raw_data
                
                brier_str = f"Brier={metrics['brier']:.4f}" if metrics['brier'] else "Brier=N/A"
                auroc_str = f"AUROC={metrics['auroc']:.4f}" if metrics['auroc'] else "AUROC=N/A"
                logger.info(f"    {METHOD_DISPLAY.get(method, method):8s}... n={metrics['n_samples']} | {brier_str} | {auroc_str}")
            
            if 'source' not in method_results:
                continue
            
            source = method_results['source']
            
            # 결과 저장
            for method, metrics in method_results.items():
                row = {
                    'dataset': dataset_name,
                    'birad': birad_grade,
                    'method': method,
                    'method_display': METHOD_DISPLAY.get(method, method),
                    'n_samples': metrics['n_samples'],
                    'n_benign': metrics['n_benign'],
                    'n_malignant': metrics['n_malignant'],
                    'brier': metrics['brier'],
                    'auroc': metrics['auroc'],
                    'ece': metrics['ece'],
                }
                
                # Delta vs Source
                if method != 'source':
                    if source['brier'] and metrics['brier']:
                        row['brier_delta'] = metrics['brier'] - source['brier']
                        row['brier_improved'] = row['brier_delta'] < 0
                    if source['auroc'] and metrics['auroc']:
                        row['auroc_delta'] = metrics['auroc'] - source['auroc']
                        row['auroc_improved'] = row['auroc_delta'] > 0
                
                all_results.append(row)
            
            # Bootstrap: UST-TTA vs Source
            if not args.skip_bootstrap and 'steering_tta' in method_results:
                src_raw = all_raw_data.get((dataset_name, birad_grade, 'source'))
                ust_raw = all_raw_data.get((dataset_name, birad_grade, 'steering_tta'))
                
                if src_raw is not None and ust_raw is not None and len(np.unique(src_raw['labels'])) >= 2:
                    comp = bootstrap_compare_brier(
                        src_raw['labels'], src_raw['probs'], ust_raw['probs'],
                        args.n_bootstrap, args.seed
                    )
                    if comp:
                        sig = "✓" if comp['significant'] else ""
                        direction = "↓better" if comp['diff'] < 0 else "↑worse"
                        logger.info(f"    📊 UST vs Src: ΔBrier={comp['diff']:+.4f} "
                                   f"[{comp['ci_lower']:.4f}, {comp['ci_upper']:.4f}] "
                                   f"p={comp['p_value']:.4f} {direction} {sig}")
    
    # 결과 저장
    df = pd.DataFrame(all_results)
    df.to_csv(args.output, index=False)
    logger.info(f"\n💾 Saved: {args.output}")
    
    # Summary
    logger.info(f"\n{'='*80}")
    logger.info("📊 SUMMARY (4a, 4b, 4c only)")
    logger.info(f"{'='*80}")
    
    if len(df) == 0:
        logger.info("No results")
        return
    
    # Method별 평균 Brier Score
    logger.info("\n[Average Brier Score by Method (↓ lower is better)]")
    brier_by_method = df.groupby('method_display')['brier'].mean().sort_values()
    for method, brier in brier_by_method.items():
        marker = "🏆" if method == 'UST-TTA' else "  "
        logger.info(f"  {marker} {method:10s}: {brier:.4f}")
    
    # UST-TTA 개선율
    ust_rows = df[df['method'] == 'steering_tta']
    if len(ust_rows) > 0 and 'brier_improved' in ust_rows.columns:
        logger.info(f"\n[UST-TTA vs Source]")
        
        brier_valid = ust_rows['brier_improved'].notna()
        if brier_valid.sum() > 0:
            brier_improved = ust_rows.loc[brier_valid, 'brier_improved'].sum()
            brier_total = brier_valid.sum()
            logger.info(f"  Brier improved: {brier_improved}/{brier_total} ({brier_improved/brier_total*100:.1f}%)")
        
        if 'auroc_improved' in ust_rows.columns:
            auroc_valid = ust_rows['auroc_improved'].notna()
            if auroc_valid.sum() > 0:
                auroc_improved = ust_rows.loc[auroc_valid, 'auroc_improved'].sum()
                auroc_total = auroc_valid.sum()
                logger.info(f"  AUROC improved: {auroc_improved}/{auroc_total} ({auroc_improved/auroc_total*100:.1f}%)")
        
        if 'brier_delta' in ust_rows.columns:
            avg_brier_delta = ust_rows['brier_delta'].mean()
            logger.info(f"  Avg Brier Δ: {avg_brier_delta:+.4f}")
        if 'auroc_delta' in ust_rows.columns:
            avg_auroc_delta = ust_rows['auroc_delta'].mean()
            logger.info(f"  Avg AUROC Δ: {avg_auroc_delta:+.4f}")
    
    # BI-RADS별 요약
    logger.info(f"\n[BI-RADS 4 Subcategories - UST-TTA Performance]")
    for birad in TARGET_BIRADS:
        birad_df = df[(df['birad'] == birad) & (df['method'] == 'steering_tta')]
        if len(birad_df) == 0:
            continue
        
        avg_brier = birad_df['brier'].mean()
        avg_auroc = birad_df['auroc'].mean() if birad_df['auroc'].notna().any() else None
        brier_delta = birad_df['brier_delta'].mean() if 'brier_delta' in birad_df.columns else None
        
        delta_str = f"Δ={brier_delta:+.4f}" if brier_delta else ""
        auroc_str = f"AUROC={avg_auroc:.4f}" if avg_auroc else "AUROC=N/A"
        logger.info(f"  BI-RADS {birad}: Brier={avg_brier:.4f} {delta_str}, {auroc_str}")
    
    # 전체 테이블
    logger.info(f"\n[Full Comparison Table - Brier Score]")
    pivot = df.pivot_table(index=['dataset', 'birad'], columns='method_display', values='brier', aggfunc='mean')
    logger.info(pivot.to_string())
    
    logger.info(f"\n{'='*80}")
    logger.info("✅ Done!")


if __name__ == "__main__":
    main()