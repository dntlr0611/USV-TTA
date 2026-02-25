"""
Batch Performance Tracker
배치별 latency, throughput, 성능 지표를 추적하는 유틸리티
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import logging
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, average_precision_score

logger = logging.getLogger(__name__)


@dataclass
class BatchMetrics:
    """단일 배치의 메트릭"""
    batch_idx: int
    batch_size: int
    latency_ms: float
    throughput: float  # images/sec
    accuracy: float
    memory_mb: float
    prob_mean: float
    uncertainty: float
    
    # Optional: per-batch AUROC (배치 내 클래스가 2개 이상일 때만)
    batch_auroc: Optional[float] = None
    
    # Cumulative metrics
    cumulative_accuracy: Optional[float] = None
    cumulative_auroc: Optional[float] = None


@dataclass
class MethodPerformanceSummary:
    """메서드의 전체 성능 요약"""
    method_name: str
    batch_size: int
    dataset_name: str
    
    # Latency statistics
    mean_latency_ms: float
    std_latency_ms: float
    median_latency_ms: float
    min_latency_ms: float
    max_latency_ms: float
    
    # Throughput statistics
    mean_throughput: float
    std_throughput: float
    
    # Memory statistics
    mean_memory_mb: float
    max_memory_mb: float
    
    # Performance statistics
    final_accuracy: float
    final_auroc: float
    final_auprc: float
    final_f1: float
    
    # Stability metrics
    accuracy_std: float
    auroc_std: float
    
    # Total samples
    total_samples: int
    total_batches: int
    
    # Raw batch results
    batch_metrics: List[BatchMetrics] = field(default_factory=list)


class BatchPerformanceTracker:
    """배치별 성능 및 속도를 추적"""
    
    def __init__(
        self, 
        method_name: str, 
        batch_size: int,
        dataset_name: str,
        device: torch.device,
        track_memory: bool = True
    ):
        self.method_name = method_name
        self.batch_size = batch_size
        self.dataset_name = dataset_name
        self.device = device
        self.track_memory = track_memory
        
        self.batch_metrics: List[BatchMetrics] = []
        
        # Cumulative tracking
        self.all_preds = []
        self.all_probs = []
        self.all_labels = []
        
        # CUDA events for timing
        if torch.cuda.is_available():
            self.start_event = torch.cuda.Event(enable_timing=True)
            self.end_event = torch.cuda.Event(enable_timing=True)
        
        # Reset memory stats
        if torch.cuda.is_available() and self.track_memory:
            torch.cuda.reset_peak_memory_stats(self.device)
    
    def track_batch(
        self,
        batch_idx: int,
        images: torch.Tensor,
        labels: torch.Tensor,
        method_instance,
        method_type: str = 'default'  # 'default', 'cotta', 'eata', 'steering_tta'
    ) -> BatchMetrics:
        """
        단일 배치를 처리하고 메트릭을 추적
        
        Args:
            batch_idx: 배치 인덱스
            images: 입력 이미지 텐서
            labels: 정답 레이블
            method_instance: TTA 메서드 인스턴스
            method_type: 메서드 타입 (forward 방식이 다름)
        
        Returns:
            BatchMetrics: 배치 메트릭
        """
        batch_size = images.size(0)
        
        # Memory before
        if torch.cuda.is_available() and self.track_memory:
            torch.cuda.reset_peak_memory_stats(self.device)
        
        # Timing with CUDA events
        if torch.cuda.is_available():
            self.start_event.record()
        else:
            start_time = time.perf_counter()
        
        # Forward pass (method-specific)
        with torch.set_grad_enabled(method_type != 'source'):
            if method_type == 'source':
                with torch.no_grad():
                    outputs = method_instance.forward_and_adapt(images)
            elif method_type == 'cotta':
                outputs = method_instance.forward_and_adapt([images])
            elif method_type in ['eata', 'steering_tta']:
                outputs = method_instance.forward_and_adapt(images)
            else:  # tent, sar
                outputs = method_instance.forward_and_adapt([images])
        
        # Timing end
        if torch.cuda.is_available():
            self.end_event.record()
            torch.cuda.synchronize()
            latency_ms = self.start_event.elapsed_time(self.end_event)
        else:
            end_time = time.perf_counter()
            latency_ms = (end_time - start_time) * 1000
        
        # Memory after
        if torch.cuda.is_available() and self.track_memory:
            memory_mb = torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)
        else:
            memory_mb = 0.0
        
        # Compute predictions
        with torch.no_grad():
            probs = torch.sigmoid(outputs).squeeze(-1)
            if probs.dim() == 0:
                probs = probs.unsqueeze(0)
            preds = (probs > 0.5).long()
            
            # Batch metrics
            batch_acc = (preds == labels).float().mean().item()
            prob_mean = probs.mean().item()
            uncertainty = (1.0 - torch.maximum(probs, 1.0 - probs)).mean().item()
            
            # Throughput
            throughput = batch_size / (latency_ms / 1000.0)  # images/sec
            
            # Store for cumulative
            self.all_preds.extend(preds.cpu().numpy().flatten().tolist())
            self.all_probs.extend(probs.cpu().numpy().flatten().tolist())
            self.all_labels.extend(labels.cpu().numpy().flatten().tolist())
            
            # Batch AUROC (only if both classes present)
            batch_auroc = None
            if len(np.unique(labels.cpu().numpy())) > 1:
                try:
                    batch_auroc = roc_auc_score(
                        labels.cpu().numpy(),
                        probs.cpu().numpy()
                    )
                except:
                    pass
            
            # Cumulative metrics
            cumulative_acc = accuracy_score(self.all_labels, self.all_preds)
            
            cumulative_auroc = None
            if len(np.unique(self.all_labels)) > 1:
                try:
                    cumulative_auroc = roc_auc_score(self.all_labels, self.all_probs)
                except:
                    pass
        
        # Create batch metrics
        metrics = BatchMetrics(
            batch_idx=batch_idx,
            batch_size=batch_size,
            latency_ms=latency_ms,
            throughput=throughput,
            accuracy=batch_acc,
            memory_mb=memory_mb,
            prob_mean=prob_mean,
            uncertainty=uncertainty,
            batch_auroc=batch_auroc,
            cumulative_accuracy=cumulative_acc,
            cumulative_auroc=cumulative_auroc
        )
        
        self.batch_metrics.append(metrics)
        
        return metrics
    
    def get_summary(self) -> MethodPerformanceSummary:
        """전체 성능 요약을 반환"""
        
        if not self.batch_metrics:
            raise ValueError("No batch metrics collected")
        
        # Extract latency and throughput
        latencies = [m.latency_ms for m in self.batch_metrics]
        throughputs = [m.throughput for m in self.batch_metrics]
        memories = [m.memory_mb for m in self.batch_metrics]
        accuracies = [m.accuracy for m in self.batch_metrics]
        batch_aurocs = [m.batch_auroc for m in self.batch_metrics if m.batch_auroc is not None]
        
        # Final performance metrics
        final_acc = accuracy_score(self.all_labels, self.all_preds)
        
        try:
            final_auroc = roc_auc_score(self.all_labels, self.all_probs)
        except:
            final_auroc = np.nan
        
        try:
            final_auprc = average_precision_score(self.all_labels, self.all_probs)
        except:
            final_auprc = np.nan
        
        try:
            final_f1 = f1_score(self.all_labels, self.all_preds)
        except:
            final_f1 = np.nan
        
        summary = MethodPerformanceSummary(
            method_name=self.method_name,
            batch_size=self.batch_size,
            dataset_name=self.dataset_name,
            mean_latency_ms=np.mean(latencies),
            std_latency_ms=np.std(latencies),
            median_latency_ms=np.median(latencies),
            min_latency_ms=np.min(latencies),
            max_latency_ms=np.max(latencies),
            mean_throughput=np.mean(throughputs),
            std_throughput=np.std(throughputs),
            mean_memory_mb=np.mean(memories),
            max_memory_mb=np.max(memories),
            final_accuracy=final_acc,
            final_auroc=final_auroc,
            final_auprc=final_auprc,
            final_f1=final_f1,
            accuracy_std=np.std(accuracies),
            auroc_std=np.std(batch_aurocs) if batch_aurocs else np.nan,
            total_samples=len(self.all_labels),
            total_batches=len(self.batch_metrics),
            batch_metrics=self.batch_metrics
        )
        
        return summary
    
    def get_bootstrap_samples(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Bootstrap을 위한 샘플 반환"""
        return (
            np.array(self.all_labels),
            np.array(self.all_preds),
            np.array(self.all_probs)
        )
    
    def get_latency_samples(self) -> np.ndarray:
        """Latency Bootstrap을 위한 샘플 반환"""
        return np.array([m.latency_ms for m in self.batch_metrics])
    
    def get_throughput_samples(self) -> np.ndarray:
        """Throughput Bootstrap을 위한 샘플 반환"""
        return np.array([m.throughput for m in self.batch_metrics])


def compute_bootstrap_ci(
    samples: np.ndarray,
    n_bootstrap: int = 10000,
    confidence_level: float = 0.95,
    random_state: int = 42
) -> Dict[str, float]:
    """
    Bootstrap을 이용한 신뢰구간 계산
    
    Args:
        samples: 샘플 데이터
        n_bootstrap: Bootstrap 반복 횟수
        confidence_level: 신뢰수준
        random_state: 랜덤 시드
    
    Returns:
        Dict with 'mean', 'ci_lower', 'ci_upper', 'std'
    """
    np.random.seed(random_state)
    
    bootstrap_means = []
    n_samples = len(samples)
    
    for _ in range(n_bootstrap):
        boot_sample = np.random.choice(samples, size=n_samples, replace=True)
        bootstrap_means.append(np.mean(boot_sample))
    
    bootstrap_means = np.array(bootstrap_means)
    
    alpha = 1 - confidence_level
    ci_lower = np.percentile(bootstrap_means, alpha / 2 * 100)
    ci_upper = np.percentile(bootstrap_means, (1 - alpha / 2) * 100)
    
    return {
        'mean': np.mean(samples),
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'std': np.std(samples)
    }