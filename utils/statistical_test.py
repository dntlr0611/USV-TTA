# utils/statistical_test.py

import numpy as np
from dataclasses import dataclass
from typing import Tuple, Dict, List
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, accuracy_score


@dataclass
class BootstrapResult:
    """Bootstrap 결과"""
    point_estimate: float
    ci_lower: float
    ci_upper: float
    std_error: float
    metric_name: str = ""


@dataclass
class ComparisonResult:
    """두 메서드 비교 결과"""
    method1_name: str
    method2_name: str
    metric_name: str
    diff_point_estimate: float
    diff_ci_lower: float
    diff_ci_upper: float
    p_value: float
    is_significant: bool
    
    @property
    def effect_size(self) -> float:
        return abs(self.diff_point_estimate)


class BootstrapStatistics:
    """Bootstrap 통계 분석"""
    
    def __init__(self, n_bootstrap: int = 10000, confidence_level: float = 0.95, random_state: int = 42):
        self.n_bootstrap = n_bootstrap
        self.confidence_level = confidence_level
        self.random_state = random_state
        self.rng = np.random.RandomState(random_state)
    
    def _compute_metric(self, y_true, y_pred, y_prob, metric_name: str) -> float:
        """단일 메트릭 계산"""
        if metric_name == 'auroc':
            return roc_auc_score(y_true, y_prob)
        elif metric_name == 'auprc':
            return average_precision_score(y_true, y_prob)
        elif metric_name == 'f1':
            return f1_score(y_true, y_pred, average='binary', zero_division=0)
        elif metric_name == 'accuracy':
            return accuracy_score(y_true, y_pred)
        else:
            raise ValueError(f"Unknown metric: {metric_name}")
    
    def bootstrap_ci(self, y_true, y_pred, y_prob, metric_name: str) -> BootstrapResult:
        """단일 메트릭의 Bootstrap CI 계산"""
        n_samples = len(y_true)
        bootstrap_scores = []
        
        for _ in range(self.n_bootstrap):
            indices = self.rng.choice(n_samples, size=n_samples, replace=True)
            y_true_boot = y_true[indices]
            y_pred_boot = y_pred[indices]
            y_prob_boot = y_prob[indices]
            
            try:
                score = self._compute_metric(y_true_boot, y_pred_boot, y_prob_boot, metric_name)
                bootstrap_scores.append(score)
            except:
                continue
        
        bootstrap_scores = np.array(bootstrap_scores)
        point_estimate = self._compute_metric(y_true, y_pred, y_prob, metric_name)
        
        alpha = 1 - self.confidence_level
        ci_lower = np.percentile(bootstrap_scores, 100 * alpha / 2)
        ci_upper = np.percentile(bootstrap_scores, 100 * (1 - alpha / 2))
        std_error = np.std(bootstrap_scores)
        
        return BootstrapResult(
            point_estimate=point_estimate,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            std_error=std_error,
            metric_name=metric_name
        )
    
    def compute_all_metrics_ci(
        self, y_true, y_pred, y_prob, method_name: str = ""
    ) -> Dict[str, BootstrapResult]:
        """모든 메트릭의 CI 계산"""
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        y_prob = np.array(y_prob)
        
        results = {}
        for metric_name in ['auroc', 'auprc', 'f1', 'accuracy']:
            try:
                results[metric_name] = self.bootstrap_ci(y_true, y_pred, y_prob, metric_name)
            except Exception as e:
                print(f"Warning: Failed to compute {metric_name} CI: {e}")
        
        return results
    
    def compare_methods(
        self,
        y_true1, y_pred1, y_prob1,
        y_true2, y_pred2, y_prob2,
        metric_name: str,
        method1_name: str = "Method1",
        method2_name: str = "Method2"
    ) -> ComparisonResult:
        """두 메서드 비교"""
        n_samples = len(y_true1)
        bootstrap_diffs = []
        
        for _ in range(self.n_bootstrap):
            indices = self.rng.choice(n_samples, size=n_samples, replace=True)
            
            try:
                score1 = self._compute_metric(
                    y_true1[indices], y_pred1[indices], y_prob1[indices], metric_name
                )
                score2 = self._compute_metric(
                    y_true2[indices], y_pred2[indices], y_prob2[indices], metric_name
                )
                bootstrap_diffs.append(score2 - score1)
            except:
                continue
        
        bootstrap_diffs = np.array(bootstrap_diffs)
        
        point_estimate1 = self._compute_metric(y_true1, y_pred1, y_prob1, metric_name)
        point_estimate2 = self._compute_metric(y_true2, y_pred2, y_prob2, metric_name)
        diff_point_estimate = point_estimate2 - point_estimate1
        
        alpha = 1 - self.confidence_level
        diff_ci_lower = np.percentile(bootstrap_diffs, 100 * alpha / 2)
        diff_ci_upper = np.percentile(bootstrap_diffs, 100 * (1 - alpha / 2))
        
        # p-value (양측 검정)
        p_value = 2 * min(
            np.mean(bootstrap_diffs >= 0),
            np.mean(bootstrap_diffs <= 0)
        )
        
        is_significant = p_value < 0.05
        
        return ComparisonResult(
            method1_name=method1_name,
            method2_name=method2_name,
            metric_name=metric_name,
            diff_point_estimate=diff_point_estimate,
            diff_ci_lower=diff_ci_lower,
            diff_ci_upper=diff_ci_upper,
            p_value=p_value,
            is_significant=is_significant
        )
    
    def multiple_methods_comparison(
        self,
        methods_data: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
        metric_names: List[str]
    ) -> Dict:
        """여러 메서드 pairwise 비교"""
        method_names = list(methods_data.keys())
        pairwise_comparisons = []
        
        for i, method1 in enumerate(method_names):
            for j, method2 in enumerate(method_names):
                if i >= j:
                    continue
                
                y_true1, y_pred1, y_prob1 = methods_data[method1]
                y_true2, y_pred2, y_prob2 = methods_data[method2]
                
                for metric_name in metric_names:
                    try:
                        comp = self.compare_methods(
                            y_true1, y_pred1, y_prob1,
                            y_true2, y_pred2, y_prob2,
                            metric_name,
                            method1_name=method1,
                            method2_name=method2
                        )
                        pairwise_comparisons.append(comp)
                    except Exception as e:
                        print(f"Warning: Comparison failed for {method1} vs {method2} on {metric_name}: {e}")
        
        return {
            'pairwise_comparisons': pairwise_comparisons,
            'n_comparisons': len(pairwise_comparisons)
        }


def format_ci_string(point_estimate: float, ci_lower: float, ci_upper: float) -> str:
    """CI를 문자열로 포맷"""
    return f"{point_estimate:.4f} [{ci_lower:.4f}, {ci_upper:.4f}]"


def interpret_p_value(p_value: float) -> str:
    """p-value 해석"""
    if p_value < 0.001:
        return "highly significant (p < 0.001)"
    elif p_value < 0.01:
        return "very significant (p < 0.01)"
    elif p_value < 0.05:
        return "significant (p < 0.05)"
    else:
        return "not significant (p ≥ 0.05)"


def interpret_effect_size(effect_size: float, metric_name: str = "") -> str:
    """효과 크기 해석"""
    if effect_size < 0.01:
        return "negligible"
    elif effect_size < 0.03:
        return "small"
    elif effect_size < 0.05:
        return "medium"
    else:
        return "large"