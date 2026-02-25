# methods/ust.py - Layer Importance 제거, Distance/OOD Weight 추가

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from collections import defaultdict

class UncertaintySteeringVectorTTA:
    """
    Epistemic Uncertainty 기반 Steering Vector TTA
    
    핵심 개념:
    - BN Statistics 기반 Epistemic Uncertainty 측정
    - Sample-wise uncertainty로 selective adaptation
    - Distance + OOD detection으로 robust한 uncertainty 추정
    """
    
    def __init__(self, cfg, model, num_classes):
        self.logger = logging.getLogger('UncertaintySteeringVectorTTA')
        
        self.cfg = cfg
        self.model = model
        self.num_classes = num_classes
        
        steering_cfg = getattr(cfg, 'UncertaintySteeringVectorTTA', None)
        
        if steering_cfg is None:
            # 기본값
            self.steering_strength = 0.08
            self.domain_shift_threshold = 0.35
            self.verbose_logging = True
            self.start_stage = 'layer4'
            self.quantile_low = 0.3
            self.quantile_high = 0.7
            self.distance_weight = 0.7
            self.ood_weight = 0.3
        else:
            self.steering_strength = getattr(steering_cfg, 'STEERING_STRENGTH', 0.08)
            self.domain_shift_threshold = getattr(steering_cfg, 'DOMAIN_SHIFT_THRESHOLD', 0.35)
            self.verbose_logging = getattr(steering_cfg, 'VERBOSE_LOGGING', True)
            self.start_stage = getattr(steering_cfg, 'START_STAGE', 'layer4')
            self.quantile_low = getattr(steering_cfg, 'QUANTILE_LOW', 0.3)
            self.quantile_high = getattr(steering_cfg, 'QUANTILE_HIGH', 0.7)
            self.distance_weight = getattr(steering_cfg, 'DISTANCE_WEIGHT', 0.7)
            self.ood_weight = getattr(steering_cfg, 'OOD_WEIGHT', 0.3)
        
        self.device = next(model.parameters()).device
        self.configure_model()
        
        # BN 통계 추출
        self.source_bn_stats = self._extract_bn_statistics()
        self.bn_layer_names = list(self.source_bn_stats.keys())
        
        # 레이어 선택
        self.steering_layers = self._select_middle_to_end_layers()
        
        if not self.steering_layers:
            raise ValueError("No suitable BN layers found")
        
        # 통계 추적
        self.track_statistics = True
        if self.track_statistics:
            self.stats = {
                'total_batches': 0,
                'steering_applied': 0,
                'total_prob_change': 0.0,
                'max_prob_change': 0.0,
                'avg_domain_shift': 0.0,
                'shift_per_batch': [],
                'selection_rate_per_batch': [],
            }
        
        # test.py 인터페이스용
        self._last_metadata = None
        
        if self.verbose_logging:
            self.logger.setLevel(logging.DEBUG)
            
        self.logger.info(f"UncertaintySteeringVectorTTA initialized")
        self.logger.info(f"Using {len(self.steering_layers)} layers from {self.start_stage}")
        self.logger.info(f"Steering Strength: {self.steering_strength:.3f}")
        self.logger.info(f"Domain Shift Threshold: {self.domain_shift_threshold:.3f}")
        self.logger.info(f"Quantile Thresholds: Low={self.quantile_low:.2f}, High={self.quantile_high:.2f}")
        self.logger.info(f"Distance Weight: {self.distance_weight:.2f}")
        self.logger.info(f"OOD Weight: {self.ood_weight:.2f}")

    def _extract_bn_statistics(self) -> Dict[str, Dict[str, torch.Tensor]]:
        """Source domain의 BN 통계를 추출"""
        bn_stats = {}
        
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
                mean = module.running_mean.clone().detach()
                var = module.running_var.clone().detach()
                std = torch.sqrt(var + 1e-5)
                
                bn_stats[name] = {
                    'mean': mean,
                    'var': var,
                    'std': std,
                    'lower_bound': mean - 3 * std,
                    'upper_bound': mean + 3 * std
                }
        
        self.logger.info(f"Extracted BN statistics from {len(bn_stats)} layers")
        return bn_stats

    def _compute_domain_shift_score(self, batch: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """
        Epistemic Uncertainty Score 계산
        
        BN statistics 기반으로 각 샘플의 uncertainty 측정
        Distance + OOD detection 결합
        """
        batch_size = batch.shape[0]
        all_shift_scores = []
        layer_details = {}
        
        # First pass: 모든 activation과 distance 수집
        layer_activations = {}
        layer_distances = {}
        all_distances = []
        
        for layer_name in self.steering_layers:
            activations = self._collect_activations(batch, layer_name)
            distances = self._compute_distance_to_source(activations, layer_name)
            
            layer_activations[layer_name] = activations
            layer_distances[layer_name] = distances
            all_distances.append(distances)
        
        # Global median scale 계산
        global_distances = torch.cat(all_distances)
        global_scale = global_distances.median().item()
        
        # Second pass: Global scale로 정규화
        for layer_name in self.steering_layers:
            activations = layer_activations[layer_name]
            distances = layer_distances[layer_name]
            
            # Sigmoid로 0-1 범위로 정규화
            shift_score = torch.sigmoid((distances - global_scale) / 0.5)
            
            # Out-of-distribution ratio 추가
            ood_score = self._compute_out_of_distribution_ratio(activations, layer_name)
            
            # Combined shift
            combined_shift = self.distance_weight * shift_score + self.ood_weight * ood_score
            
            all_shift_scores.append(combined_shift)
            
            # 상세 정보 저장
            layer_details[layer_name] = {
                'mean_distance': distances.mean().item(),
                'median_distance': distances.median().item(),
                'mean_shift_score': shift_score.mean().item(),
                'out_of_distribution_ratio': ood_score.mean().item(),
                'global_scale': global_scale
            }
        
        # Aggregation: 모든 레이어의 shift 평균
        final_shift = torch.stack(all_shift_scores).mean(dim=0)
        final_shift = torch.clamp(final_shift, 0.0, 1.0)
        
        return final_shift, layer_details

    def _compute_out_of_distribution_ratio(self, activations: torch.Tensor, layer_name: str) -> torch.Tensor:
        """
        Out-of-Distribution (OOD) ratio 계산
        
        Source 정상 범위 (mean ± 3*std)를 벗어난 feature 비율
        """
        source_stats = self.source_bn_stats[layer_name]
        
        # Spatial dimension 평균 (Conv layer의 경우)
        if len(activations.shape) == 4:
            features = activations.mean(dim=[2, 3])  # [B, C]
        else:
            features = activations
        
        # Source 정상 범위 (mean ± 3*std)
        below_lower = features < source_stats['lower_bound'].unsqueeze(0)
        above_upper = features > source_stats['upper_bound'].unsqueeze(0)
        
        # Out-of-distribution인 feature 개수
        out_of_distribution = (below_lower | above_upper).float()
        ood_ratio = out_of_distribution.mean(dim=1)
        
        return ood_ratio

    def adapt_batch(self, batch: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """
        Epistemic uncertainty 기반 adaptation
        
        Returns:
            outputs: 적응된 출력
            metadata: 메타데이터 (로깅용)
        """
        batch = batch.to(self.device)
        batch_size = batch.shape[0]
        self.model.eval()
        
        try:
            # Step 1: Original prediction
            with torch.no_grad():
                original_outputs = self.model(batch)
            
            # Step 2: Epistemic uncertainty 계산
            uncertainty_score, shift_details = self._compute_domain_shift_score(batch)
            batch_avg_shift = uncertainty_score.mean().item()
            shift_std = uncertainty_score.std().item()
            
            # Step 3: Steering 대상 선택 (Uncertainty threshold)
            steering_candidates = uncertainty_score > self.domain_shift_threshold
            
            # Confidence 계산 (메타데이터용만)
            if self.num_classes == 1:
                probs = torch.sigmoid(original_outputs).squeeze(-1)
                max_confidence = torch.maximum(probs, 1.0 - probs)
            else:
                probs = F.softmax(original_outputs, dim=1)
                max_confidence = torch.max(probs, dim=1)[0]
            
            if self.verbose_logging:
                self.logger.debug(
                    f"Uncertainty candidates: {steering_candidates.sum()}/{len(steering_candidates)}"
                )
                self.logger.debug(f"Avg uncertainty: {batch_avg_shift:.3f}")
                self.logger.debug(
                    f"Avg confidence: {max_confidence.mean():.3f} (info only)"
                )
            
            # 후보가 없으면 원본 출력 반환
            if steering_candidates.sum() == 0:
                metadata = {
                    'steering_applied': False,
                    'reason': 'no_candidates',
                    'avg_uncertainty': batch_avg_shift,
                    'avg_confidence': max_confidence.mean().item()
                }
                
                if self.track_statistics:
                    self.stats['total_batches'] += 1
                
                self._last_metadata = metadata
                return original_outputs, metadata
            
            # Step 4: Steering vector 계산
            layer_steering_vectors = {}
            
            for layer_name in self.steering_layers:
                activations = self._collect_activations(batch, layer_name)
                
                source_like_mask = uncertainty_score <= torch.quantile(uncertainty_score, self.quantile_low)
                target_like_mask = uncertainty_score >= torch.quantile(uncertainty_score, self.quantile_high)
                
                if source_like_mask.sum() > 0 and target_like_mask.sum() > 0:
                    steering_vector = self._compute_steering_vector(
                        activations, source_like_mask, target_like_mask
                    )
                    layer_steering_vectors[layer_name] = steering_vector
                else:
                    layer_steering_vectors[layer_name] = None
            
            # Step 5: Multi-layer steering 적용
            corrected_outputs = self._apply_multi_layer_ablation(
                batch, layer_steering_vectors, steering_candidates
            )
            
            # Step 6: Probability change 계산
            with torch.no_grad():
                if self.num_classes == 1:
                    original_probs = torch.sigmoid(original_outputs).squeeze(-1)
                    corrected_probs = torch.sigmoid(corrected_outputs).squeeze(-1)
                    prob_changes = torch.abs(corrected_probs - original_probs)
                else:
                    original_probs = F.softmax(original_outputs, dim=1)
                    corrected_probs = F.softmax(corrected_outputs, dim=1)
                    prob_changes = torch.norm(corrected_probs - original_probs, dim=-1)
                
                max_prob_change = prob_changes.max().item()
                avg_prob_change = prob_changes.mean().item()
            
            # Metadata
            metadata = {
                'steering_applied': True,
                'steering_candidates': steering_candidates.sum().item(),
                'avg_uncertainty': batch_avg_shift,
                'std_uncertainty': shift_std,
                'avg_confidence': max_confidence.mean().item(),
                'max_prob_change': max_prob_change,
                'avg_prob_change': avg_prob_change,
                'layers_modified': len([v for v in layer_steering_vectors.values() if v is not None]),
                'shift_details': shift_details,
            }
            
            if self.track_statistics:
                self._update_statistics_detailed(metadata, batch_size)
            
            self._last_metadata = metadata
            return corrected_outputs, metadata
            
        except Exception as e:
            # 에러 발생 시 원본 출력 반환
            self.logger.error(f"Error in adapt_batch: {str(e)}")
            
            metadata = {
                'steering_applied': False,
                'reason': f'error: {str(e)}',
                'avg_uncertainty': 0.0
            }
            
            self._last_metadata = metadata
            
            with torch.no_grad():
                return self.model(batch), metadata

    def _apply_multi_layer_ablation(self, 
                                    batch: torch.Tensor,
                                    layer_steering_vectors: Dict[str, torch.Tensor],
                                    application_mask: torch.Tensor) -> torch.Tensor:
        """Fixed steering strength로 multi-layer steering 적용"""
        hooks = []
        
        def make_ablation_hook(steering_vector, layer_idx):
            def hook(module, input, output):
                if steering_vector is None:
                    return output
                
                # Layer decay: 뒤쪽 레이어일수록 약간 감소
                layer_decay = 1.0 - (layer_idx * 0.05)
                layer_decay = max(layer_decay, 0.7)
                
                effective_strength = self.steering_strength * layer_decay
                
                # Steering vector 정규화
                r_hat = F.normalize(steering_vector, p=2, dim=0, eps=1e-8)
                batch_size = output.shape[0]
                
                # 선택된 샘플에만 steering 적용
                for i in range(batch_size):
                    if application_mask[i]:
                        if len(output.shape) == 4:
                            # Conv layer: [B, C, H, W]
                            expanded_r_hat = r_hat.view(1, -1, 1, 1)
                            projection = torch.sum(output[i:i+1] * expanded_r_hat, dim=1, keepdim=True)
                            output[i:i+1] = output[i:i+1] - effective_strength * projection * expanded_r_hat
                        else:
                            # FC layer: [B, C]
                            projection = torch.sum(output[i] * r_hat)
                            output[i] = output[i] - effective_strength * projection * r_hat
                
                return output
            return hook
        
        # Hook 등록
        for idx, (layer_name, steering_vector) in enumerate(layer_steering_vectors.items()):
            if steering_vector is not None:
                target_module = dict(self.model.named_modules())[layer_name]
                hook = target_module.register_forward_hook(
                    make_ablation_hook(steering_vector, idx)
                )
                hooks.append(hook)
        
        # Forward pass with steering
        with torch.no_grad():
            corrected_outputs = self.model(batch)
        
        # Hook 제거
        for hook in hooks:
            hook.remove()
        
        return corrected_outputs

    def _update_statistics_detailed(self, metadata: Dict, batch_size: int):
        """Batch-wise 상세 통계 업데이트"""
        if not self.track_statistics:
            return
        
        self.stats['total_batches'] += 1
        
        if metadata.get('steering_applied', False):
            self.stats['steering_applied'] += 1
        
        # Uncertainty 통계
        avg_shift = metadata.get('avg_uncertainty', 0)
        std_shift = metadata.get('std_uncertainty', 0)
        
        self.stats['avg_domain_shift'] = (
            self.stats['avg_domain_shift'] * (self.stats['total_batches'] - 1) + avg_shift
        ) / self.stats['total_batches']
        
        self.stats['shift_per_batch'].append({
            'batch_idx': self.stats['total_batches'],
            'mean': avg_shift,
            'std': std_shift
        })
        
        # Selection rate
        selection_rate = metadata.get('steering_candidates', 0) / batch_size
        self.stats['selection_rate_per_batch'].append({
            'batch_idx': self.stats['total_batches'],
            'rate': selection_rate,
            'num_selected': metadata.get('steering_candidates', 0)
        })
        
        # Probability change
        max_change = metadata.get('max_prob_change', 0.0)
        self.stats['total_prob_change'] += metadata.get('avg_prob_change', 0.0)
        if max_change > self.stats['max_prob_change']:
            self.stats['max_prob_change'] = max_change

    def _select_middle_to_end_layers(self):
        """start_stage부터 끝까지 레이어 선택"""
        selected_layers = []
        start_found = False
        
        for layer_name in self.bn_layer_names:
            if self.start_stage in layer_name:
                start_found = True
            
            if start_found:
                selected_layers.append(layer_name)
        
        if not selected_layers:
            mid_point = len(self.bn_layer_names) // 2
            selected_layers = self.bn_layer_names[mid_point:]
            self.logger.warning(
                f"Stage '{self.start_stage}' not found, "
                f"using layers from index {mid_point}"
            )
        
        return selected_layers

    def configure_model(self):
        """모델 설정 (Eval mode, gradient 비활성화)"""
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False
    
    def collect_params(self):
        """TTAMethod 인터페이스 (TTA 메서드들과의 호환성)"""
        return [], []

    def forward_and_adapt(self, x):
        """
        TTAMethod 표준 인터페이스 (test.py 호환)
        
        Args:
            x: 입력 이미지 또는 [이미지] 리스트
            
        Returns:
            adapted_outputs: 적응된 모델 출력
        """
        images = x[0] if isinstance(x, list) else x
        images = images.to(self.device)
        
        try:
            adapted_outputs, metadata = self.adapt_batch(images)
            return adapted_outputs
        except Exception as e:
            self.logger.error(f"Error in forward_and_adapt: {str(e)}")
            self._last_metadata = {
                'steering_applied': False,
                'reason': f'forward_error: {str(e)}',
                'avg_uncertainty': 0.0
            }
            with torch.no_grad():
                return self.model(images)

    def _collect_activations(self, batch: torch.Tensor, target_layer: str) -> torch.Tensor:
        """특정 레이어의 activation 수집"""
        activations = None
        
        def capture_hook(module, input, output):
            nonlocal activations
            activations = output.detach()
        
        target_module = dict(self.model.named_modules())[target_layer]
        hook = target_module.register_forward_hook(capture_hook)
        
        with torch.no_grad():
            _ = self.model(batch)
        
        hook.remove()
        return activations

    def _compute_distance_to_source(self, activations: torch.Tensor, layer_name: str) -> torch.Tensor:
        """Source BN statistics와의 cosine distance"""
        source_mean = self.source_bn_stats[layer_name]['mean']
        
        if len(activations.shape) == 4:
            sample_means = activations.mean(dim=[2, 3])
        else:
            sample_means = activations
        
        # Cosine distance
        cosine_sim = F.cosine_similarity(
            sample_means, 
            source_mean.unsqueeze(0), 
            dim=1
        )
        distances = 1.0 - cosine_sim
        return distances

    def _compute_steering_vector(self, 
                                activations: torch.Tensor,
                                source_like_mask: torch.Tensor,
                                target_like_mask: torch.Tensor) -> torch.Tensor:
        """
        Steering vector 계산
        
        Direction: Target-like - Source-like
        """
        if len(activations.shape) == 4:
            source_like_activations = activations[source_like_mask].mean(dim=[0, 2, 3])
            target_like_activations = activations[target_like_mask].mean(dim=[0, 2, 3])
        else:
            source_like_activations = activations[source_like_mask].mean(dim=0)
            target_like_activations = activations[target_like_mask].mean(dim=0)
        
        steering_vector = target_like_activations - source_like_activations
        return steering_vector

    def get_adaptation_statistics(self) -> Dict:
        """적응 통계 반환 (test.py 로깅용)"""
        if not self.track_statistics:
            return {'tracking_disabled': True}
        
        stats_summary = {
            'total_batches_processed': self.stats['total_batches'],
            'steering_rate': self.stats['steering_applied'] / max(self.stats['total_batches'], 1),
            'avg_prob_change': self.stats['total_prob_change'] / max(self.stats['total_batches'], 1),
            'max_prob_change': self.stats['max_prob_change'],
            'avg_uncertainty': self.stats['avg_domain_shift'],
            'hyperparameters': {
                'steering_strength': self.steering_strength,
                'domain_shift_threshold': self.domain_shift_threshold,
                'quantile_low': self.quantile_low,
                'quantile_high': self.quantile_high,
                'distance_weight': self.distance_weight,
                'ood_weight': self.ood_weight,
            }
        }
        
        return stats_summary

    def reset(self):
        """통계 리셋"""
        if self.track_statistics:
            self.stats = {
                'total_batches': 0,
                'steering_applied': 0,
                'total_prob_change': 0.0,
                'max_prob_change': 0.0,
                'avg_domain_shift': 0.0,
                'shift_per_batch': [],
                'selection_rate_per_batch': [],
            }
        self.logger.info("UncertaintySteeringVectorTTA reset")