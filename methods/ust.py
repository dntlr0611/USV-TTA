# methods/ust.py - 최적화 버전 (2 Forward Pass Only)

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging


class UncertaintySteeringVectorTTA:
    """
    Epistemic Uncertainty 기반 Steering Vector TTA (최적화 버전)
    
    최적화:
    1. 단일 forward로 모든 layer activation 수집 (기존: layer 수 * forward)
    2. Module dict 캐싱
    3. Activation 재사용 (uncertainty 계산 + steering vector 계산)
    4. Quantile 한 번만 계산
    
    Forward Pass: 2회 (기존 ~20회 → 10배 개선)
    """
    
    def __init__(self, cfg, model, num_classes):
        self.logger = logging.getLogger('UncertaintySteeringVectorTTA')
        
        self.cfg = cfg
        self.model = model
        self.num_classes = num_classes
        
        steering_cfg = getattr(cfg, 'UncertaintySteeringVectorTTA', None)
        
        if steering_cfg is None:
            self.steering_strength = 0.08
            self.domain_shift_threshold = 0.35
            self.verbose_logging = False
            self.start_stage = 'layer4'
            self.quantile_low = 0.3
            self.quantile_high = 0.7
            self.distance_weight = 0.7
            self.ood_weight = 0.3
            self.ema_momentum = 0.9
        else:
            self.steering_strength = getattr(steering_cfg, 'STEERING_STRENGTH', 0.08)
            self.domain_shift_threshold = getattr(steering_cfg, 'DOMAIN_SHIFT_THRESHOLD', 0.35)
            self.verbose_logging = getattr(steering_cfg, 'VERBOSE_LOGGING', False)
            self.start_stage = getattr(steering_cfg, 'START_STAGE', 'layer4')
            self.quantile_low = getattr(steering_cfg, 'QUANTILE_LOW', 0.3)
            self.quantile_high = getattr(steering_cfg, 'QUANTILE_HIGH', 0.7)
            self.distance_weight = getattr(steering_cfg, 'DISTANCE_WEIGHT', 0.7)
            self.ood_weight = getattr(steering_cfg, 'OOD_WEIGHT', 0.3)
            self.ema_momentum = getattr(steering_cfg, 'EMA_MOMENTUM', 0.9)
        
        self.device = next(model.parameters()).device
        self.configure_model()
        
        # 최적화: named_modules 캐싱 (매번 dict() 호출 방지)
        self._module_dict = dict(self.model.named_modules())
        
        # BN 통계 추출
        self.source_bn_stats = self._extract_bn_statistics()
        self.bn_layer_names = list(self.source_bn_stats.keys())
        
        # 레이어 선택
        self.steering_layers = self._select_layers()
        
        if not self.steering_layers:
            raise ValueError("No suitable BN layers found")
        
        # 통계 추적
        self.track_statistics = True
        self.stats = self._init_stats()
        self._last_metadata = None
        
        # EMA steering vectors (배치 간 smooth)
        self.ema_steering_vectors: Dict[str, torch.Tensor] = {}
        
        self.logger.info(f"UST initialized (optimized): {len(self.steering_layers)} layers from {self.start_stage}")
        self.logger.info(f"  steering_strength={self.steering_strength}, threshold={self.domain_shift_threshold}, ema={self.ema_momentum}")

    def _init_stats(self):
        return {
            'total_batches': 0,
            'steering_applied': 0,
            'total_prob_change': 0.0,
            'max_prob_change': 0.0,
            'avg_domain_shift': 0.0,
        }

    def _extract_bn_statistics(self) -> Dict[str, Dict[str, torch.Tensor]]:
        """Source domain의 BN 통계 추출"""
        bn_stats = {}
        for name, module in self._module_dict.items():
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
        return bn_stats

    def _select_layers(self) -> List[str]:
        """start_stage부터 끝까지 레이어 선택"""
        selected = []
        start_found = False
        
        for name in self.bn_layer_names:
            if self.start_stage in name:
                start_found = True
            if start_found:
                selected.append(name)
        
        if not selected:
            mid = len(self.bn_layer_names) // 2
            selected = self.bn_layer_names[mid:]
            self.logger.warning(f"Stage '{self.start_stage}' not found, using layers from index {mid}")
        
        return selected

    def configure_model(self):
        """모델 설정 (Eval mode, gradient 비활성화)"""
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

    def _collect_all_activations(self, batch: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        [최적화 핵심] 단일 Forward Pass로 출력 + 모든 layer activation 수집
        
        기존: layer마다 forward → N회 forward
        최적화: 한 번에 모든 hook 등록 → 1회 forward
        """
        activations = {}
        hooks = []
        
        def make_hook(name):
            def hook(module, inp, out):
                activations[name] = out.detach()
            return hook
        
        # 모든 steering layer에 hook 등록
        for layer_name in self.steering_layers:
            module = self._module_dict[layer_name]
            hooks.append(module.register_forward_hook(make_hook(layer_name)))
        
        # 단일 Forward Pass
        with torch.no_grad():
            outputs = self.model(batch)
        
        # Hook 제거
        for h in hooks:
            h.remove()
        
        return outputs, activations

    def _compute_uncertainty(self, activations: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Sample-wise uncertainty 계산 (Forward pass 없음)
        
        이미 수집된 activation 재사용
        """
        all_distances = []
        all_ood_scores = []
        
        for layer_name in self.steering_layers:
            acts = activations[layer_name]
            source_stats = self.source_bn_stats[layer_name]
            
            # Spatial average (Conv layer)
            if acts.dim() == 4:
                features = acts.mean(dim=[2, 3])  # [B, C]
            else:
                features = acts
            
            # Cosine distance to source mean
            cos_sim = F.cosine_similarity(features, source_stats['mean'].unsqueeze(0), dim=1)
            distance = 1.0 - cos_sim
            all_distances.append(distance)
            
            # OOD ratio (source 범위 벗어난 feature 비율)
            below = features < source_stats['lower_bound'].unsqueeze(0)
            above = features > source_stats['upper_bound'].unsqueeze(0)
            ood_ratio = (below | above).float().mean(dim=1)
            all_ood_scores.append(ood_ratio)
        
        # Stack: [num_layers, batch_size]
        distances = torch.stack(all_distances)
        ood_scores = torch.stack(all_ood_scores)
        
        # Global median for normalization
        global_scale = distances.median().item()
        
        # Sigmoid normalization
        shift_scores = torch.sigmoid((distances - global_scale) / 0.5)
        
        # Combined: distance + OOD
        combined = self.distance_weight * shift_scores + self.ood_weight * ood_scores
        
        # Layer average → sample-wise uncertainty
        uncertainty = combined.mean(dim=0)
        return torch.clamp(uncertainty, 0.0, 1.0)

    def _compute_steering_vectors(self, 
                                   activations: Dict[str, torch.Tensor],
                                   source_mask: torch.Tensor,
                                   target_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Steering vector 계산 (Forward pass 없음)
        
        이미 수집된 activation 재사용
        Direction: target-like - source-like
        """
        vectors = {}
        
        for layer_name in self.steering_layers:
            acts = activations[layer_name]
            
            if acts.dim() == 4:
                source_acts = acts[source_mask].mean(dim=[0, 2, 3])
                target_acts = acts[target_mask].mean(dim=[0, 2, 3])
            else:
                source_acts = acts[source_mask].mean(dim=0)
                target_acts = acts[target_mask].mean(dim=0)
            
            vectors[layer_name] = target_acts - source_acts
        
        return vectors

    def _apply_ema_steering(self, steering_vectors: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        EMA를 적용하여 steering vector를 배치 간 smooth하게 유지
        
        ema_vector = momentum * ema_vector + (1 - momentum) * current_vector
        """
        smoothed = {}
        
        for layer_name, current_sv in steering_vectors.items():
            if layer_name in self.ema_steering_vectors:
                # EMA 업데이트
                ema_sv = self.ema_steering_vectors[layer_name]
                smoothed_sv = self.ema_momentum * ema_sv + (1 - self.ema_momentum) * current_sv
            else:
                # 첫 배치: 그대로 사용
                smoothed_sv = current_sv
            
            # 저장
            self.ema_steering_vectors[layer_name] = smoothed_sv.detach().clone()
            smoothed[layer_name] = smoothed_sv
        
        return smoothed

    def _apply_steering(self,
                        batch: torch.Tensor,
                        steering_vectors: Dict[str, torch.Tensor],
                        application_mask: torch.Tensor) -> torch.Tensor:
        """
        Steering 적용 (1회 Forward Pass) - 벡터화 버전
        """
        hooks = []
        
        def make_hook(sv, layer_idx):
            def hook(module, inp, out):
                if sv is None:
                    return out
                
                # Layer decay: 뒤쪽 레이어일수록 약간 감소
                layer_decay = max(1.0 - layer_idx * 0.05, 0.7)
                eff_strength = self.steering_strength * layer_decay
                
                # Normalize steering vector
                r_hat = F.normalize(sv, p=2, dim=0, eps=1e-8)
                
                if out.dim() == 4:
                    # [B, C, H, W]
                    r_4d = r_hat.view(1, -1, 1, 1)
                    mask_4d = application_mask.view(-1, 1, 1, 1).float()
                    
                    # Vectorized: 전체 배치 한 번에 처리
                    proj = (out * r_4d).sum(dim=1, keepdim=True)
                    correction = eff_strength * proj * r_4d * mask_4d
                    return out - correction
                else:
                    # [B, C]
                    mask_2d = application_mask.view(-1, 1).float()
                    
                    # Vectorized
                    proj = (out * r_hat.unsqueeze(0)).sum(dim=1, keepdim=True)
                    correction = eff_strength * proj * r_hat.unsqueeze(0) * mask_2d
                    return out - correction
            
            return hook
        
        # Hook 등록
        for idx, layer_name in enumerate(self.steering_layers):
            sv = steering_vectors.get(layer_name)
            if sv is not None:
                module = self._module_dict[layer_name]
                hooks.append(module.register_forward_hook(make_hook(sv, idx)))
        
        # Forward with steering
        with torch.no_grad():
            outputs = self.model(batch)
        
        # Hook 제거
        for h in hooks:
            h.remove()
        
        return outputs

    def adapt_batch(self, batch: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """
        [최적화된 Adaptation]
        
        Forward Pass 1: Original prediction + 모든 activation 수집
        Forward Pass 2: Steering 적용
        
        기존: ~20회 → 2회로 최적화
        """
        batch = batch.to(self.device)
        batch_size = batch.shape[0]
        
        try:
            # ===== Forward Pass 1: Original + Activations =====
            original_outputs, activations = self._collect_all_activations(batch)
            
            # Uncertainty 계산 (Forward 없음 - activation 재사용)
            uncertainty = self._compute_uncertainty(activations)
            
            # Steering 대상 선택
            steering_mask = uncertainty > self.domain_shift_threshold
            
            # 후보 없으면 원본 반환
            if steering_mask.sum() == 0:
                metadata = {
                    'steering_applied': False,
                    'reason': 'no_candidates',
                    'avg_uncertainty': uncertainty.mean().item()
                }
                self._update_stats(metadata, batch_size, False)
                self._last_metadata = metadata
                return original_outputs, metadata
            
            # Quantile 한 번만 계산
            q_low = torch.quantile(uncertainty, self.quantile_low)
            q_high = torch.quantile(uncertainty, self.quantile_high)
            
            source_mask = uncertainty <= q_low
            target_mask = uncertainty >= q_high
            
            # Mask 체크
            if source_mask.sum() == 0 or target_mask.sum() == 0:
                metadata = {
                    'steering_applied': False,
                    'reason': 'insufficient_samples',
                    'avg_uncertainty': uncertainty.mean().item()
                }
                self._update_stats(metadata, batch_size, False)
                self._last_metadata = metadata
                return original_outputs, metadata
            
            # Steering vectors 계산 (Forward 없음 - activation 재사용)
            steering_vectors = self._compute_steering_vectors(activations, source_mask, target_mask)
            
            # EMA 적용: 이전 배치의 steering vector와 smooth
            steering_vectors = self._apply_ema_steering(steering_vectors)
            
            # ===== Forward Pass 2: Steering 적용 =====
            corrected_outputs = self._apply_steering(batch, steering_vectors, steering_mask)
            
            # Prob change 계산
            if self.num_classes == 1:
                orig_probs = torch.sigmoid(original_outputs).view(-1)
                corr_probs = torch.sigmoid(corrected_outputs).view(-1)
            else:
                orig_probs = F.softmax(original_outputs, dim=1)
                corr_probs = F.softmax(corrected_outputs, dim=1)
            
            prob_change = torch.abs(corr_probs - orig_probs).mean().item()
            
            metadata = {
                'steering_applied': True,
                'steering_candidates': steering_mask.sum().item(),
                'avg_uncertainty': uncertainty.mean().item(),
                'avg_prob_change': prob_change,
            }
            
            self._update_stats(metadata, batch_size, True)
            self._last_metadata = metadata
            
            return corrected_outputs, metadata
            
        except Exception as e:
            self.logger.error(f"Error in adapt_batch: {e}")
            with torch.no_grad():
                return self.model(batch), {'steering_applied': False, 'error': str(e)}

    def _update_stats(self, metadata: Dict, batch_size: int, applied: bool):
        if not self.track_statistics:
            return
        
        self.stats['total_batches'] += 1
        if applied:
            self.stats['steering_applied'] += 1
        
        avg_shift = metadata.get('avg_uncertainty', 0)
        n = self.stats['total_batches']
        self.stats['avg_domain_shift'] = (self.stats['avg_domain_shift'] * (n-1) + avg_shift) / n

    def forward_and_adapt(self, x):
        """TTAMethod 표준 인터페이스 (test.py 호환)"""
        images = x[0] if isinstance(x, list) else x
        images = images.to(self.device)
        outputs, _ = self.adapt_batch(images)
        return outputs

    def collect_params(self):
        """TTAMethod 인터페이스 호환"""
        return [], []

    def get_adaptation_statistics(self) -> Dict:
        """적응 통계 반환"""
        return {
            'total_batches': self.stats['total_batches'],
            'steering_rate': self.stats['steering_applied'] / max(self.stats['total_batches'], 1),
            'avg_uncertainty': self.stats['avg_domain_shift'],
            'hyperparameters': {
                'steering_strength': self.steering_strength,
                'domain_shift_threshold': self.domain_shift_threshold,
                'distance_weight': self.distance_weight,
                'ood_weight': self.ood_weight,
                'ema_momentum': self.ema_momentum,
            }
        }

    def reset(self):
        """통계 및 EMA 리셋"""
        self.stats = self._init_stats()
        self.ema_steering_vectors = {}
        self.logger.info("UST reset")