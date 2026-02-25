# methods/ust_hybrid.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import logging


class HybridSteeringTTA:
    """
    Hybrid Steering Vector TTA (Global-scaled Uncertainty + Percentile 기반)
    
    하위 protect_ratio% 보호, 나머지에 α = uncertainty * steering_strength
    """
    
    def __init__(self, cfg, model, num_classes):
        self.logger = logging.getLogger('UST_Hybrid')
        
        self.cfg = cfg
        self.model = model
        self.num_classes = num_classes
        
        steering_cfg = getattr(cfg, 'HybridSteeringTTA', None)
        
        if steering_cfg is None:
            self.steering_strength = 1.0
            self.protect_ratio = 0.3
            self.start_stage = 'layer3'
            self.quantile_low = 0.3
            self.quantile_high = 0.7
            self.ema_momentum = 0.9
            self.distance_weight = 0.7
            self.ood_weight = 0.3
        else:
            self.steering_strength = getattr(steering_cfg, 'STEERING_STRENGTH', 1.0)
            self.protect_ratio = getattr(steering_cfg, 'PROTECT_RATIO', 0.3)
            self.start_stage = getattr(steering_cfg, 'START_STAGE', 'layer3')
            self.quantile_low = getattr(steering_cfg, 'QUANTILE_LOW', 0.3)
            self.quantile_high = getattr(steering_cfg, 'QUANTILE_HIGH', 0.7)
            self.ema_momentum = getattr(steering_cfg, 'EMA_MOMENTUM', 0.9)
            self.distance_weight = getattr(steering_cfg, 'DISTANCE_WEIGHT', 0.7)
            self.ood_weight = getattr(steering_cfg, 'OOD_WEIGHT', 0.3)
        
        self.device = next(model.parameters()).device
        self.configure_model()
        
        # BN 통계 (std, bounds 포함)
        self.source_bn_stats = self._extract_bn_statistics()
        self.bn_layer_names = list(self.source_bn_stats.keys())
        self.steering_layers = self._select_layers()
        
        if not self.steering_layers:
            raise ValueError("No suitable BN layers found")
        
        self.ema_steering_vectors = None
        self._init_statistics()

    def _init_statistics(self):
        self.stats = {'total_batches': 0, 'total_prob_change': 0.0}

    def _extract_bn_statistics(self) -> Dict[str, Dict[str, torch.Tensor]]:
        """BN 통계 추출 (mean, std, bounds 포함)"""
        bn_stats = {}
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
                mean = module.running_mean.clone().detach().to(self.device)
                var = module.running_var.clone().detach().to(self.device)
                std = torch.sqrt(var + 1e-5)
                bn_stats[name] = {
                    'mean': mean,
                    'std': std,
                    'lower_bound': mean - 3 * std,
                    'upper_bound': mean + 3 * std
                }
        return bn_stats

    def _select_layers(self) -> List[str]:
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
        return selected

    def configure_model(self):
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

    def _get_activations(self, batch: torch.Tensor) -> Dict[str, torch.Tensor]:
        acts = {}
        hooks = []
        
        def make_hook(name):
            def hook(m, inp, out):
                acts[name] = out.detach().mean(dim=[2, 3]) if out.dim() == 4 else out.detach()
            return hook
        
        for name in self.steering_layers:
            module = dict(self.model.named_modules())[name]
            hooks.append(module.register_forward_hook(make_hook(name)))
        
        with torch.no_grad():
            self.model(batch)
        
        for h in hooks:
            h.remove()
        return acts

    def _compute_uncertainty(self, activations: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Global-scaled Uncertainty 계산
        
        1. Global scale (median distance) 계산
        2. Sigmoid 정규화
        3. OOD score 추가
        4. 가중 결합
        """
        # 1단계: 모든 레이어의 cosine distance 수집
        all_distances = []
        for name, feat in activations.items():
            src_mean = self.source_bn_stats[name]['mean']
            dist = 1.0 - F.cosine_similarity(feat, src_mean.unsqueeze(0), dim=1)
            all_distances.append(dist)
        
        # 2단계: Global scale 계산 (median)
        global_scale = torch.cat(all_distances).median().item()
        
        # 3단계: 각 레이어별 정규화된 score 계산
        scores = []
        for name, feat in activations.items():
            src_stats = self.source_bn_stats[name]
            src_mean = src_stats['mean']
            
            # Cosine distance
            dist = 1.0 - F.cosine_similarity(feat, src_mean.unsqueeze(0), dim=1)
            
            # Sigmoid 정규화 (global scale 기준)
            shift_score = torch.sigmoid((dist - global_scale) / 0.5)
            
            # OOD score (3-sigma 범위 벗어난 비율)
            below = feat < src_stats['lower_bound'].unsqueeze(0)
            above = feat > src_stats['upper_bound'].unsqueeze(0)
            ood_score = (below | above).float().mean(dim=1)
            
            # 가중 결합
            combined = self.distance_weight * shift_score + self.ood_weight * ood_score
            scores.append(combined)
        
        return torch.clamp(torch.stack(scores).mean(dim=0), 0.0, 1.0)

    def _compute_steering_vectors(self, activations: Dict[str, torch.Tensor],
                                   uncertainty: torch.Tensor) -> Optional[Dict[str, torch.Tensor]]:
        src_mask = uncertainty <= torch.quantile(uncertainty, self.quantile_low)
        tgt_mask = uncertainty >= torch.quantile(uncertainty, self.quantile_high)
        
        if src_mask.sum() < 2 or tgt_mask.sum() < 2:
            return None
        
        sv = {}
        for name, act in activations.items():
            sv[name] = act[tgt_mask].mean(dim=0) - act[src_mask].mean(dim=0)
        return sv

    def _update_ema(self, current_sv: Optional[Dict[str, torch.Tensor]]) -> Optional[Dict[str, torch.Tensor]]:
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

    def _apply_ablation(self, batch: torch.Tensor, sv: Dict[str, torch.Tensor],
                        alpha: torch.Tensor) -> torch.Tensor:
        if sv is None:
            with torch.no_grad():
                return self.model(batch)
        
        if (alpha == 0).all():
            with torch.no_grad():
                return self.model(batch)
        
        hooks = []
        
        def make_hook(s_vec, layer_idx):
            def hook(m, inp, out):
                if s_vec is None:
                    return out
                
                layer_decay = max(1.0 - layer_idx * 0.05, 0.7)
                r_hat = F.normalize(s_vec, p=2, dim=0, eps=1e-8)
                
                for i in range(out.shape[0]):
                    if alpha[i] > 0:
                        eff_str = alpha[i].item() * layer_decay
                        
                        if out.dim() == 4:
                            r_hat_4d = r_hat.view(1, -1, 1, 1)
                            proj = (out[i:i+1] * r_hat_4d).sum(dim=1, keepdim=True)
                            out[i:i+1] = out[i:i+1] - eff_str * proj * r_hat_4d
                        else:
                            proj = (out[i] * r_hat).sum()
                            out[i] = out[i] - eff_str * proj * r_hat
                
                return out
            return hook
        
        for idx, name in enumerate(self.steering_layers):
            module = dict(self.model.named_modules())[name]
            hooks.append(module.register_forward_hook(make_hook(sv.get(name), idx)))
        
        with torch.no_grad():
            output = self.model(batch)
        
        for h in hooks:
            h.remove()
        
        return output

    def adapt_batch(self, batch: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        batch = batch.to(self.device)
        self.model.eval()
        
        try:
            with torch.no_grad():
                original_outputs = self.model(batch)
            
            activations = self._get_activations(batch)
            uncertainty = self._compute_uncertainty(activations)
            
            current_sv = self._compute_steering_vectors(activations, uncertainty)
            ema_sv = self._update_ema(current_sv)
            
            if ema_sv is None:
                self.stats['total_batches'] += 1
                return original_outputs, {'avg_uncertainty': uncertainty.mean().item(), 'applied_ratio': 0.0}
            
            # Percentile 기반 threshold
            threshold = torch.quantile(uncertainty, self.protect_ratio)
            
            # Hybrid α 계산
            alpha = torch.zeros_like(uncertainty)
            mask = uncertainty > threshold
            alpha[mask] = uncertainty[mask] * self.steering_strength
            
            corrected_outputs = self._apply_ablation(batch, ema_sv, alpha)
            
            if self.num_classes == 1:
                orig_p = torch.sigmoid(original_outputs).squeeze(-1)
                corr_p = torch.sigmoid(corrected_outputs).squeeze(-1)
            else:
                orig_p = F.softmax(original_outputs, dim=1)
                corr_p = F.softmax(corrected_outputs, dim=1)
            
            prob_change = torch.abs(corr_p - orig_p).mean().item()
            
            metadata = {
                'avg_uncertainty': uncertainty.mean().item(),
                'threshold': threshold.item(),
                'avg_alpha': alpha[mask].mean().item() if mask.any() else 0.0,
                'applied_ratio': mask.float().mean().item(),
                'avg_prob_change': prob_change,
            }
            
            self.stats['total_batches'] += 1
            self.stats['total_prob_change'] += prob_change
            
            return corrected_outputs, metadata
            
        except Exception as e:
            self.logger.error(f"Error: {e}")
            with torch.no_grad():
                return self.model(batch), {'error': str(e), 'applied_ratio': 0.0}

    def forward_and_adapt(self, x):
        images = x[0] if isinstance(x, list) else x
        return self.adapt_batch(images.to(self.device))[0]

    def collect_params(self):
        return [], []

    def reset(self):
        self.ema_steering_vectors = None
        self._init_statistics()

    def get_adaptation_statistics(self) -> Dict:
        total = max(self.stats['total_batches'], 1)
        return {
            'total_batches': self.stats['total_batches'],
            'avg_prob_change': self.stats['total_prob_change'] / total,
        }