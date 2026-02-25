"""
EATA: Efficient Anti-forgetting Test-Time Adaptation

Original: https://github.com/mr-eggplant/EATA
Paper: https://arxiv.org/abs/2204.02610 (ICML 2022)

Binary classification 적응:
- e_margin: 원본 log(K)/2 - 1은 binary에서 음수 → 비율 기반 조정
- entropy: 2-class softmax 변환
"""

import math
import logging

import torch
import torch.nn as nn
import torch.jit
import torch.nn.functional as F
from copy import deepcopy

from methods.base import TTAMethod

logger = logging.getLogger(__name__)


class EATA(TTAMethod):
    """EATA: 원본 재현 + Binary 적응"""
    
    def __init__(self, cfg, model, num_classes):
        super().__init__(cfg, model, num_classes)

        self.num_samples_update_1 = 0
        self.num_samples_update_2 = 0
        self.is_binary = (num_classes == 1)
        
        # e_margin 설정
        # 원본: log(1000)/2 - 1 ≈ 2.45 (max_entropy=6.9의 ~35%)
        # Binary 적응: 동일 비율 적용
        if self.is_binary:
            # 원본 비율: (log(1000)/2 - 1) / log(1000) ≈ 0.355
            # Binary: log(2) * 0.355 ≈ 0.246
            # 또는 SAR과 일관되게 0.4 * log(2) ≈ 0.277 사용
            self.e_margin = 0.4 * math.log(2)
            logger.info(f"EATA (binary): e_margin={self.e_margin:.4f} (max_entropy={math.log(2):.4f})")
        else:
            # 원본 공식
            self.e_margin = math.log(num_classes) / 2 - 1
            logger.info(f"EATA: e_margin={self.e_margin:.4f} (원본 공식: log(K)/2-1)")
        
        # d_margin (cosine similarity threshold)
        self.d_margin = cfg.EATA.D_MARGIN if hasattr(cfg, 'EATA') else 0.05
        logger.info(f"EATA: d_margin={self.d_margin:.4f}")
        
        # Moving average of probabilities
        self.current_model_probs = None
        
        # Fisher regularization
        self.fishers = None
        self.fisher_alpha = cfg.EATA.FISHER_ALPHA if hasattr(cfg, 'EATA') else 2000.0

    def configure_model(self):
        """원본 EATA 재현"""
        # 원본: train mode
        self.model.train()
        self.model.requires_grad_(False)
        
        for m in self.model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.requires_grad_(True)
                # 원본: batch statistics 사용
                m.track_running_stats = False
                m.running_mean = None
                m.running_var = None
            elif isinstance(m, nn.BatchNorm1d):
                m.requires_grad_(True)
                m.track_running_stats = False
                m.running_mean = None
                m.running_var = None
        
        logger.info("✓ EATA configured (원본: train mode, batch stats)")

    def collect_params(self):
        """원본 EATA: BN만 수집"""
        params = []
        names = []
        for nm, m in self.model.named_modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                for npp, p in m.named_parameters():
                    if npp in ['weight', 'bias']:
                        params.append(p)
                        names.append(f"{nm}.{npp}")
        
        logger.info(f"EATA: Collected {len(params)} params")
        return params, names

    @torch.enable_grad()
    def forward_and_adapt(self, x):
        """원본 EATA forward_and_adapt 재현"""
        imgs_test = x[0] if isinstance(x, (list, tuple)) else x
        
        # Forward
        outputs = self.model(imgs_test)
        
        # Binary → 2-class 변환 (softmax entropy 계산용)
        if self.is_binary:
            outputs_for_entropy = self._to_2class(outputs)
        else:
            outputs_for_entropy = outputs
        
        # Entropy 계산 (원본 함수 사용)
        entropys = softmax_entropy(outputs_for_entropy)
        
        # Filter 1: unreliable samples (high entropy)
        filter_ids_1 = torch.where(entropys < self.e_margin)
        ids1 = filter_ids_1
        ids2 = torch.where(ids1[0] > -0.1)
        entropys = entropys[filter_ids_1]
        
        # Filter 2: redundant samples (similar predictions)
        if self.current_model_probs is not None:
            cosine_similarities = F.cosine_similarity(
                self.current_model_probs.unsqueeze(dim=0),
                outputs_for_entropy[filter_ids_1].softmax(1),
                dim=1
            )
            filter_ids_2 = torch.where(torch.abs(cosine_similarities) < self.d_margin)
            entropys = entropys[filter_ids_2]
            ids2 = filter_ids_2
            updated_probs = update_model_probs(
                self.current_model_probs,
                outputs_for_entropy[filter_ids_1][filter_ids_2].softmax(1)
            )
        else:
            updated_probs = update_model_probs(
                self.current_model_probs,
                outputs_for_entropy[filter_ids_1].softmax(1)
            )
        
        # Reweight entropy (원본 그대로)
        coeff = 1 / (torch.exp(entropys.clone().detach() - self.e_margin))
        entropys = entropys.mul(coeff)
        loss = entropys.mean(0)
        
        # Fisher regularization (원본 그대로)
        if self.fishers is not None:
            ewc_loss = 0
            for name, param in self.model.named_parameters():
                if name in self.fishers:
                    ewc_loss += self.fisher_alpha * (
                        self.fishers[name][0] * (param - self.fishers[name][1]) ** 2
                    ).sum()
            loss += ewc_loss
        
        # Backward (원본 그대로)
        if imgs_test[ids1][ids2].size(0) != 0:
            loss.backward()
            self.optimizer.step()
        self.optimizer.zero_grad()
        
        # Update counts
        self.num_samples_update_1 += filter_ids_1[0].size(0)
        self.num_samples_update_2 += entropys.size(0)
        self.reset_model_probs(updated_probs)
        
        return outputs

    def _to_2class(self, outputs):
        """Binary logits → 2-class logits for softmax"""
        outputs = outputs.squeeze(-1) if outputs.dim() > 1 else outputs
        return torch.stack([-outputs, outputs], dim=1)

    def reset_model_probs(self, probs):
        self.current_model_probs = probs

    def reset_steps(self, new_steps):
        self.steps = new_steps

    def reset(self):
        if self.model_states is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        self.load_model_and_optimizer()
        self.current_model_probs = None

    # setup_optimizer()는 base.py에서 처리 (EATA.LR 자동 감지)


# 원본 함수 그대로
@torch.jit.script
def softmax_entropy(x: torch.Tensor) -> torch.Tensor:
    """Entropy of softmax distribution from logits."""
    temprature = 1
    x = x / temprature
    x = -(x.softmax(1) * x.log_softmax(1)).sum(1)
    return x


def update_model_probs(current_model_probs, new_probs):
    """원본 함수 그대로"""
    if current_model_probs is None:
        if new_probs.size(0) == 0:
            return None
        else:
            with torch.no_grad():
                return new_probs.mean(0)
    else:
        if new_probs.size(0) == 0:
            with torch.no_grad():
                return current_model_probs
        else:
            with torch.no_grad():
                return 0.9 * current_model_probs + (1 - 0.9) * new_probs.mean(0)