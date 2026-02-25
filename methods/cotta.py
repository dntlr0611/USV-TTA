"""
CoTTA: Continual Test-Time Domain Adaptation
Modified for binary medical image classification.
"""

import torch
import torch.nn as nn
import logging
from copy import deepcopy

from methods.base import TTAMethod
from methods.augmentations.transforms_cotta import get_tta_transforms

logger = logging.getLogger(__name__)


def update_ema_variables(ema_model, model, alpha_teacher):
    """Update teacher model with exponential moving average"""
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data[:] = alpha_teacher * ema_param[:].data[:] + (1 - alpha_teacher) * param[:].data[:]
    return ema_model


class COTTA(TTAMethod):
    """
    Continual Test-Time Domain Adaptation (CoTTA)
    Adapted for Binary Classification
    """
    
    def __init__(self, cfg, model, num_classes):
        super().__init__(cfg, model, num_classes)
        
        # Teacher EMA momentum (원본: 0.999)
        self.mt = getattr(cfg.M_TEACHER, 'MOMENTUM', 0.999)
        
        # Stochastic restore probability (원본: 0.01)
        self.rst = getattr(cfg.COTTA, 'RST', 0.01)
        
        # ✅ Binary용 AP threshold (원본 0.92는 1000-class 기준)
        # Binary에서 confidence 범위는 [0.5, 1.0]이므로 조정 필요
        self.ap = getattr(cfg.COTTA, 'AP', 0.75)
        
        # Number of augmentations (원본: 32)
        self.n_augmentations = getattr(cfg.TEST, 'N_AUGMENTATIONS', 32)

        # Setup EMA model (teacher)
        self.model_ema = self.build_ema(self.model)
        
        # Setup anchor model (for stochastic restore)
        self.model_anchor = self.build_ema(self.model)

        # Store initial states for stochastic restore
        self.model_states, self.optimizer_state = self.copy_model_and_optimizer()
        
        # Augmentation transforms
        self.transform = get_tta_transforms(self.dataset_name)
        
        # ✅ 디버깅용 카운터
        self.aug_count = 0
        self.direct_count = 0
        
        logger.info(f"CoTTA initialized (Binary Classification):")
        logger.info(f"  - MT (Teacher EMA): {self.mt}")
        logger.info(f"  - RST (Restore prob): {self.rst}")
        logger.info(f"  - AP (Aug threshold): {self.ap}")
        logger.info(f"  - N_AUGMENTATIONS: {self.n_augmentations}")

    def build_ema(self, model):
        """Build EMA model (frozen copy)"""
        ema_model = deepcopy(model)
        for param in ema_model.parameters():
            param.detach_()
        return ema_model

    def _compute_confidence(self, logits):
        """
        ✅ Binary classification용 confidence 계산
        
        원본 논문 (multi-class): max(softmax(logits))
        Binary 적응: max(p, 1-p) where p = sigmoid(logits)
        
        Returns: (batch_size,) tensor of confidence scores in [0.5, 1.0]
        """
        probs = torch.sigmoid(logits).squeeze(-1)  # (batch_size,)
        if probs.dim() == 0:
            probs = probs.unsqueeze(0)
        
        # Binary confidence: max(p, 1-p)
        confidence = torch.max(probs, 1 - probs)
        return confidence

    @torch.enable_grad()
    def forward_and_adapt(self, x):
        """Forward pass with adaptation"""
        imgs_test = x[0] if isinstance(x, (list, tuple)) else x
        batch_size = imgs_test.size(0)
        
        # Step 1: Student prediction (원본 순서)
        outputs = self.model(imgs_test)
        
        # Step 2: Teacher model을 train mode로 설정 (원본 CoTTA)
        self.model_ema.train()
        
        # Step 3: Anchor model prediction for confidence check
        with torch.no_grad():
            anchor_output = self.model_anchor(imgs_test)
            confidence = self._compute_confidence(anchor_output)
            mean_confidence = confidence.mean().item()
        
        # Step 4: Teacher prediction
        # ✅ 배치 평균 confidence로 augmentation 결정
        if mean_confidence < self.ap:
            # Low confidence: use augmentation-averaged prediction
            self.aug_count += 1
            outputs_emas = []
            for _ in range(self.n_augmentations):
                aug_imgs = self.transform(imgs_test)
                outputs_ = self.model_ema(aug_imgs)
                outputs_emas.append(outputs_)
            outputs_ema = torch.stack(outputs_emas).mean(0)
        else:
            # High confidence: use direct prediction
            self.direct_count += 1
            outputs_ema = self.model_ema(imgs_test)
        
        # ✅ 출력 shape 확인
        if outputs_ema.shape[0] != batch_size:
            logger.warning(f"Shape mismatch: expected {batch_size}, got {outputs_ema.shape[0]}")
            outputs_ema = self.model_ema(imgs_test)
        
        # Step 5: Student update (outputs는 Step 1에서 이미 계산됨)
        # ✅ Soft cross-entropy loss with gradient check
        loss = self.soft_ce_loss(outputs, outputs_ema.detach())
        
        if torch.isnan(loss) or torch.isinf(loss):
            logger.warning(f"Invalid loss: {loss.item()}, skipping update")
            return outputs_ema
        
        # ✅ Gradient clipping for stability
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, max_norm=1.0)
        self.optimizer.step()
        self.optimizer.zero_grad()

        # Step 6: Update teacher (EMA)
        self.model_ema = update_ema_variables(
            ema_model=self.model_ema, 
            model=self.model, 
            alpha_teacher=self.mt
        )

        # Step 7: Stochastic restore
        if self.rst > 0.:
            for nm, m in self.model.named_modules():
                for npp, p in m.named_parameters():
                    if npp in ['weight', 'bias'] and p.requires_grad:
                        mask = (torch.rand(p.shape) < self.rst).float().to(p.device)
                        with torch.no_grad():
                            p.data = self.model_states[0][f"{nm}.{npp}"] * mask + p * (1. - mask)
        
        return outputs_ema

    def soft_ce_loss(self, student_logits, teacher_logits):
        """
        Symmetric soft cross-entropy loss (원본 CoTTA 방식).
        """
        if self.is_binary:
            s_prob = torch.sigmoid(student_logits).squeeze(-1)
            t_prob = torch.sigmoid(teacher_logits).squeeze(-1)
            s_prob = torch.clamp(s_prob, 1e-7, 1 - 1e-7)
            t_prob = torch.clamp(t_prob, 1e-7, 1 - 1e-7)
            
            # Symmetric: teacher↔student 양방향
            loss = -0.5 * (t_prob * torch.log(s_prob) + (1-t_prob) * torch.log(1-s_prob)) \
                -0.5 * (s_prob * torch.log(t_prob) + (1-s_prob) * torch.log(1-t_prob))
        else:
            # 원본 그대로
            loss = -0.5 * (teacher_logits.softmax(1) * student_logits.log_softmax(1)).sum(1) \
                -0.5 * (student_logits.softmax(1) * teacher_logits.log_softmax(1)).sum(1)
        
        return loss.mean()

    @torch.no_grad()
    def forward_sliding_window(self, x):
        """Single sample adaptation uses EMA model"""
        imgs_test = x[0] if isinstance(x, (list, tuple)) else x
        return self.model_ema(imgs_test)

    def collect_params(self):
        """Collect affine parameters from normalization layers"""
        params = []
        names = []
        for nm, m in self.model.named_modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)):
                for npp, p in m.named_parameters():
                    if npp in ['weight', 'bias']:
                        params.append(p)
                        names.append(f"{nm}.{npp}")
        
        logger.info(f"CoTTA: Collected {len(params)} affine parameters")
        return params, names

    def configure_model(self):
        """Configure model for CoTTA (원본 구현)"""
        self.model.train()
        self.model.requires_grad_(False)
        
        for m in self.model.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                m.requires_grad_(True)
                # 원본 CoTTA: BN statistics 설정
                m.track_running_stats = False
                m.running_mean = None
                m.running_var = None
            elif isinstance(m, (nn.LayerNorm, nn.GroupNorm)):
                m.requires_grad_(True)
        
        logger.info("CoTTA: model.train() mode, BN stats disabled (원본 방식)")

    # setup_optimizer()는 base.py에서 처리 (COTTA.LR 자동 감지)

    def reset(self):
        """Reset model to initial state"""
        if self.model_states is None or self.optimizer_state is None:
            raise Exception("Cannot reset without saved states")
        
        self.load_model_and_optimizer()
        self.model_ema = self.build_ema(self.model)
        self.model_anchor = self.build_ema(self.model)
        
        # Reset counters
        self.aug_count = 0
        self.direct_count = 0
    
    def get_stats(self):
        """✅ 디버깅용 통계"""
        total = self.aug_count + self.direct_count
        if total > 0:
            return {
                'aug_ratio': self.aug_count / total,
                'direct_ratio': self.direct_count / total,
                'total_batches': total
            }
        return {}