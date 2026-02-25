"""
SAR: Sharpness-Aware and Reliable Entropy Minimization for Test-Time Adaptation

Original: https://github.com/mr-eggplant/SAR/blob/main/sar.py
Paper: https://openreview.net/pdf?id=g2YraF75Tj (ICLR 2023 Oral)

Binary classification 적응:
- margin_e0: 0.4 * log(2) (원본은 0.4 * log(1000))
- entropy: sigmoid 기반 binary entropy (원본은 softmax)
"""

import torch
import torch.nn as nn
import numpy as np
import logging
import math
from methods.base import TTAMethod


logger = logging.getLogger(__name__)


def update_ema(ema, new_data):
    """원본 그대로"""
    if ema is None:
        return new_data
    else:
        with torch.no_grad():
            return 0.9 * ema + (1 - 0.9) * new_data


class SAR(TTAMethod):
    """SAR: 원본 재현 + Binary 적응"""
    
    def __init__(self, cfg, model, num_classes):
        super().__init__(cfg, model, num_classes)

        self.is_binary = (num_classes == 1)
        
        # Binary 적응 (불가피)
        if self.is_binary:
            self.margin_e0 = 0.4 * math.log(2)
        else:
            self.margin_e0 = 0.4 * math.log(num_classes)
        
        self.reset_constant_em = getattr(cfg.SAR, 'RESET_CONSTANT_EM', 0.2) if hasattr(cfg, 'SAR') else 0.2
        self.ema = None
        
        logger.info(f"SAR: margin_e0={self.margin_e0:.4f}, binary={self.is_binary}")

    def configure_model(self):
        """원본 SAR 재현"""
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
            elif isinstance(m, (nn.LayerNorm, nn.GroupNorm)):
                m.requires_grad_(True)
        
        logger.info("✓ SAR configured (원본: train mode, batch stats)")

    def collect_params(self):
        """원본 SAR 재현 - top layer skip"""
        params = []
        names = []
        
        for nm, m in self.model.named_modules():
            # 원본: top layer skip
            if 'layer4' in nm:
                continue
            if 'blocks.9' in nm:
                continue
            if 'blocks.10' in nm:
                continue
            if 'blocks.11' in nm:
                continue
            if 'norm.' in nm:
                continue
            if nm in ['norm']:
                continue

            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)):
                for npp, p in m.named_parameters():
                    if npp in ['weight', 'bias']:
                        params.append(p)
                        names.append(f"{nm}.{npp}")

        logger.info(f"SAR: Collected {len(params)} params (top layers skipped)")
        return params, names

    def _compute_entropy(self, outputs: torch.Tensor) -> torch.Tensor:
        """Binary 적응"""
        if self.is_binary:
            logits = outputs.squeeze(-1) if outputs.dim() > 1 else outputs
            probs = torch.sigmoid(logits)
            probs = probs.clamp(1e-7, 1 - 1e-7)
            return -probs * torch.log(probs) - (1 - probs) * torch.log(1 - probs)
        else:
            # 원본 그대로
            return -(outputs.softmax(1) * outputs.log_softmax(1)).sum(1)

    @torch.enable_grad()
    def forward_and_adapt(self, x):
        """원본 SAR forward_and_adapt 재현"""
        imgs_test = x[0] if isinstance(x, (list, tuple)) else x
        
        self.optimizer.zero_grad()
        
        # First forward
        outputs = self.model(imgs_test)
        entropys = self._compute_entropy(outputs)
        
        # First filtering
        filter_ids_1 = torch.where(entropys < self.margin_e0)[0]
        
        if len(filter_ids_1) == 0:
            return outputs
        
        entropys = entropys[filter_ids_1]
        loss = entropys.mean(0)
        loss.backward()
        
        # SAM first step
        self.optimizer.first_step(zero_grad=True)
        
        # Second forward
        entropys2 = self._compute_entropy(self.model(imgs_test))
        entropys2 = entropys2[filter_ids_1]
        loss_second_value = entropys2.clone().detach().mean(0)
        
        # Second filtering
        filter_ids_2 = torch.where(entropys2 < self.margin_e0)[0]
        loss_second = entropys2[filter_ids_2].mean(0)
        
        # 원본: NaN 체크 후 EMA 업데이트
        if not np.isnan(loss_second.item()):
            self.ema = update_ema(self.ema, loss_second.item())
        
        # SAM second step
        loss_second.backward()
        self.optimizer.second_step(zero_grad=True)
        
        # Model recovery
        if self.ema is not None:
            if self.ema < self.reset_constant_em:
                logger.info(f"EMA {self.ema:.4f} < {self.reset_constant_em}, reset")
                self.reset()
        
        return outputs

    def reset(self):
        if self.model_states is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        self.load_model_and_optimizer()
        self.ema = None

    def setup_optimizer(self):
        """
        Setup SAM optimizer for SAR.
        
        LR: base.py의 _get_method_lr() 사용 (SAR.LR 자동 감지)
        Base optimizer 종류: OPTIM.METHOD에 따라 결정 (SAM으로 wrapping)
        """
        # base.py의 _get_method_lr() 활용
        lr = self._get_method_lr()
        rho = getattr(self.cfg.SAR, 'RHO', 0.05) if hasattr(self.cfg, 'SAR') else 0.05
        
        # Base optimizer 종류는 OPTIM.METHOD에 따라 결정
        method = getattr(self.cfg.OPTIM, 'METHOD', 'SGD') if hasattr(self.cfg, 'OPTIM') else 'SGD'
        momentum = getattr(self.cfg.OPTIM, 'MOMENTUM', 0.9) if hasattr(self.cfg, 'OPTIM') else 0.9
        weight_decay = getattr(self.cfg.OPTIM, 'WEIGHT_DECAY', 0.0) if hasattr(self.cfg, 'OPTIM') else 0.0
        beta1 = getattr(self.cfg.OPTIM, 'BETA', 0.9) if hasattr(self.cfg, 'OPTIM') else 0.9
        beta2 = getattr(self.cfg.OPTIM, 'BETA2', 0.999) if hasattr(self.cfg, 'OPTIM') else 0.999
        
        if method == 'Adam':
            logger.info(f"SAR optimizer: SAM(Adam)(lr={lr}, rho={rho}, betas=({beta1}, {beta2}))")
            return SAM(self.params, torch.optim.Adam, rho=rho, lr=lr, betas=(beta1, beta2), weight_decay=weight_decay)
        elif method == 'AdamW':
            logger.info(f"SAR optimizer: SAM(AdamW)(lr={lr}, rho={rho}, betas=({beta1}, {beta2}))")
            return SAM(self.params, torch.optim.AdamW, rho=rho, lr=lr, betas=(beta1, beta2), weight_decay=weight_decay)
        else:  # SGD
            logger.info(f"SAR optimizer: SAM(SGD)(lr={lr}, rho={rho}, momentum={momentum})")
            return SAM(self.params, torch.optim.SGD, rho=rho, lr=lr, momentum=momentum, weight_decay=weight_decay)


class SAM(torch.optim.Optimizer):
    """원본 SAM 구현"""
    
    def __init__(self, params, base_optimizer, rho=0.05, adaptive=False, **kwargs):
        assert rho >= 0.0, f"Invalid rho: {rho}"
        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super(SAM, self).__init__(params, defaults)
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None:
                    continue
                self.state[p]["old_p"] = p.data.clone()
                e_w = (torch.pow(p, 2) if group["adaptive"] else 1.0) * p.grad * scale.to(p)
                p.add_(e_w)
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                p.data = self.state[p]["old_p"]
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def step(self, closure=None):
        assert closure is not None, "SAM requires closure"
        closure = torch.enable_grad()(closure)
        self.first_step(zero_grad=True)
        closure()
        self.second_step()

    def _grad_norm(self):
        shared_device = self.param_groups[0]["params"][0].device
        norm = torch.norm(
            torch.stack([
                ((torch.abs(p) if group["adaptive"] else 1.0) * p.grad).norm(p=2).to(shared_device)
                for group in self.param_groups for p in group["params"]
                if p.grad is not None
            ]),
            p=2
        )
        return norm

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.base_optimizer.param_groups = self.param_groups