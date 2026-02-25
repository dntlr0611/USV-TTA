"""
TENT: Fully Test-Time Adaptation by Entropy Minimization
Based on original implementation: https://github.com/DequanWang/tent
Paper: https://arxiv.org/abs/2006.10726 (ICLR 2021 Spotlight)

Modified for binary classification in medical imaging.
"""

import torch
import torch.nn as nn
import logging

from methods.base import TTAMethod

logger = logging.getLogger(__name__)


class TENT(TTAMethod):
    """
    TENT adapts a model by entropy minimization during testing.
    
    Original algorithm:
    1. Configure model: train mode, only BN affine params trainable, use batch stats
    2. Forward pass → compute entropy → backward → update BN params
    3. Return predictions
    """
    
    def __init__(self, cfg, model, num_classes):
        super().__init__(cfg, model, num_classes)
        self.is_binary = (num_classes == 1)
        
        logger.info(f"TENT initialized (binary={self.is_binary})")

    def configure_model(self):
        """
        Configure model for TENT.
        
        Original implementation (tent.py lines 62-75):
        - model.train(): enable train mode for BN
        - requires_grad_(False): disable all gradients
        - BN layers: enable gradients, use batch statistics
        """
        self.model.train()
        self.model.requires_grad_(False)
        
        for m in self.model.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                # Enable gradients for affine parameters
                m.requires_grad_(True)
                # Force use of batch statistics (not running stats)
                m.track_running_stats = False
                m.running_mean = None
                m.running_var = None
        
        logger.info("✓ TENT configured (train mode, batch stats, BN affine params)")

    def collect_params(self):
        """
        Collect the affine scale + shift parameters from batch norms.
        
        Original implementation (tent.py lines 78-91)
        """
        params = []
        names = []
        for nm, m in self.model.named_modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                for np_name, p in m.named_parameters():
                    if np_name in ['weight', 'bias']:
                        params.append(p)
                        names.append(f"{nm}.{np_name}")
        
        logger.info(f"TENT: Collected {len(params)} BN parameters")
        return params, names

    # setup_optimizer()는 base.py에서 처리 (TENT.LR 자동 감지)

    @torch.enable_grad()
    def forward_and_adapt(self, x):
        """
        Forward and adapt model on batch of data.
        
        Original implementation (tent.py lines 45-59):
        1. Forward pass
        2. Compute entropy loss
        3. Backward and update
        4. Return outputs
        """
        imgs_test = x[0] if isinstance(x, (list, tuple)) else x
        
        # Forward pass
        outputs = self.model(imgs_test)
        
        # Compute entropy loss
        if self.is_binary:
            loss = binary_entropy(outputs).mean()
        else:
            loss = softmax_entropy(outputs).mean()
        
        # Backward and update
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()
        
        return outputs


@torch.jit.script
def softmax_entropy(x: torch.Tensor) -> torch.Tensor:
    """Entropy of softmax distribution from logits."""
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)


def binary_entropy(logits: torch.Tensor) -> torch.Tensor:
    """
    Binary classification entropy.
    H(p) = -p*log(p) - (1-p)*log(1-p)
    """
    probs = torch.sigmoid(logits.squeeze(-1))
    probs = probs.clamp(1e-7, 1 - 1e-7)  # numerical stability
    entropy = -(probs * probs.log() + (1 - probs) * (1 - probs).log())
    return entropy