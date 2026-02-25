# methods/dltta.py
# DLTTA: Dynamic Learning rate adjustment for Test-Time Adaptation
# Reference: IEEE TMI 2022 - "DLTTA: Dynamic Learning Rate for Test-Time Adaptation on Cross-domain Medical Images"
# 
# This implementation is 100% based on the original GitHub code:
# https://github.com/med-air/DLTTA
# - experiments/camelyon17/evaluate/mbtt.py
# - experiments/camelyon17/evaluate/MbPA.py
# - experiments/camelyon17/evaluate/conf.py

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import OrderedDict
from copy import deepcopy

from methods.base import TTAMethod

logger = logging.getLogger(__name__)


class ReplayMemory:
    """
    Memory bank for storing features and predictions.
    Exact implementation from DLTTA GitHub: MbPA.py
    
    Key design choices from original code:
    - Dict with bytes key for O(1) lookup
    - Dot product similarity (not cosine)
    - Mean ensemble of k neighbors
    - Feature dimension: flatten without GAP
    """
    
    def __init__(self, size: int = 800):
        """
        Args:
            size: Maximum number of samples to store (default: 800 from mbtt.py line 14)
        """
        self.memory = {}
        self.size = size
    
    def get_size(self) -> int:
        """MbPA.py line 21-22"""
        return len(self.memory)
    
    def push(self, keys: np.ndarray, logits: np.ndarray):
        """
        Store features and logits in memory bank.
        
        From MbPA.py lines 24-34:
        - Keys are flattened features as bytes
        - Values are logits (numpy arrays)
        - FIFO eviction when size exceeded
        
        Args:
            keys: Feature vectors [B, ...] (numpy array)
            logits: Model outputs [B, num_classes] (numpy array)
        """
        # Flatten features
        batch_size = keys.shape[0]
        dimension = np.prod(keys.shape[1:])  # Total feature dimension
        keys_flat = keys.reshape(batch_size, dimension)
        
        for i in range(batch_size):
            # FIFO eviction (MbPA.py line 31-32)
            if len(self.memory) > self.size:
                self.memory.pop(list(self.memory)[0])
            
            # Store with bytes key (MbPA.py line 33-34)
            self.memory[keys_flat[i].tobytes()] = logits[i]
    
    def _prepare_batch(self, samples: list) -> torch.Tensor:
        """
        Compute mean ensemble of retrieved neighbors.
        
        From MbPA.py lines 36-46:
        ensemble_prediction = sum(samples) / len(samples)
        
        Args:
            samples: List of logit arrays
            
        Returns:
            Mean logits as tensor
        """
        ensemble_prediction = samples[0].copy()
        for logit in samples[1:]:
            ensemble_prediction = ensemble_prediction + logit
        ensemble_prediction = ensemble_prediction / len(samples)
        return torch.FloatTensor(ensemble_prediction)
    
    def get_neighbours(self, keys: np.ndarray, k: int = 4) -> torch.Tensor:
        """
        Returns samples from buffer using nearest neighbour approach.
        
        From MbPA.py lines 49-72:
        - Dot product similarity
        - Top-k retrieval
        - Mean ensemble
        
        Args:
            keys: Query features [B, ...] (numpy array)
            k: Number of neighbors (default: 4 from mbtt.py line 65)
            
        Returns:
            Mean logits of k nearest neighbors [B, num_classes]
        """
        samples = []
        
        # Flatten query keys
        batch_size = keys.shape[0]
        dimension = np.prod(keys.shape[1:])
        keys_flat = keys.reshape(batch_size, dimension)
        
        # Prepare stored keys matrix (MbPA.py lines 57-59)
        total_keys = len(self.memory)
        all_keys = np.frombuffer(
            np.asarray(list(self.memory.keys())), dtype=np.float32
        ).reshape(total_keys, dimension)
        
        for key in keys_flat:
            # Dot product similarity (MbPA.py line 63)
            similarity_scores = np.dot(all_keys, key.T)
            
            # Top-k retrieval (MbPA.py lines 64-65)
            k_neighbour_indices = np.argpartition(similarity_scores, -k)[-k:]
            k_neighbour_keys = all_keys[k_neighbour_indices]
            
            # Get logits for neighbors (MbPA.py lines 66-67)
            neighbours = [self.memory[nkey.tobytes()] for nkey in k_neighbour_keys]
            
            # Mean ensemble (MbPA.py line 68)
            batch = self._prepare_batch(neighbours)
            samples.append(batch)
        
        return torch.stack(samples)
    
    def clear(self):
        self.memory.clear()


@torch.jit.script
def softmax_entropy(x: torch.Tensor) -> torch.Tensor:
    """
    Entropy of softmax distribution from logits.
    Exact implementation from mbtt.py lines 50-53
    """
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)


class DLTTA(TTAMethod):
    """
    DLTTA: Dynamic Learning rate Test-Time Adaptation
    
    Exact implementation from DLTTA GitHub:
    - mbtt.py: forward_and_adapt, configure_model, collect_params
    - MbPA.py: ReplayMemory
    - conf.py: hyperparameters
    
    Key algorithm (mbtt.py lines 56-92):
    1. Forward pass to get predictions and features
    2. If memory_size > buffer_size:
       - Retrieve k=4 nearest neighbors
       - Compute symmetric KL divergence with temperature scaling
       - Dynamic LR: lr = diff_loss * base_lr
    3. Entropy minimization loss & update
    4. Re-forward for final output (important!)
    5. Store updated predictions in memory
    
    Hyperparameters (conf.py):
    - LR: 0.001 (line 46)
    - Optimizer: Adam (line 49)
    - Beta: 0.9 (line 52)
    - Memory Size: 800 (mbtt.py line 14)
    - K Neighbors: 4 (mbtt.py line 65)
    - Temperature: 2 (mbtt.py line 69: logits/2)
    """
    
    def __init__(self, cfg, model, num_classes):
        # DLTTA specific config (extract before super().__init__)
        self.dltta_cfg = getattr(cfg, 'DLTTA', None)
        
        # Get hyperparameters (GitHub verified values as defaults)
        if self.dltta_cfg is not None:
            self.base_lr = float(getattr(self.dltta_cfg, 'LR', 0.001))
            self.buffer_size = int(getattr(self.dltta_cfg, 'MEMORY_SIZE', 800))
            self.k_neighbors = int(getattr(self.dltta_cfg, 'K_NEIGHBORS', 4))
            self.beta = float(getattr(self.dltta_cfg, 'BETA', 0.9))
            self.temperature = float(getattr(self.dltta_cfg, 'TEMPERATURE', 2.0))
        else:
            # GitHub verified defaults
            self.base_lr = 0.001      # conf.py line 46
            self.buffer_size = 800    # mbtt.py line 14
            self.k_neighbors = 4      # mbtt.py line 65
            self.beta = 0.9           # conf.py line 52
            self.temperature = 2.0    # mbtt.py line 69
        
        # Initialize parent class
        super().__init__(cfg, model, num_classes)
        
        # Initialize memory bank (mbtt.py line 24)
        self.memory = ReplayMemory(self.buffer_size)
        
        # Feature extraction hook
        self.features = None
        self._register_hooks()
        
        # Track statistics
        self.adaptation_count = 0
        
        logger.info(f"DLTTA initialized (GitHub exact implementation):")
        logger.info(f"  - Base LR: {self.base_lr}")
        logger.info(f"  - Buffer Size: {self.buffer_size}")
        logger.info(f"  - K Neighbors: {self.k_neighbors}")
        logger.info(f"  - Temperature: {self.temperature}")
        logger.info(f"  - Optimizer: Adam (beta={self.beta})")
    
    def _get_method_steps(self, cfg):
        """Override to check DLTTA config for STEPS."""
        if self.dltta_cfg is not None and hasattr(self.dltta_cfg, 'STEPS'):
            return self.dltta_cfg.STEPS
        return super()._get_method_steps(cfg)
    
    def _register_hooks(self):
        """
        Register forward hooks to extract features.
        
        Original uses: model.module.features(x) for DenseNet
        We register hook on the appropriate layer based on architecture.
        
        IMPORTANT: Original does NOT apply GAP - features are flattened directly.
        DenseNet121 features output: [B, 1024, 3, 3] -> flatten -> [B, 9216]
        """
        
        def hook_fn(module, input, output):
            # Store features WITHOUT GAP (matching original MbPA.py)
            # Original: dimension = 1024*3*3 for DenseNet
            self.features = output
        
        hook_registered = False
        
        # DenseNet style (original uses this)
        if hasattr(self.model, 'features'):
            self.model.features.register_forward_hook(hook_fn)
            hook_registered = True
            logger.debug("Hook registered on features (DenseNet style)")
        
        # ResNet style
        elif hasattr(self.model, 'layer4'):
            self.model.layer4.register_forward_hook(hook_fn)
            hook_registered = True
            logger.debug("Hook registered on layer4 (ResNet style)")
        
        # Try model.model wrapper
        elif hasattr(self.model, 'model'):
            inner = self.model.model
            if hasattr(inner, 'features'):
                inner.features.register_forward_hook(hook_fn)
                hook_registered = True
                logger.debug("Hook registered on model.model.features")
            elif hasattr(inner, 'layer4'):
                inner.layer4.register_forward_hook(hook_fn)
                hook_registered = True
                logger.debug("Hook registered on model.model.layer4")
        
        # Try backbone wrapper
        elif hasattr(self.model, 'backbone'):
            backbone = self.model.backbone
            if hasattr(backbone, 'features'):
                backbone.features.register_forward_hook(hook_fn)
                hook_registered = True
                logger.debug("Hook registered on backbone.features")
            elif hasattr(backbone, 'layer4'):
                backbone.layer4.register_forward_hook(hook_fn)
                hook_registered = True
                logger.debug("Hook registered on backbone.layer4")
        
        if not hook_registered:
            logger.warning("Could not find standard feature layer for hook!")
    
    def configure_model(self):
        """
        Configure model for DLTTA.
        Exact implementation from mbtt.py lines 121-130
        
        Key points:
        - model.train() (not eval!)
        - Only BN parameters trainable
        - track_running_stats = False
        - running_mean/var = None
        """
        self.model.train()  # mbtt.py line 123
        self.model.requires_grad_(False)  # mbtt.py line 124
        
        for m in self.model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.requires_grad_(True)  # mbtt.py line 127
                m.track_running_stats = False  # mbtt.py line 128
                m.running_mean = None  # mbtt.py line 129
                m.running_var = None  # mbtt.py line 130
    
    def collect_params(self):
        """
        Collect BatchNorm parameters for adaptation.
        Exact implementation from mbtt.py lines 97-107
        """
        params = []
        names = []
        for nm, m in self.model.named_modules():
            if isinstance(m, nn.BatchNorm2d):
                for np_name, p in m.named_parameters():
                    if np_name in ['weight', 'bias']:  # mbtt.py line 104
                        params.append(p)
                        names.append(f"{nm}.{np_name}")
        
        logger.info(f"DLTTA: Collected {len(params)} BatchNorm parameters")
        return params, names
    
    def setup_optimizer(self):
        """
        Setup optimizer for DLTTA.
        
        LR: DLTTA.LR에서 가져옴 (self.base_lr)
        BETA: DLTTA.BETA에서 가져옴 (self.beta) - Adam/AdamW의 beta1로 사용
        Optimizer 종류: OPTIM.METHOD에 따라 결정
        """
        if len(self.params) == 0:
            return None
        
        # Optimizer 종류는 OPTIM.METHOD에 따라 결정
        method = getattr(self.cfg.OPTIM, 'METHOD', 'Adam') if hasattr(self.cfg, 'OPTIM') else 'Adam'
        weight_decay = getattr(self.cfg.OPTIM, 'WEIGHT_DECAY', 0.0) if hasattr(self.cfg, 'OPTIM') else 0.0
        
        if method == 'Adam':
            logger.info(f"DLTTA optimizer: Adam(lr={self.base_lr}, betas=({self.beta}, 0.999))")
            return torch.optim.Adam(
                self.params,
                lr=self.base_lr,
                betas=(self.beta, 0.999),
                weight_decay=weight_decay
            )
        elif method == 'AdamW':
            logger.info(f"DLTTA optimizer: AdamW(lr={self.base_lr}, betas=({self.beta}, 0.999))")
            return torch.optim.AdamW(
                self.params,
                lr=self.base_lr,
                betas=(self.beta, 0.999),
                weight_decay=weight_decay
            )
        else:  # SGD
            momentum = getattr(self.cfg.OPTIM, 'MOMENTUM', 0.9) if hasattr(self.cfg, 'OPTIM') else 0.9
            logger.info(f"DLTTA optimizer: SGD(lr={self.base_lr}, momentum={momentum})")
            return torch.optim.SGD(
                self.params,
                lr=self.base_lr,
                momentum=momentum,
                weight_decay=weight_decay
            )
    
    @torch.enable_grad()
    def forward_and_adapt(self, x):
        """
        Forward pass with dynamic learning rate adaptation.
        
        EXACT implementation from mbtt.py lines 56-92:
        
        1. outputs = model(x)
        2. features = model.module.features(x)
        3. if memory_size > buffer_size:
              - retrieved = memory.get_neighbours(features, k=4)
              - past_labels = softmax(past_logits)
              - current_labels = softmax(current_logits / 2)  # Temperature!
              - diff_loss = symmetric_KL
              - lr = diff_loss * base_lr
        4. loss = softmax_entropy(outputs).mean()
        5. loss.backward()
        6. optimizer.step()
        7. optimizer.zero_grad()
        8. outputs = model(x)  # Re-forward!
        9. memory.push(features, logits)  # Store after update
        10. return outputs
        
        Args:
            x: Input images [B, C, H, W] or list of tensors
            
        Returns:
            Model outputs (logits) after adaptation
        """
        # Handle list input (from base class forward())
        if isinstance(x, list):
            x = x[0]
        
        self.adaptation_count += 1
        
        # Step 1: Forward pass (mbtt.py line 59)
        outputs = self.model(x)
        
        # Step 2: Get features (mbtt.py line 60)
        # Features are captured by hook during forward pass
        if self.features is None:
            logger.warning("Features not captured by hook!")
            features_np = outputs.detach().cpu().numpy()
        else:
            features_np = self.features.detach().cpu().numpy()
        
        # Step 3: Dynamic LR adjustment (mbtt.py lines 62-76)
        memory_size = self.memory.get_size()
        
        if memory_size > self.buffer_size:  # Note: > not >= (mbtt.py line 62)
            with torch.no_grad():
                # Retrieve neighbors (mbtt.py line 65)
                retrieved_batches = self.memory.get_neighbours(features_np, k=self.k_neighbors)
                pseudo_past_logits = retrieved_batches.to(outputs.device)
                pseudo_current_logits = outputs
                
                # Softmax with temperature scaling (mbtt.py lines 68-69)
                # IMPORTANT: current uses temperature=2, past does not!
                pseudo_past_labels = F.softmax(pseudo_past_logits, dim=1)
                pseudo_current_labels = F.softmax(pseudo_current_logits / self.temperature, dim=1)
                
                # Symmetric KL divergence (mbtt.py line 70)
                diff_loss = (
                    F.kl_div(pseudo_past_labels.log(), pseudo_current_labels, reduction='none') +
                    F.kl_div(pseudo_current_labels.log(), pseudo_past_labels, reduction='none')
                ) / 2
                
                # Sum over classes, mean over batch (mbtt.py lines 71-73)
                diff_loss = torch.sum(diff_loss, dim=1)
                diff_loss = diff_loss.cpu().numpy().tolist()
                diff_loss = sum(diff_loss) / len(diff_loss)
                
                # Update learning rate (mbtt.py lines 75-76)
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = diff_loss * self.base_lr
        
        # Step 4-7: Entropy loss and update (mbtt.py lines 79-83)
        if self.num_classes == 1:
            # Binary classification - use binary entropy
            probs = torch.sigmoid(outputs)
            probs = probs.clamp(min=1e-8, max=1-1e-8)
            loss = (-probs * torch.log(probs) - (1 - probs) * torch.log(1 - probs)).mean()
        else:
            # Multi-class - use softmax entropy (mbtt.py line 79)
            loss = softmax_entropy(outputs)
            loss = loss.mean(0)  # mbtt.py line 80
        
        loss.backward()  # mbtt.py line 81
        self.optimizer.step()  # mbtt.py line 82
        self.optimizer.zero_grad()  # mbtt.py line 83 (after step!)
        
        # Step 8: Re-forward for final output (mbtt.py line 84)
        outputs = self.model(x)
        
        # Step 9: Store in memory after update (mbtt.py lines 86-89)
        with torch.no_grad():
            pseudo_logits = self.model(x)  # mbtt.py line 87
            # Get fresh features after update
            keys = self.features.detach().cpu().numpy() if self.features is not None else features_np
            self.memory.push(keys, pseudo_logits.cpu().numpy())  # mbtt.py line 89
        
        return outputs
    
    def reset(self):
        """Reset model, optimizer, and memory bank (mbtt.py lines 42-47)"""
        super().reset()
        self.memory = ReplayMemory(self.buffer_size)  # mbtt.py line 45
        self.adaptation_count = 0
        logger.debug("DLTTA reset: model, optimizer, and memory cleared")
    
    def get_adaptation_stats(self) -> dict:
        """Get adaptation statistics for logging."""
        return {
            'total_adaptations': self.adaptation_count,
            'memory_size': self.memory.get_size(),
            'memory_capacity': self.buffer_size,
        }