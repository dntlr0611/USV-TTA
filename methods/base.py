import logging
import torch
import torch.nn as nn
from torch.nn.utils.weight_norm import WeightNorm
from copy import deepcopy

logger = logging.getLogger(__name__)


def safe_train_mode(model):
    """BatchNorm 레이어만 train 모드로, 나머지는 eval 유지"""
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)):
            module.train()


class TTAMethod(nn.Module):
    def __init__(self, cfg, model, num_classes):
        super().__init__()
        self.cfg = cfg
        self.model = model
        self.num_classes = num_classes
        self.is_binary = (num_classes == 1)  # Binary classification flag
        
        # Config 접근
        self.episodic = getattr(cfg, 'EPISODIC', False)
        self.dataset_name = getattr(cfg.CORRUPTION, 'DATASET', 'ultrasound') if hasattr(cfg, 'CORRUPTION') else 'ultrasound'
        
        # STEPS
        self.steps = self._get_method_steps(cfg)
        assert self.steps > 0, "requires >= 1 step(s) to forward and update"

        # Configure model and optimizer
        self.configure_model()
        self.params, param_names = self.collect_params()
        self.optimizer = self.setup_optimizer() if len(self.params) > 0 else None
        self.print_amount_trainable_params()

        # Sliding window for single sample TTA
        self.input_buffer = None
        self.window_length = getattr(cfg.TEST, 'WINDOW_LENGTH', 64) if hasattr(cfg, 'TEST') else 64
        
        device = next(model.parameters()).device
        self.pointer = torch.tensor([0], dtype=torch.long, device=device)
        self.has_bn = any([isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)) for m in model.modules()])

        self.models = [self.model]
        self.model_states, self.optimizer_state = self.copy_model_and_optimizer()

    def _get_method_steps(self, cfg):
        """각 TTA 방법별 STEPS 가져오기"""
        method_configs = ['TENT', 'COTTA', 'SAR', 'EATA', 'DLTTA', 'UncertaintySteeringVectorTTA']
        for method in method_configs:
            if hasattr(cfg, method):
                method_cfg = getattr(cfg, method)
                if hasattr(method_cfg, 'STEPS'):
                    return method_cfg.STEPS
        
        if hasattr(cfg, 'OPTIM') and hasattr(cfg.OPTIM, 'STEPS'):
            return cfg.OPTIM.STEPS
        return 1

    def _get_method_lr(self):
        """메서드별 독립 LR 가져오기"""
        method_name = self.__class__.__name__.upper()
        
        # 메서드별 LR 확인
        if hasattr(self.cfg, method_name) and hasattr(getattr(self.cfg, method_name), 'LR'):
            return getattr(getattr(self.cfg, method_name), 'LR')
        
        # DLTTA 특수 처리
        if method_name == 'DLTTA' and hasattr(self.cfg, 'DLTTA') and hasattr(self.cfg.DLTTA, 'LR'):
            return self.cfg.DLTTA.LR

        # Fallback: OPTIM.LR
        if hasattr(self.cfg, 'OPTIM') and hasattr(self.cfg.OPTIM, 'LR'):
            return self.cfg.OPTIM.LR
        
        return 1e-4

    def forward(self, x):
        if self.episodic:
            self.reset()

        x = x if isinstance(x, list) else [x]

        if x[0].shape[0] == 1:  # single sample TTA
            if self.input_buffer is None:
                self.input_buffer = [x_item for x_item in x]
                self.change_mode_of_batchnorm1d(self.models, to_train_mode=False)
            elif self.input_buffer[0].shape[0] < self.window_length:
                self.input_buffer = [torch.cat([self.input_buffer[i], x_item], dim=0) for i, x_item in enumerate(x)]
                self.change_mode_of_batchnorm1d(self.models, to_train_mode=True)
            else:
                for i, x_item in enumerate(x):
                    self.input_buffer[i][self.pointer] = x_item

            if self.pointer == (self.window_length - 1):
                for _ in range(self.steps):
                    outputs = self.forward_and_adapt(self.input_buffer)
                outputs = outputs[self.pointer.long()]
            else:
                if self.has_bn:
                    outputs = self.forward_sliding_window(self.input_buffer)
                    outputs = outputs[self.pointer.long()]
                else:
                    outputs = self.forward_sliding_window(x)

            self.pointer += 1
            self.pointer %= self.window_length
        else:
            for _ in range(self.steps):
                outputs = self.forward_and_adapt(x)

        return outputs

    @torch.enable_grad()
    def forward_and_adapt(self, x):
        raise NotImplementedError

    @torch.no_grad()
    def forward_sliding_window(self, x):
        imgs_test = x[0]
        return self.model(imgs_test)

    def configure_model(self):
        raise NotImplementedError

    def collect_params(self):
        """Collect trainable BatchNorm parameters"""
        params = []
        names = []
        for nm, m in self.model.named_modules():
            for np, p in m.named_parameters():
                if np in ['weight', 'bias'] and p.requires_grad:
                    params.append(p)
                    names.append(f"{nm}.{np}")
        return params, names

    def setup_optimizer(self):
        """메서드별 LR + OPTIM.METHOD 기반 옵티마이저 설정"""
        if len(self.params) == 0:
            return None
            
        optim_cfg = getattr(self.cfg, 'OPTIM', None)
        
        if optim_cfg is None:
            return torch.optim.AdamW(self.params, lr=1e-4, weight_decay=1e-3)
        
        def safe_float(value, default):
            try:
                return float(value) if value is not None else default
            except (ValueError, TypeError):
                return default
        
        # 메서드별 LR 사용
        lr = self._get_method_lr()
        weight_decay = safe_float(getattr(optim_cfg, 'WEIGHT_DECAY', None), 0.0)
        method = getattr(optim_cfg, 'METHOD', 'Adam')
        
        if method == 'AdamW':
            beta1 = safe_float(getattr(optim_cfg, 'BETA', getattr(optim_cfg, 'BETA1', None)), 0.9)
            beta2 = safe_float(getattr(optim_cfg, 'BETA2', None), 0.999)
            return torch.optim.AdamW(self.params, lr=lr, betas=(beta1, beta2), weight_decay=weight_decay)
        
        elif method == 'Adam':
            beta1 = safe_float(getattr(optim_cfg, 'BETA', getattr(optim_cfg, 'BETA1', None)), 0.9)
            beta2 = safe_float(getattr(optim_cfg, 'BETA2', None), 0.999)
            return torch.optim.Adam(self.params, lr=lr, betas=(beta1, beta2), weight_decay=weight_decay)
        
        elif method == 'SGD':
            momentum = safe_float(getattr(optim_cfg, 'MOMENTUM', None), 0.9)
            return torch.optim.SGD(self.params, lr=lr, momentum=momentum, weight_decay=weight_decay)
        
        else:
            logger.warning(f"Unknown optimizer: {method}, using Adam")
            return torch.optim.Adam(self.params, lr=lr, weight_decay=weight_decay)

    def print_amount_trainable_params(self):
        trainable = sum(p.numel() for p in self.params) if len(self.params) > 0 else 0
        total = sum(p.numel() for p in self.model.parameters())
        if total > 0:
            logger.info(f"#Trainable/total: {trainable}/{total} ({trainable/total*100:.2f}%)")

    def reset(self):
        if self.model_states is None:
            raise Exception("cannot reset without saved model state")
        self.load_model_and_optimizer()

    def copy_model_and_optimizer(self):
        model_states = [deepcopy(model.state_dict()) for model in self.models]
        optimizer_state = deepcopy(self.optimizer.state_dict()) if self.optimizer is not None else None
        return model_states, optimizer_state

    def load_model_and_optimizer(self):
        for model, model_state in zip(self.models, self.model_states):
            model.load_state_dict(model_state, strict=True)
        if self.optimizer is not None and self.optimizer_state is not None:
            self.optimizer.load_state_dict(self.optimizer_state)

    @staticmethod
    def copy_model(model):
        try:
            has_weight_norm = False
            weight_norm_hooks = []
            
            for module in model.modules():
                if hasattr(module, '_forward_pre_hooks'):
                    for name, hook in list(module._forward_pre_hooks.items()):
                        if isinstance(hook, WeightNorm):
                            has_weight_norm = True
                            weight_norm_hooks.append((module, name, hook))
            
            if has_weight_norm:
                for module, name, hook in weight_norm_hooks:
                    delattr(module, hook.name)
                copied_model = deepcopy(model)
                for module, name, hook in weight_norm_hooks:
                    hook(module, None)
                return copied_model
            else:
                return deepcopy(model)
        except Exception as e:
            logger.warning(f"Model copy failed: {e}, using deepcopy")
            return deepcopy(model)

    @staticmethod
    def change_mode_of_batchnorm1d(model_list, to_train_mode=True):
        for model in model_list:
            for m in model.modules():
                if isinstance(m, nn.BatchNorm1d):
                    if to_train_mode:
                        m.train()
                    else:
                        m.eval()
