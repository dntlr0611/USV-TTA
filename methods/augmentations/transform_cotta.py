import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.transforms.functional as F
from PIL import Image
import numpy as np

def get_tta_transforms(dataset_name):
    """
    의료영상에 적합한 TTA transforms for CoTTA
    """
    if "ultrasound" in dataset_name.lower() or "medical" in dataset_name.lower():
        return MedicalTTATransform()
    else:
        return StandardTTATransform()

class MedicalTTATransform:
    """의료영상을 위한 안전한 TTA augmentation"""
    
    def __init__(self):
        # 의료영상에 적합한 가벼운 augmentation
        self.transforms = [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=5),  # 작은 회전
            transforms.ColorJitter(brightness=0.1, contrast=0.1),  # 약한 색상 변화
        ]
    
    def __call__(self, x):
        """
        Input: torch.Tensor [B, C, H, W]
        Output: augmented torch.Tensor [B, C, H, W]
        """
        device = x.device
        
        # tensor를 PIL로 변환
        if x.dim() == 4:
            # batch의 첫 번째 이미지만 처리 (CoTTA에서는 보통 batch size 1)
            x_pil = transforms.ToPILImage()(x[0].cpu())
        else:
            x_pil = transforms.ToPILImage()(x.cpu())
        
        # 랜덤하게 augmentation 선택
        aug_idx = torch.randint(0, len(self.transforms), (1,)).item()
        augmented = self.transforms[aug_idx](x_pil)
        
        # 다시 tensor로 변환
        augmented_tensor = transforms.ToTensor()(augmented).to(device)
        
        # 원래 shape 유지
        if x.dim() == 4:
            return augmented_tensor.unsqueeze(0)
        else:
            return augmented_tensor

class StandardTTATransform:
    """일반적인 TTA augmentation"""
    
    def __init__(self):
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
        ])
    
    def __call__(self, x):
        device = x.device
        if x.dim() == 4:
            return self.transform(x[0].cpu()).unsqueeze(0).to(device)
        else:
            return self.transform(x.cpu()).to(device)