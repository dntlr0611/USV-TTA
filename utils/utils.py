# /data_local/code/tta_study/utils/utils.py 에 저장될 내용
import torch
import torch.nn.functional as F

def binary_entropy(logits):
    """Binary classification용 entropy"""
    # logits를 probability로 변환
    probs = torch.sigmoid(logits).squeeze(-1)
    probs = torch.clamp(probs, 1e-8, 1.0 - 1e-8)
    
    # Binary entropy: -p*log(p) - (1-p)*log(1-p)
    entropy = -(probs * torch.log(probs) + (1 - probs) * torch.log(1 - probs))
    
    # NaN 체크
    if torch.isnan(entropy).any():
        print(f"NaN detected in binary_entropy: probs range [{probs.min():.6f}, {probs.max():.6f}]")
        entropy = torch.nan_to_num(entropy, nan=0.0)
    
    return entropy

def binary_cross_entropy_loss(student_logits, teacher_logits):
    """Binary classification용 KL divergence"""
    student_probs = torch.sigmoid(student_logits).squeeze(-1)
    teacher_probs = torch.sigmoid(teacher_logits).squeeze(-1)
    
    # Numerical stability
    student_probs = torch.clamp(student_probs, 1e-8, 1.0 - 1e-8)
    teacher_probs = torch.clamp(teacher_probs, 1e-8, 1.0 - 1e-8)
    
    # KL divergence for binary distributions
    kl_loss = teacher_probs * torch.log(teacher_probs / student_probs) + \
              (1 - teacher_probs) * torch.log((1 - teacher_probs) / (1 - student_probs))
    
    return kl_loss
