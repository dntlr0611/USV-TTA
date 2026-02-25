# 전역 변수로 seed 생성.
import random
import numpy as np
import torch
import os

global_seed = 42

def set_seed(seed=None):
    """
    모든 랜덤 프로세스에 시드를 설정하여 재현성을 확보합니다.
    a
    Args:
        seed (int): 설정할 시드 값
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # 다중 GPU 환경을 위한 설정
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)