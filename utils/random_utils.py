"""
随机种子工具
职责：设置所有随机数生成器的种子
"""

import random
import numpy as np
import torch


def set_random_seed(seed):
    """
    设置所有随机种子（保证实验可复现）
    
    Args:
        seed: 随机种子
    
    Example:
        >>> set_random_seed(42)
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # 可选：设置cudnn为确定性模式（会降低速度）
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False


def worker_init_fn(worker_id, seed=0):
    """
    DataLoader worker初始化函数
    用于确保每个worker有不同的随机种子
    
    Args:
        worker_id: worker ID
        seed: 基础种子
    
    Example:
        >>> DataLoader(..., worker_init_fn=lambda x: worker_init_fn(x, seed=42))
    """
    worker_seed = seed + worker_id
    np.random.seed(worker_seed)
    random.seed(worker_seed)