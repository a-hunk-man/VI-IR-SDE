"""
噪声调度策略
"""

import math
import torch


def constant_schedule(timesteps, v=1.0):
    """
    常数调度
    
    Args:
        timesteps: 时间步数
        v: 常数值
    
    Returns:
        schedule: (T+1,) tensor
    """
    timesteps = timesteps + 1  # T from 1 to T
    return torch.ones(timesteps, dtype=torch.float32) * v


def linear_schedule(timesteps, beta_start=None, beta_end=None):
    """
    线性调度
    
    Args:
        timesteps: 时间步数
        beta_start: 起始beta值
        beta_end: 结束beta值
    
    Returns:
        schedule: (T+1,) tensor
    """
    timesteps = timesteps + 1
    scale = 1000 / timesteps
    
    if beta_start is None:
        beta_start = scale * 0.0001
    if beta_end is None:
        beta_end = scale * 0.02
    
    return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32)


def cosine_schedule(timesteps, s=0.008):
    """
    余弦调度（改进的噪声调度）
    
    Args:
        timesteps: 时间步数
        s: 偏移参数
    
    Returns:
        schedule: (T+1,) tensor
    """
    timesteps = timesteps + 2  # for truncating from 1 to -1
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float32)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - alphas_cumprod[1:-1]
    return betas


def quadratic_schedule(timesteps, beta_start=0.0001, beta_end=0.02):
    """
    二次调度
    
    Args:
        timesteps: 时间步数
        beta_start: 起始值
        beta_end: 结束值
    
    Returns:
        schedule: (T+1,) tensor
    """
    timesteps = timesteps + 1
    return torch.linspace(beta_start**0.5, beta_end**0.5, timesteps, dtype=torch.float32) ** 2


# ==================== Schedule注册表 ====================

SCHEDULE_REGISTRY = {
    'constant': constant_schedule,
    'linear': linear_schedule,
    'cosine': cosine_schedule,
    'quadratic': quadratic_schedule,
}


def get_schedule(name, timesteps, **kwargs):
    """
    获取调度函数
    
    Args:
        name: 调度名称
        timesteps: 时间步数
        **kwargs: 其他参数
    
    Returns:
        schedule: (T+1,) tensor
    
    Example:
        >>> schedule = get_schedule('cosine', 100)
    """
    if name not in SCHEDULE_REGISTRY:
        raise ValueError(
            f"Unknown schedule: {name}. "
            f"Available: {list(SCHEDULE_REGISTRY.keys())}"
        )
    
    schedule_fn = SCHEDULE_REGISTRY[name]
    return schedule_fn(timesteps, **kwargs)


def register_schedule(name, schedule_fn):
    """
    注册新的调度函数
    
    Args:
        name: 调度名称
        schedule_fn: 调度函数
    
    Example:
        >>> def my_schedule(timesteps):
        >>>     return torch.ones(timesteps + 1)
        >>> register_schedule('my_schedule', my_schedule)
    """
    SCHEDULE_REGISTRY[name] = schedule_fn