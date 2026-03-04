"""
模型相关工具函数
职责：
1. 网络信息获取和打印
2. 模型权重保存/加载
3. 训练状态保存/恢复
4. 学习率相关操作

注意：这些是通用工具，不依赖特定模型
"""

import os
import torch
import torch.nn as nn
from torch.nn.parallel import DataParallel, DistributedDataParallel
from collections import OrderedDict
import logging

logger = logging.getLogger('base')


# ==================== 网络信息 ====================

def get_network_description(network):
    """
    获取网络描述信息
    
    Args:
        network: 网络模型
    
    Returns:
        s: 网络结构字符串
        n: 参数总数
    """
    if isinstance(network, (DataParallel, DistributedDataParallel)):
        network = network.module
    
    s = str(network)
    n = sum(p.numel() for p in network.parameters())
    
    return s, n


def print_network_info(network, network_name='Network'):
    """
    打印网络信息
    
    Args:
        network: 网络模型
        network_name: 网络名称
    """
    s, n = get_network_description(network)
    
    if isinstance(network, (DataParallel, DistributedDataParallel)):
        net_struc_str = f"{network.__class__.__name__} - {network.module.__class__.__name__}"
    else:
        net_struc_str = network.__class__.__name__
    
    logger.info(f"{network_name} structure: {net_struc_str}, with parameters: {n:,d}")
    logger.info(s)


# ==================== 模型保存/加载 ====================

def save_network(network, save_path):
    """
    保存网络权重
    
    Args:
        network: 网络模型
        save_path: 完整保存路径（包含文件名）
    
    Example:
        >>> save_network(model, 'experiments/exp1/models/10000_G.pth')
    """
    # 处理DataParallel
    if isinstance(network, (DataParallel, DistributedDataParallel)):
        network = network.module
    
    # 转到CPU并保存
    state_dict = network.state_dict()
    state_dict_cpu = OrderedDict()
    for key, param in state_dict.items():
        state_dict_cpu[key] = param.cpu()
    
    # 确保目录存在
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    torch.save(state_dict_cpu, save_path)
    logger.info(f"✅ Model saved to {save_path}")


def load_network(network, load_path, strict=True):
    """
    加载网络权重
    
    Args:
        network: 网络模型
        load_path: 加载路径
        strict: 是否严格匹配键
    
    Example:
        >>> load_network(model, 'pretrained/model.pth', strict=True)
    """
    if not os.path.exists(load_path):
        logger.warning(f"⚠️  Model file not found: {load_path}")
        return False
    
    # 处理DataParallel
    if isinstance(network, (DataParallel, DistributedDataParallel)):
        network = network.module
    
    # 加载权重
    state_dict = torch.load(load_path, map_location='cpu')
    
    # 清理'module.'前缀（处理DataParallel保存的模型）
    state_dict_clean = OrderedDict()
    for k, v in state_dict.items():
        if k.startswith('module.'):
            state_dict_clean[k[7:]] = v
        else:
            state_dict_clean[k] = v
    
    network.load_state_dict(state_dict_clean, strict=strict)
    logger.info(f"✅ Model loaded from {load_path}")
    return True


# ==================== 训练状态保存/恢复 ====================

def save_training_state(epoch, iter_step, schedulers, optimizers, save_dir):
    """
    保存训练状态（优化器、调度器等）
    
    Args:
        epoch: 当前epoch
        iter_step: 当前迭代步数
        schedulers: 学习率调度器列表
        optimizers: 优化器列表
        save_dir: 保存目录
    
    Example:
        >>> save_training_state(10, 5000, [scheduler], [optimizer], 'experiments/exp1/training_state')
    """
    state = {
        'epoch': epoch,
        'iter': iter_step,
        'schedulers': [s.state_dict() for s in schedulers],
        'optimizers': [o.state_dict() for o in optimizers]
    }
    
    save_filename = f"{iter_step}.state"
    save_path = os.path.join(save_dir, save_filename)
    
    os.makedirs(save_dir, exist_ok=True)
    torch.save(state, save_path)
    logger.info(f"✅ Training state saved to {save_path}")


def load_training_state(load_path, schedulers, optimizers):
    """
    恢复训练状态
    
    Args:
        load_path: 加载路径
        schedulers: 学习率调度器列表
        optimizers: 优化器列表
    
    Returns:
        resume_state: 训练状态字典（包含epoch和iter信息）
        如果加载失败返回None
    
    Example:
        >>> state = load_training_state('path/to/5000.state', [scheduler], [optimizer])
        >>> if state:
        >>>     start_epoch = state['epoch']
        >>>     start_iter = state['iter']
    """
    if not os.path.exists(load_path):
        logger.warning(f"⚠️  Training state file not found: {load_path}")
        return None
    
    resume_state = torch.load(load_path, map_location='cpu')
    
    # 恢复优化器
    resume_optimizers = resume_state['optimizers']
    assert len(resume_optimizers) == len(optimizers), \
        f"Wrong length of optimizers: expected {len(optimizers)}, got {len(resume_optimizers)}"
    for i, o in enumerate(resume_optimizers):
        optimizers[i].load_state_dict(o)
    
    # 恢复调度器
    resume_schedulers = resume_state['schedulers']
    assert len(resume_schedulers) == len(schedulers), \
        f"Wrong length of schedulers: expected {len(schedulers)}, got {len(resume_schedulers)}"
    for i, s in enumerate(resume_schedulers):
        schedulers[i].load_state_dict(s)
    
    logger.info(f"✅ Training state loaded from {load_path}")
    logger.info(f"   Resuming from epoch {resume_state['epoch']}, iter {resume_state['iter']}")
    
    return resume_state


# ==================== 学习率相关 ====================

def get_current_learning_rate(optimizer):
    """
    获取当前学习率
    
    Args:
        optimizer: 优化器
    
    Returns:
        lr: 当前学习率（返回第一个参数组的学习率）
    """
    return optimizer.param_groups[0]['lr']


def get_all_learning_rates(optimizer):
    """
    获取所有参数组的学习率
    
    Args:
        optimizer: 优化器
    
    Returns:
        lrs: 学习率列表
    """
    return [pg['lr'] for pg in optimizer.param_groups]


def set_learning_rate(optimizer, lr):
    """
    设置学习率
    
    Args:
        optimizer: 优化器
        lr: 学习率值（float）或学习率列表（list）
    
    Example:
        >>> set_learning_rate(optimizer, 0.001)  # 所有参数组
        >>> set_learning_rate(optimizer, [0.001, 0.0001])  # 不同参数组
    """
    if isinstance(lr, (list, tuple)):
        # 为不同参数组设置不同学习率
        assert len(lr) == len(optimizer.param_groups), \
            f"Learning rate list length {len(lr)} doesn't match param_groups {len(optimizer.param_groups)}"
        for param_group, lr_value in zip(optimizer.param_groups, lr):
            param_group['lr'] = lr_value
    else:
        # 所有参数组使用相同学习率
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr


def warmup_learning_rate(optimizer, cur_iter, warmup_iter):
    """
    学习率线性warmup
    
    Args:
        optimizer: 优化器
        cur_iter: 当前迭代次数
        warmup_iter: warmup总迭代次数
    
    Example:
        >>> # 前1000步进行warmup
        >>> if current_iter < 1000:
        >>>     warmup_learning_rate(optimizer, current_iter, 1000)
    """
    if cur_iter >= warmup_iter:
        return
    
    # 获取初始学习率（需要在optimizer初始化时设置）
    if 'initial_lr' not in optimizer.param_groups[0]:
        # 如果没有设置initial_lr，使用当前lr作为目标lr
        for pg in optimizer.param_groups:
            pg['initial_lr'] = pg['lr']
    
    init_lrs = [pg['initial_lr'] for pg in optimizer.param_groups]
    
    # 线性warmup: lr = init_lr * (cur_iter / warmup_iter)
    warmup_lrs = [lr * cur_iter / warmup_iter for lr in init_lrs]
    
    # 设置学习率
    set_learning_rate(optimizer, warmup_lrs)


# ==================== 梯度相关 ====================

def clip_gradients(network, max_norm=1.0):
    """
    梯度裁剪
    
    Args:
        network: 网络模型
        max_norm: 最大梯度范数
    
    Returns:
        total_norm: 裁剪前的总梯度范数
    """
    if isinstance(network, (DataParallel, DistributedDataParallel)):
        network = network.module
    
    total_norm = nn.utils.clip_grad_norm_(network.parameters(), max_norm)
    return total_norm


def get_gradient_norm(network):
    """
    获取梯度范数
    
    Args:
        network: 网络模型
    
    Returns:
        total_norm: 总梯度范数
    """
    if isinstance(network, (DataParallel, DistributedDataParallel)):
        network = network.module
    
    total_norm = 0.0
    for p in network.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    total_norm = total_norm ** 0.5
    
    return total_norm