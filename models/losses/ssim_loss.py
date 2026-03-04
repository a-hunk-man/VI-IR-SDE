"""
SSIM相关损失和指标
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from math import exp


def gaussian(window_size, sigma):
    """生成高斯核"""
    gauss = torch.Tensor([
        exp(-(x - window_size//2)**2 / float(2*sigma**2)) 
        for x in range(window_size)
    ])
    return gauss / gauss.sum()


def create_window(window_size, channel=1):
    """创建2D高斯窗口"""
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    return window


def ssim(img1, img2, window_size=11, window=None, size_average=True, full=False, val_range=None):
    """
    计算SSIM
    
    Args:
        img1, img2: (B, C, H, W) 图像tensor
        window_size: 窗口大小
        window: 预计算的窗口
        size_average: 是否平均
        full: 是否返回对比度敏感性
        val_range: 值域范围
    
    Returns:
        ssim_val: SSIM值
        cs: 对比度敏感性（如果full=True）
    """
    # 自动检测值域
    if val_range is None:
        if torch.max(img1) > 128:
            max_val = 255
        else:
            max_val = 1
        
        if torch.min(img1) < -0.5:
            min_val = -1
        else:
            min_val = 0
        
        L = max_val - min_val
    else:
        L = val_range
    
    padd = 0
    (_, channel, height, width) = img1.size()
    
    # 创建窗口
    if window is None:
        real_size = min(window_size, height, width)
        window = create_window(real_size, channel=channel).to(img1.device)
    
    # 计算局部均值
    mu1 = F.conv2d(img1, window, padding=padd, groups=channel)
    mu2 = F.conv2d(img2, window, padding=padd, groups=channel)
    
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2
    
    # 计算局部方差和协方差
    sigma1_sq = F.conv2d(img1 * img1, window, padding=padd, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=padd, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=padd, groups=channel) - mu1_mu2
    
    # SSIM常数
    C1 = (0.01 * L) ** 2
    C2 = (0.03 * L) ** 2
    
    # 对比度敏感性
    v1 = 2.0 * sigma12 + C2
    v2 = sigma1_sq + sigma2_sq + C2
    cs = torch.mean(v1 / v2)
    
    # SSIM
    ssim_map = ((2 * mu1_mu2 + C1) * v1) / ((mu1_sq + mu2_sq + C1) * v2)
    
    if size_average:
        ret = ssim_map.mean()
    else:
        ret = ssim_map.mean(1).mean(1).mean(1)
    
    if full:
        return ret, cs
    return ret


def msssim(img1, img2, window_size=11, size_average=True, val_range=None, normalize=False):
    """
    多尺度SSIM
    
    Args:
        img1, img2: 输入图像
        window_size: 窗口大小
        size_average: 是否平均
        val_range: 值域
        normalize: 是否归一化
    
    Returns:
        ms_ssim: 多尺度SSIM值
    """
    device = img1.device
    weights = torch.FloatTensor([0.0448, 0.2856, 0.3001, 0.2363, 0.1333]).to(device)
    levels = weights.size()[0]
    
    mssim = []
    mcs = []
    
    for _ in range(levels):
        sim, cs = ssim(img1, img2, window_size=window_size, 
                      size_average=size_average, full=True, val_range=val_range)
        mssim.append(sim)
        mcs.append(cs)
        
        # 下采样
        img1 = F.avg_pool2d(img1, (2, 2))
        img2 = F.avg_pool2d(img2, (2, 2))
    
    mssim = torch.stack(mssim)
    mcs = torch.stack(mcs)
    
    # 归一化（避免训练不稳定）
    if normalize:
        mssim = (mssim + 1) / 2
        mcs = (mcs + 1) / 2
    
    # 加权组合
    pow1 = mcs ** weights
    pow2 = mssim ** weights
    output = torch.prod(pow1[:-1] * pow2[-1])
    
    return output


class SSIMLoss(nn.Module):
    """SSIM损失（1 - SSIM）"""
    
    def __init__(self, window_size=11, size_average=True, val_range=None):
        super().__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.val_range = val_range
        self.window = None
    
    def forward(self, pred, target):
        """
        Args:
            pred: 预测图像
            target: 目标图像
        
        Returns:
            loss: 1 - SSIM
        """
        # 缓存窗口
        if self.window is None:
            self.window = create_window(self.window_size, pred.size(1)).to(pred.device)
        
        ssim_val = ssim(pred, target, self.window_size, self.window, 
                       self.size_average, val_range=self.val_range)
        
        return 1 - ssim_val


class MSSSIMLoss(nn.Module):
    """多尺度SSIM损失"""
    
    def __init__(self, window_size=11, size_average=True, val_range=None, normalize=False):
        super().__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.val_range = val_range
        self.normalize = normalize
    
    def forward(self, pred, target):
        ms_ssim_val = msssim(pred, target, self.window_size, 
                            self.size_average, self.val_range, self.normalize)
        return 1 - ms_ssim_val