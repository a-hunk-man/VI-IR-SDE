"""
频域损失函数
"""

import torch
import torch.nn as nn


class AFFTLoss(nn.Module):
    """
    频域L1损失
    
    在频域计算L1损失，有助于保留图像的高频细节
    """
    
    def __init__(self, loss_weight=1.0, reduction='mean'):
        """
        Args:
            loss_weight: 损失权重
            reduction: 'mean', 'sum', or 'none'
        """
        super().__init__()
        self.loss_weight = loss_weight
        self.criterion = nn.L1Loss(reduction=reduction)
    
    def forward(self, pred, target):
        """
        Args:
            pred: (B, C, H, W) 预测图像
            target: (B, C, H, W) 目标图像
        
        Returns:
            loss: 频域L1损失
        """
        # 2D实数FFT
        pred_fft = torch.fft.rfft2(pred)
        target_fft = torch.fft.rfft2(target)
        
        # 取幅度谱
        pred_fft_abs = torch.abs(pred_fft)
        target_fft_abs = torch.abs(target_fft)
        
        # 计算L1损失
        loss = self.criterion(pred_fft_abs, target_fft_abs)
        
        return self.loss_weight * loss


class FrequencyLoss(nn.Module):
    """
    频域损失（支持幅度和相位）
    """
    
    def __init__(
        self,
        loss_weight=1.0,
        use_magnitude=True,
        use_phase=False,
        reduction='mean'
    ):
        """
        Args:
            loss_weight: 损失权重
            use_magnitude: 是否使用幅度损失
            use_phase: 是否使用相位损失
            reduction: 损失聚合方式
        """
        super().__init__()
        self.loss_weight = loss_weight
        self.use_magnitude = use_magnitude
        self.use_phase = use_phase
        self.criterion = nn.L1Loss(reduction=reduction)
    
    def forward(self, pred, target):
        """
        Args:
            pred: (B, C, H, W) 预测图像
            target: (B, C, H, W) 目标图像
        
        Returns:
            loss: 频域损失
        """
        # FFT
        pred_fft = torch.fft.rfft2(pred)
        target_fft = torch.fft.rfft2(target)
        
        loss = 0.0
        
        # 幅度损失
        if self.use_magnitude:
            pred_mag = torch.abs(pred_fft)
            target_mag = torch.abs(target_fft)
            loss += self.criterion(pred_mag, target_mag)
        
        # 相位损失
        if self.use_phase:
            pred_phase = torch.angle(pred_fft)
            target_phase = torch.angle(target_fft)
            loss += self.criterion(pred_phase, target_phase)
        
        return self.loss_weight * loss