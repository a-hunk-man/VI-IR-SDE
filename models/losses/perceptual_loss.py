"""
感知损失
"""

import torch
import torch.nn as nn
from models import modules as M


class PerceptualLoss(nn.Module):
    """
    感知损失（使用预训练VGG特征）
    """
    
    def __init__(self, feature_layer=34, use_bn=False, loss_weight=1.0):
        """
        Args:
            feature_layer: VGG特征层
            use_bn: 是否使用BN版本的VGG
            loss_weight: 损失权重
        """
        super().__init__()
        
        self.loss_weight = loss_weight
        
        # 创建VGG特征提取器
        self.feature_extractor = M.VGGFeatureExtractor(
            feature_layer=feature_layer,
            use_bn=use_bn,
            use_input_norm=True,
            device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        )
        
        # 冻结参数
        self.feature_extractor.eval()
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
        
        # L1损失
        self.criterion = nn.L1Loss()
    
    def forward(self, pred, target):
        """
        Args:
            pred: 预测图像 (B, C, H, W)
            target: 目标图像 (B, C, H, W)
        
        Returns:
            loss: 感知损失
        """
        # 提取特征
        pred_feat = self.feature_extractor(pred)
        target_feat = self.feature_extractor(target)
        
        # 计算损失
        loss = self.criterion(pred_feat, target_feat)
        
        return self.loss_weight * loss