"""
IR-SDE模型
职责：
1. 管理网络（UNet）
2. 前向传播
3. 损失计算
4. 测试推理
"""

import logging
import torch
import torch.nn as nn
from collections import OrderedDict
from torch.nn.parallel import DataParallel
from ema_pytorch import EMA

from .base_model import BaseModel
from utils.model_utils import (
    save_network, 
    load_network, 
    print_network_info,
    get_current_learning_rate
)
import models.net_works as networks
from models.losses.matching_loss import MatchingLoss

logger = logging.getLogger('base')


class IRSDEModel(BaseModel):
    """IR-SDE模型"""
    
    def __init__(self, opt):
        super().__init__(opt)
        
        self.device = torch.device('cuda' if opt['gpu_ids'] is not None else 'cpu')
        
        # ===== 1. 构建网络 =====
        self.netG = networks.define_G(opt).to(self.device)
        self.netG = DataParallel(self.netG)
        
        # ===== 2. 加载预训练模型 =====
        self.load()
        
        # ===== 3. 训练相关设置 =====
        if self.is_train:
            self._setup_train(opt)
        
        self.log_dict = OrderedDict()
    
    def _setup_train(self, opt):
        """设置训练相关组件"""
        self.netG.train()
        
        train_opt = opt['train']
        
        # 损失函数
        self.loss_fn = MatchingLoss(
            train_opt['loss_type'],
            train_opt['is_weighted']
        ).to(self.device)
        self.loss_weight = train_opt['weight']
        
        # EMA
        self.ema = EMA(
            self.netG,
            beta=train_opt.get('ema_beta', 0.995),
            update_every=train_opt.get('ema_update_every', 10)
        ).to(self.device)
        
        logger.info("✅ IR-SDE model initialized for training")
    
    def feed_data(self, state, LQ, GT=None):
        """
        输入数据
        
        Args:
            state: (B, C, H, W) 噪声状态
            LQ: (B, C, H, W) 低照度图像
            GT: (B, C, H, W) 正常图像（可选）
        """
        self.state = state.to(self.device)
        self.condition = LQ.to(self.device)
        if GT is not None:
            self.state_0 = GT.to(self.device)
    
    def forward(self, x, t):
        """
        前向传播
        
        Args:
            x: (B, C, H, W) 输入
            t: (B,) 时间步
        
        Returns:
            noise: (B, C, H, W) 预测的噪声
        """
        return self.netG(x, t)
    
    def compute_loss(self, sde, timesteps):
        """
        计算损失
        
        Args:
            sde: SDE对象
            timesteps: (B,) 时间步
        
        Returns:
            loss: 总损失
            loss_dict: 损失字典
        """
        # 预测噪声
        noise = sde.noise_fn(self.state, timesteps.squeeze())
        
        # 计算score
        score = sde.get_score_from_noise(noise, timesteps)
        
        # 计算目标
        xt_1_pred = sde.reverse_sde_step_mean(self.state, score, timesteps)
        xt_1_target = sde.reverse_optimum_step(self.state, self.state_0, timesteps)
        
        # 损失
        loss = self.loss_weight * self.loss_fn(xt_1_pred, xt_1_target)
        
        loss_dict = {'loss': loss.item()}
        
        return loss, loss_dict
    
    def optimize_parameters(self, optimizer, sde, timesteps, step):
        """
        优化参数（单步训练）
        
        Args:
            optimizer: 优化器（从外部传入）
            sde: SDE对象
            timesteps: (B,) 时间步
        
        Note:
            优化器、学习率调度等由Trainer管理
        """
        sde.set_mu(self.condition)
        timesteps = timesteps.to(self.device)
        
        # 前向传播和损失计算
        optimizer.zero_grad()
        loss, loss_dict = self.compute_loss(sde, timesteps)
        
        # 反向传播
        loss.backward()
        # total_norm = 0.0
        # for p in self.netG.parameters():
        #     if p.grad is not None:
        #         if not torch.isfinite(p.grad).all():
        #             logger.warning(f" 💥 梯度爆炸：在 {step} 步发现 NaN/Inf 梯度！")
        #             break
        #         param_norm = p.grad.data.norm(2)
        #         total_norm += param_norm.item()**2
        # total_norm = total_norm ** 0.5
        # if step % 100 == 0 or total_norm > 10.0:
        #     logger.info(f" 📊 梯度监视器 [Iter {step}]: 总范数 = {total_norm:.4f}")
        # # ----------------- ⬆️ 监视器添加完毕 ⬆️ -----------------

        optimizer.step()
        
        # 更新EMA
        if hasattr(self, 'ema'):
            self.ema.update()
        # 记录日志
        self.log_dict = loss_dict
    
    def test(self, sde, save_states=False):
        """
        测试/推理
        
        Args:
            sde: SDE对象
            save_states: 是否保存中间状态
        """
        sde.set_mu(self.condition)
        
        self.netG.eval()
        with torch.no_grad():
            self.output = sde.reverse_sde(self.state, save_states=save_states)
        self.netG.train()
    
    def get_current_visuals(self, need_GT=True):
        """
        获取可视化结果
        
        Args:
            need_GT: 是否需要GT
        
        Returns:
            out_dict: 包含可视化图像的字典
        """
        out_dict = OrderedDict()
        out_dict['Input'] = self.condition.detach()[0].float().cpu()
        out_dict['Output'] = self.output.detach()[0].float().cpu()
        if need_GT and hasattr(self, 'state_0'):
            out_dict['GT'] = self.state_0.detach()[0].float().cpu()
        return out_dict
    
    def get_current_losses(self):
        """
        获取当前损失
        
        Returns:
            log_dict: 损失字典
        """
        return self.log_dict
    
    def print_network(self):
        """打印网络信息"""
        print_network_info(self.netG, 'Generator')
    
    def save(self, iter_label):
        """
        保存模型
        
        Args:
            iter_label: 迭代标签
        """
        models_dir = self.opt['path']['models']
        
        # 保存主模型
        save_path = f"{models_dir}/{iter_label}_G.pth"
        save_network(self.netG, save_path)
        
        # 保存EMA模型
        if hasattr(self, 'ema'):
            save_path_ema = f"{models_dir}/latest_EMA.pth"
            save_network(self.ema.ema_model, save_path_ema)
    
    def load(self):
        """加载预训练模型"""
        load_path_G = self.opt['path'].get('pretrain_model_G')
        if load_path_G:
            strict = self.opt['path'].get('strict_load', True)
            load_network(self.netG, load_path_G, strict=strict)
            logger.info(f"Loaded pretrained model from {load_path_G}")