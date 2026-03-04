"""
Image Restoration SDE (IR-SDE)
"""

import math
import torch
import torch.nn as nn
from .base_sde import BaseSDE
from .schedules import get_schedule


class IRSDE(BaseSDE):
    """Image Restoration SDE"""
    
    def __init__(
        self,
        max_sigma,
        num_steps=100,
        schedule='cosine',
        eps=0.01,
        device=None
    ):
        super().__init__(num_steps, device)
        
        self.max_sigma = max_sigma / 255.0 if max_sigma >= 1 else max_sigma
        
        # 初始化调度
        self._initialize_schedule(schedule, eps)
        
        # ✅ 移到指定设备
        self.to(self.device)
    
    def _initialize_schedule(self, schedule, eps):
        """初始化调度"""
        thetas = get_schedule(schedule, self.T)
        thetas_cumsum = torch.cumsum(thetas, dim=0)
        thetas_cumsum = thetas_cumsum - thetas[0]
        
        self.dt = -1 / thetas_cumsum[-1] * math.log(eps)
        
        sigmas = torch.sqrt(self.max_sigma**2 * 2 * thetas)
        sigma_bars = torch.sqrt(
            self.max_sigma**2 * (1 - torch.exp(-2 * thetas_cumsum * self.dt))
        )
        
        # ✅ 使用nn.Module的register_buffer
        # 这样tensor会自动跟随模型移动到正确的设备
        self.register_buffer('thetas', thetas)
        self.register_buffer('sigmas', sigmas)
        self.register_buffer('thetas_cumsum', thetas_cumsum)
        self.register_buffer('sigma_bars', sigma_bars)
        
        print(f"✅ IRSDE initialized: T={self.T}, schedule={schedule}, dt={self.dt:.6f}")
    
    # ==================== BaseSDE抽象方法实现 ====================
    
    def drift(self, x, t):
        """漂移项"""
        theta_t = self.thetas[t]
        return theta_t * (self.mu - x) * self.dt
    
    def dispersion(self, x, t):
        """扩散项"""
        sigma_t = self.sigmas[t]
        noise = torch.randn_like(x)
        return sigma_t * noise * math.sqrt(self.dt)
    
    def sde_reverse_drift(self, x, score, t):
        """反向漂移项"""
        theta_t = self.thetas[t]
        sigma_t = self.sigmas[t]
        return (theta_t * (self.mu - x) - sigma_t**2 * score) * self.dt
        
    
    def get_score_from_noise(self, noise, t):
        """从噪声计算score"""
        sigma_bar_t = self.sigma_bar(t)
        return -noise / sigma_bar_t
    
    # ==================== IR-SDE特有方法 ====================
    
    def mu_bar(self, x0, t):
        """前向过程的条件均值"""
        exp_factor = torch.exp(-self.thetas_cumsum[t] * self.dt)
        return self.mu + (x0 - self.mu) * exp_factor
       
    
    def sigma_bar(self, t):
        """前向过程的条件标准差"""
        return self.sigma_bars[t]
    
    def reverse_optimum_step(self, xt, x0, t):
        """最优反向步骤"""
        
        A = torch.exp(-self.thetas[t] * self.dt)
        B = torch.exp(-self.thetas_cumsum[t] * self.dt)
        C = torch.exp(-self.thetas_cumsum[t-1] * self.dt)
        
        term1 = A * (1 - C**2) / (1 - B**2)
        term2 = C * (1 - A**2) / (1 - B**2)

        return term1 * (xt - self.mu) + term2 * (x0 - self.mu) + self.mu
    
    def generate_random_states(self, x0, mu):
        """生成训练用的随机状态"""
        x0 = x0.to(self.device)
        mu = mu.to(self.device)
        
        self.set_mu(mu)
        
        batch = x0.shape[0]
        
        # ✅ 确保timesteps在正确的设备上
        timesteps = torch.randint(
            1, 
            self.T + 1, 
            (batch,1,1,1),
            device=self.device,  # ✅ 使用self.device
            dtype=torch.long
        )
        
        # 计算噪声状态
        state_mean = self.mu_bar(x0, timesteps)
        noises = torch.randn_like(state_mean)
        noise_level = self.sigma_bar(timesteps)
        
        noisy_states = noises * noise_level + state_mean
        
        return timesteps, noisy_states.float()
    
    def noise_state(self, x):
        """给图像添加最大噪声"""
        return x + torch.randn_like(x) * self.max_sigma
    
  
    
    def __repr__(self):
        return (
            f"IRSDE(T={self.T}, max_sigma={self.max_sigma:.4f}, "
            f"dt={self.dt:.6f}, device={self.device})"
        )