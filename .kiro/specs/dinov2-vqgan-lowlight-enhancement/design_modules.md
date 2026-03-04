# 核心模块详细设计（续）

## 4. 多尺度语义码本

**接口设计**:

```python
class MultiScaleSemanticCodebook(nn.Module):
    """多尺度语义码本"""
    
    def __init__(
        self,
        global_codebook_size=512,   # 全局码本大小
        local_codebook_size=2048,   # 局部码本大小
        feature_dim=768,            # DINOv2 特征维度
        codebook_dim=256,           # 码字维度
        commitment_cost=0.25
    ):
        """
        Args:
            global_codebook_size: 全局语义码本大小
            local_codebook_size: 局部细节码本大小
            feature_dim: DINOv2 输入特征维度
            codebook_dim: 码字的嵌入维度
            commitment_cost: commitment loss 权重
        """
        self.global_vq = VectorQuantizer(
            num_embeddings=global_codebook_size,
            embedding_dim=codebook_dim
        )
        self.local_vq = VectorQuantizer(
            num_embeddings=local_codebook_size,
            embedding_dim=codebook_dim
        )
        
    def encode_global(self, global_features):
        """
        编码全局语义特征
        
        Args:
            global_features: (B, D) DINOv2 全局特征（cls token）
        
        Returns:
            quantized: (B, codebook_dim) 量化后的全局特征
            loss: 码本损失
            info: 额外信息（perplexity等）
        """
        
    def encode_local(self, local_features):
        """
        编码局部细节特征
        
        Args:
            local_features: (B, N, D) DINOv2 局部特征（patch tokens）
        
        Returns:
            quantized: (B, N, codebook_dim) 量化后的局部特征
            loss: 码本损失
            info: 额外信息
        """
        
    def forward(self, features_dict):
        """
        完整的编码过程
        
        Args:
            features_dict: {
                'global': (B, D) 全局特征
                'local': (B, N, D) 局部特征
            }
        
        Returns:
            codebook_dict: {
                'global_quantized': 量化后的全局特征
                'local_quantized': 量化后的局部特征
            }
            total_loss: 总码本损失
            info: 额外信息
        """
```

**实现细节**:
- 使用两个独立的 VectorQuantizer
- 全局码本：较小（512），捕获整体语义
- 局部码本：较大（2048），捕获丰富细节
- 使用 EMA 更新码本，提高稳定性



## 5. 时间步自适应码本检索

**模块名称**: `TimeAdaptiveCodebookRetriever`

**位置**: `models/networks/time_adaptive_retriever.py`

**职责**:
- 根据扩散时间步动态检索码本
- 早期：检索全局语义码本
- 后期：检索局部细节码本
- 支持 Top-K 检索和加权组合

**接口设计**:

```python
class TimeAdaptiveCodebookRetriever(nn.Module):
    """时间步自适应码本检索模块"""
    
    def __init__(
        self,
        codebook,              # MultiScaleSemanticCodebook 实例
        max_top_k=8,           # 最大 Top-K
        temperature=1.0,       # softmax 温度
        time_schedule='linear' # 时间步调度策略
    ):
        """
        Args:
            codebook: 预训练的多尺度码本
            max_top_k: 最大检索数量
            temperature: softmax 温度
            time_schedule: 时间步到 Top-K 的映射策略
        """
        
    def compute_top_k(self, t, T):
        """
        根据时间步计算 Top-K
        
        Args:
            t: 当前时间步
            T: 总时间步数
        
        Returns:
            k: 当前时间步的 Top-K 值
        
        策略:
            - t 接近 T (早期): k = 1-2 (检索少量全局码字)
            - t 接近 0 (后期): k = 4-8 (检索更多局部码字)
        """
        ratio = t / T
        k = int(1 + (self.max_top_k - 1) * (1 - ratio))
        return k
        
    def retrieve_global(self, query_features, top_k):
        """
        检索全局语义码本
        
        Args:
            query_features: (B, D) 查询特征（全局）
            top_k: 检索数量
        
        Returns:
            retrieved: (B, top_k, codebook_dim) 检索到的码字
            similarities: (B, top_k) 相似度分数
            indices: (B, top_k) 码字索引
        """
        
    def retrieve_local(self, query_features, top_k):
        """
        检索局部细节码本
        
        Args:
            query_features: (B, N, D) 查询特征（局部）
            top_k: 检索数量
        
        Returns:
            retrieved: (B, N, top_k, codebook_dim) 检索到的码字
            similarities: (B, N, top_k) 相似度分数
            indices: (B, N, top_k) 码字索引
        """
        
    def forward(self, features_dict, t, T):
        """
        时间步自适应检索
        
        Args:
            features_dict: {
                'global': (B, D) 全局特征
                'local': (B, N, D) 局部特征
            }
            t: 当前时间步
            T: 总时间步数
        
        Returns:
            codebook_features: {
                'global': (B, codebook_dim) 加权组合的全局码字
                'local': (B, N, codebook_dim) 加权组合的局部码字
                'weight': 全局和局部的混合权重（基于时间步）
            }
            info: 检索信息（相似度、索引等）
        """
        # 1. 计算当前时间步的 Top-K
        k = self.compute_top_k(t, T)
        
        # 2. 检索全局和局部码本
        global_retrieved, global_sim, _ = self.retrieve_global(
            features_dict['global'], k
        )
        local_retrieved, local_sim, _ = self.retrieve_local(
            features_dict['local'], k
        )
        
        # 3. 加权组合
        global_weights = F.softmax(global_sim / self.temperature, dim=-1)
        local_weights = F.softmax(local_sim / self.temperature, dim=-1)
        
        global_combined = torch.sum(
            global_retrieved * global_weights.unsqueeze(-1), dim=1
        )
        local_combined = torch.sum(
            local_retrieved * local_weights.unsqueeze(-1), dim=2
        )
        
        # 4. 计算全局和局部的混合权重（基于时间步）
        # 早期：更依赖全局；后期：更依赖局部
        global_weight = t / T
        local_weight = 1 - global_weight
        
        return {
            'global': global_combined,
            'local': local_combined,
            'global_weight': global_weight,
            'local_weight': local_weight
        }, info
```

**实现细节**:
- 使用余弦相似度计算特征与码本的相似度
- Top-K 随时间步动态调整：早期少，后期多
- 全局/局部混合权重：早期偏向全局，后期偏向局部
- 支持批量检索，优化 GPU 利用率



## 6. 双空间协同扩散模块

**模块名称**: `DualSpaceDiffusion`

**位置**: `models/networks/dual_space_diffusion.py`

**职责**:
- 协调特征空间和图像空间的扩散过程
- 实现两个空间的相互引导机制
- 支持串行和并行两种协同模式

**接口设计**:

```python
class DualSpaceDiffusion(nn.Module):
    """双空间协同扩散模块"""
    
    def __init__(
        self,
        feature_sde,           # FeatureSpaceSDE 实例
        image_sde,             # IRSDE 实例
        mode='serial',         # 'serial' 或 'parallel'
        feature_guide_weight=0.5,  # 特征引导权重
        image_feedback_weight=0.3  # 图像反馈权重
    ):
        """
        Args:
            feature_sde: 特征空间 SDE
            image_sde: 图像空间 SDE (IR-SDE)
            mode: 协同模式（串行或并行）
            feature_guide_weight: 特征对图像的引导权重
            image_feedback_weight: 图像对特征的反馈权重
        """
        
    def serial_diffusion(
        self,
        z_ll,                  # 低光特征
        x_ll,                  # 低光图像
        feature_alignment_net, # 特征对齐网络
        image_denoising_net,   # 图像去噪网络
        codebook_retriever,    # 码本检索器
        num_steps=100
    ):
        """
        串行模式：先对齐特征，再重建图像
        
        流程:
        1. 特征空间扩散：z_ll → z_aligned
        2. 检索码本：z_aligned → codebook_features
        3. 图像空间扩散：x_ll → x_nl (使用 codebook_features 引导)
        
        Args:
            z_ll: (B, N, D) 低光 DINOv2 特征
            x_ll: (B, 3, H, W) 低光图像
            feature_alignment_net: 特征对齐网络
            image_denoising_net: 图像去噪网络
            codebook_retriever: 码本检索器
            num_steps: 图像空间扩散步数
        
        Returns:
            x_enhanced: (B, 3, H, W) 增强后的图像
            z_aligned: (B, N, D) 对齐后的特征
        """
        # 阶段1：特征空间对齐
        z_aligned = self.feature_sde.align_features(
            z_ll, feature_alignment_net
        )
        
        # 阶段2：图像空间扩散（使用对齐后的特征）
        x_T = self.image_sde.noise_state(x_ll)
        
        for t in range(num_steps, 0, -1):
            # 时间步自适应检索码本
            codebook_features, _ = codebook_retriever(
                {'global': z_aligned.mean(dim=1), 'local': z_aligned},
                t, num_steps
            )
            
            # 预测噪声（使用码本引导）
            noise = image_denoising_net(
                x_T, x_ll, t, codebook_features, z_aligned
            )
            
            # 逆向扩散步骤
            x_T = self.image_sde.reverse_diffusion_step(x_T, noise, t)
        
        return x_T, z_aligned
        
    def parallel_diffusion(
        self,
        z_ll,
        x_ll,
        feature_alignment_net,
        image_denoising_net,
        codebook_retriever,
        num_steps=100
    ):
        """
        并行模式：特征和图像同时扩散，相互引导
        
        流程:
        for each time step t:
            1. 特征空间去噪：z_t → z_{t-1} (使用 x_t 的信息)
            2. 检索码本：z_{t-1} → codebook_features
            3. 图像空间去噪：x_t → x_{t-1} (使用 codebook_features)
            4. 反馈：x_{t-1} → 更新 z_{t-1}
        
        Args:
            同 serial_diffusion
        
        Returns:
            x_enhanced: (B, 3, H, W) 增强后的图像
            z_aligned: (B, N, D) 对齐后的特征
        """
        # 初始化
        z_t = self.feature_sde.forward_diffusion(z_ll, self.feature_sde.T)
        x_t = self.image_sde.noise_state(x_ll)
        
        for t in range(num_steps, 0, -1):
            # 1. 特征空间去噪（使用图像信息）
            image_global_feat = self.extract_image_features(x_t)
            z_noise = feature_alignment_net(z_t, t, condition=image_global_feat)
            z_t = self.feature_sde.reverse_diffusion_step(z_t, z_noise, t)
            
            # 2. 检索码本
            codebook_features, _ = codebook_retriever(
                {'global': z_t.mean(dim=1), 'local': z_t},
                t, num_steps
            )
            
            # 3. 图像空间去噪（使用码本和特征引导）
            x_noise = image_denoising_net(
                x_t, x_ll, t, codebook_features, z_t
            )
            x_t = self.image_sde.reverse_diffusion_step(x_t, x_noise, t)
            
            # 4. 反馈：用图像更新特征（可选）
            if self.image_feedback_weight > 0:
                image_feat_feedback = self.extract_image_features(x_t)
                z_t = z_t + self.image_feedback_weight * image_feat_feedback
        
        return x_t, z_t
        
    def forward(self, *args, **kwargs):
        """根据模式选择串行或并行"""
        if self.mode == 'serial':
            return self.serial_diffusion(*args, **kwargs)
        else:
            return self.parallel_diffusion(*args, **kwargs)
```

**实现细节**:
- 串行模式：简单，训练稳定，推荐用于初期实验
- 并行模式：复杂，效果可能更好，需要仔细调参
- 特征引导：通过 Cross-Attention 或 AdaIN 注入
- 图像反馈：提取图像的全局特征反馈到特征空间

