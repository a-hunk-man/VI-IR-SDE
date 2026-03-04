# 设计文档

## 概述

本文档详细设计基于**语义引导双空间扩散**的低光图像增强系统。系统的核心创新在于：

1. **Diffusion-Based 特征对齐**：用扩散模型替代 Normalizing Flow 进行特征空间对齐
2. **双空间协同扩散**：特征空间和图像空间同时进行扩散，相互引导
3. **DINOv2 语义码本**：利用预训练 DINOv2 的鲁棒性，构建语义码本
4. **时间步自适应检索**：在扩散的不同阶段检索不同粒度的码本

**与 GLARE 的核心差异**：
- GLARE 使用 Normalizing Flow 对齐特征，我们使用 Diffusion
- GLARE 使用自训练编码器，我们使用预训练 DINOv2
- GLARE 一次性检索码本，我们时间步自适应检索
- GLARE 使用确定性解码器，我们使用 IR-SDE 扩散模型

## 系统架构

### 整体架构图

```
阶段1：语义码本学习
┌─────────────────┐
│ 正常光照图像     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ DINOv2 (冻结)   │ ← 提取语义特征
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ 特征处理        │ ← 多尺度特征提取
│ (全局+局部)     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Vector Quantize │ ← 量化到多尺度码本
│ (多尺度码本)     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ 重建验证        │ ← 验证码本质量
└─────────────────┘


阶段2：特征空间扩散对齐训练
┌─────────────────┐     ┌─────────────────┐
│   低光图像      │     │  正常光照图像    │
└────────┬────────┘     └────────┬────────┘
         │                       │
         ▼                       ▼
┌─────────────────┐     ┌─────────────────┐
│ DINOv2 (冻结)   │     │ DINOv2 (冻结)   │
└────────┬────────┘     └────────┬────────┘
         │                       │
         │ z_ll                  │ z_nl (目标)
         ▼                       │
┌─────────────────┐              │
│ 特征空间 SDE    │              │
│ (添加噪声)      │              │
└────────┬────────┘              │
         │ z_ll^t                │
         ▼                       │
┌─────────────────┐              │
│FeatureAlignment │              │
│    Network      │ ← 预测噪声    │
└────────┬────────┘              │
         │ z_ll^{t-1}            │
         └───────┬───────────────┘
                 │
                 ▼
         [特征对齐损失]

阶段3：双空间协同扩散训练
┌─────────────────┐     ┌─────────────────┐
│   低光图像      │     │  正常光照图像    │
└────────┬────────┘     └────────┬────────┘
         │                       │
         ▼                       ▼
┌─────────────────┐     ┌─────────────────┐
│ DINOv2 (冻结)   │     │   IR-SDE        │
└────────┬────────┘     │  (添加噪声)     │
         │              └────────┬────────┘
         │ z_ll                  │ x_nl^t
         ▼                       │
┌─────────────────┐              │
│ 特征空间 SDE    │              │
│ (对齐特征)      │              │
└────────┬────────┘              │
         │ z_aligned             │
         ▼                       │
┌─────────────────┐              │
│ 时间步自适应    │              │
│ 码本检索        │              │
│ (t → Top-K)     │              │
└────────┬────────┘              │
         │ codebook_t            │
         └───────┬───────────────┘
                 │
                 ▼
         ┌─────────────────┐
         │ SemanticGuided  │
         │     UNet        │ ← Cross-Attention 注入码本
         │ + 特征引导      │
         └────────┬────────┘
                  │
                  ▼
            [联合损失]

推理阶段：双空间协同扩散
┌─────────────────┐
│   低光图像      │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ DINOv2 (冻结)   │
└────────┬────────┘
         │ z_ll
         ▼
┌─────────────────┐
│ 特征空间 SDE    │
│ 逆向扩散        │ ← 对齐特征分布
└────────┬────────┘
         │ z_aligned
         ▼
初始化: x_T = 低光图像 + 噪声
         │
for t = T to 1:
         │
         ▼
┌─────────────────┐
│ 时间步自适应    │
│ 码本检索        │ ← 根据 t 检索不同码本
└────────┬────────┘
         │ codebook_t
         ▼
┌─────────────────┐
│ SemanticGuided  │
│     UNet        │ ← 预测噪声
│ (x_t, t,        │
│  codebook_t,    │
│  z_aligned)     │
└────────┬────────┘
         │ noise
         ▼
┌─────────────────┐
│   IR-SDE        │
│ 逆向步骤        │ ← x_{t-1} = f(x_t, noise, t)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  增强后的图像    │
└─────────────────┘
```



## 核心组件设计

### 1. DINOv2 多尺度特征提取器

**模块名称**: `DINOv2MultiScaleExtractor`

**位置**: `models/networks/dinov2_extractor.py`

**职责**:
- 加载预训练的 DINOv2 模型
- 提取多尺度语义特征（全局 + 局部）
- 支持批量处理和特征缓存

**接口设计**:

```python
class DINOv2MultiScaleExtractor(nn.Module):
    """DINOv2 多尺度语义特征提取器"""
    
    def __init__(
        self,
        model_name='vitb',  # vits, vitb, vitl, vitg
        pretrained_path=None,
        freeze=True,
        extract_layers=[6, 9, 12],  # 提取多层特征
        device='cuda'
    ):
        """
        Args:
            model_name: DINOv2 模型变体
            pretrained_path: 预训练权重路径
            freeze: 是否冻结权重
            extract_layers: 提取哪些层的特征（多尺度）
            device: 设备
        """
        
    def forward(self, x):
        """
        Args:
            x: (B, 3, H, W) 输入图像，已归一化
        
        Returns:
            features_dict: {
                'global': (B, D) 全局特征（cls token）
                'local': (B, N, D) 局部特征（patch tokens）
                'multi_scale': [(B, N, D_1), (B, N, D_2), ...] 多尺度特征
            }
        """
        
    def extract_global_features(self, x):
        """提取全局语义特征（用于早期扩散阶段）"""
        
    def extract_local_features(self, x):
        """提取局部细节特征（用于后期扩散阶段）"""
        
    @property
    def feature_dim(self):
        """返回特征维度"""
```

**实现细节**:
- 复用 `Depth-Anything-V2/depth_anything_v2/dinov2.py` 中的 DINOv2 实现
- 提取多层特征：浅层（细节）、中层（结构）、深层（语义）
- 全局特征：使用 cls token，形状 `(B, D)`
- 局部特征：使用 patch tokens，形状 `(B, H/14 * W/14, D)`
- 在初始化时冻结所有参数，节省显存



### 2. 特征空间 SDE

**模块名称**: `FeatureSpaceSDE`

**位置**: `models/SDE/feature_sde.py`

**职责**:
- 定义特征空间的扩散过程
- 将低光 DINOv2 特征对齐到正常光特征分布
- 提供特征空间的前向和逆向扩散

**接口设计**:

```python
class FeatureSpaceSDE(BaseSDE):
    """特征空间的随机微分方程"""
    
    def __init__(
        self,
        feature_dim=768,      # DINOv2 特征维度
        max_sigma=1.0,        # 最大噪声水平（特征空间）
        num_steps=50,         # 扩散步数（比图像空间少）
        schedule='cosine',
        eps=0.01,
        device=None
    ):
        """
        Args:
            feature_dim: 特征维度
            max_sigma: 特征空间的最大噪声标准差
            num_steps: 扩散步数
            schedule: 噪声调度策略
            eps: 数值稳定性参数
            device: 设备
        """
        
    def forward_diffusion(self, z_clean, t):
        """
        特征空间前向扩散
        
        Args:
            z_clean: (B, N, D) 干净的特征
            t: (B,) 时间步
        
        Returns:
            z_noisy: (B, N, D) 添加噪声后的特征
            noise: (B, N, D) 添加的噪声
        """
        
    def reverse_diffusion_step(self, z_t, predicted_noise, t):
        """
        特征空间逆向扩散单步
        
        Args:
            z_t: (B, N, D) 当前时间步的特征
            predicted_noise: (B, N, D) 预测的噪声
            t: (B,) 时间步
        
        Returns:
            z_t_minus_1: (B, N, D) 上一时间步的特征
        """
        
    def align_features(self, z_ll, alignment_network, num_steps=None):
        """
        完整的特征对齐过程
        
        Args:
            z_ll: (B, N, D) 低光特征
            alignment_network: 特征对齐网络
            num_steps: 对齐步数（可选，默认使用 self.num_steps）
        
        Returns:
            z_aligned: (B, N, D) 对齐后的特征
        """
```

**实现细节**:
- 继承 `BaseSDE`，复用基础 SDE 框架
- 特征空间的噪声水平比图像空间小（max_sigma=1.0 vs 50.0）
- 扩散步数比图像空间少（50 vs 100），加速对齐
- 支持批量处理，优化 GPU 利用率

### 3. 特征对齐网络

**模块名称**: `FeatureAlignmentNetwork`

**位置**: `models/networks/feature_alignment.py`

**职责**:
- 预测特征空间的噪声或 score
- 将低光特征对齐到正常光特征分布
- 支持条件输入（如低光图像的全局信息）

**接口设计**:

```python
class FeatureAlignmentNetwork(nn.Module):
    """特征对齐网络（基于 Transformer）"""
    
    def __init__(
        self,
        feature_dim=768,      # DINOv2 特征维度
        hidden_dim=512,       # 隐藏层维度
        num_layers=6,         # Transformer 层数
        num_heads=8,          # 注意力头数
        dropout=0.1
    ):
        """
        Args:
            feature_dim: 输入特征维度
            hidden_dim: 隐藏层维度
            num_layers: Transformer 层数
            num_heads: 注意力头数
            dropout: Dropout 概率
        """
        
    def forward(self, z_t, t, condition=None):
        """
        Args:
            z_t: (B, N, D) 当前时间步的噪声特征
            t: (B,) 时间步
            condition: (B, D) 可选的条件信息（如全局特征）
        
        Returns:
            predicted_noise: (B, N, D) 预测的噪声
        """
```

**实现细节**:
- 使用 Transformer 架构处理序列特征
- 时间步嵌入：使用 sinusoidal embedding
- 支持条件输入：通过 cross-attention 注入全局信息
- 输出预测的噪声，用于逆向扩散

### 4. 多尺度语义码本

**模块名称**: `MultiScaleSemanticCodebook`

**位置**: `models/networks/semantic_codebook.py`

**职责**:
- 学习多尺度 DINOv2 语义码本
- 全局码本：捕获整体光照和场景语义
- 局部码本：捕获细节纹理和边缘信息
- 支持向量量化和码本检索

**接口设计**:

```python
class VectorQuantizer(nn.Module):
    """向量量化层"""
    
    def __init__(
        self,
        num_embeddings=1024,  # 码本大小
        embedding_dim=768,     # 码字维度
        commitment_cost=0.25,  # commitment loss 权重
        decay=0.99,            # EMA 衰减率（用于码本更新）
        epsilon=1e-5
    ):
        """
        Args:
            num_embeddings: 码本中码字的数量
            embedding_dim: 每个码字的维度
            commitment_cost: commitment loss 的权重
            decay: EMA 更新的衰减率
            epsilon: 数值稳定性
        """
        
    def forward(self, z):
        """
        Args:
            z: (B, D, H, W) 或 (B, N, D) 编码器输出
        
        Returns:
            quantized: 量化后的特征
            loss: 码本损失（commitment + codebook）
            perplexity: 码本利用率指标
            encodings: one-hot 编码
        """
        
    def get_codebook_entry(self, indices):
        """根据索引获取码字"""


class VQGANCodebook(nn.Module):
    """VQ-GAN 码本模块"""
    
    def __init__(
        self,
        dinov2_dim=768,        # DINOv2 特征维度
        hidden_dim=512,        # 编码器隐藏层维度
        codebook_size=1024,    # 码本大小
        codebook_dim=256,      # 码字维度
        num_res_blocks=2,      # 残差块数量
        commitment_cost=0.25
    ):
        """
        Args:
            dinov2_dim: DINOv2 输入特征维度
            hidden_dim: 编码器/解码器隐藏层维度
            codebook_size: 码本中码字的数量
            codebook_dim: 码字的维度
            num_res_blocks: 残差块数量
            commitment_cost: commitment loss 权重
        """
        
    def encode(self, dinov2_features):
        """
        编码 DINOv2 特征
        
        Args:
            dinov2_features: (B, N, D) DINOv2 特征
        
        Returns:
            z: (B, codebook_dim, H, W) 编码后的特征
        """
        
    def quantize(self, z):
        """
        量化特征
        
        Args:
            z: (B, codebook_dim, H, W) 编码后的特征
        
        Returns:
            quantized: 量化后的特征
            codebook_loss: 码本损失
            info: 包含 perplexity 等信息的字典
        """
        
    def decode(self, quantized):
        """
        解码量化特征，重建图像
        
        Args:
            quantized: (B, codebook_dim, H, W) 量化后的特征
        
        Returns:
            reconstructed: (B, 3, H, W) 重建的图像
        """
        
    def forward(self, dinov2_features):
        """
        完整的前向传播
        
        Args:
            dinov2_features: (B, N, D) DINOv2 特征
        
        Returns:
            reconstructed: 重建的图像
            codebook_loss: 码本损失
            info: 额外信息
        """
```

**实现细节**:
- **编码器**: 将 DINOv2 特征 `(B, N, D)` reshape 为 2D 特征图，然后通过卷积层和残差块编码
- **向量量化**: 使用 EMA 更新码本，计算 commitment loss 和 codebook diversity loss
- **解码器**: 使用转置卷积或上采样 + 卷积重建图像
- **损失函数**: 重建损失 + 感知损失 + 对抗损失 + 码本损失



### 3. 码本检索模块

**模块名称**: `CodebookRetriever`

**位置**: `models/networks/codebook_retriever.py`

**职责**:
- 根据低光图像的 DINOv2 特征检索码本
- 使用余弦相似度计算相似性
- 支持 Top-K 检索和加权组合

**接口设计**:

```python
class CodebookRetriever(nn.Module):
    """码本检索模块"""
    
    def __init__(
        self,
        codebook,          # VQGANCodebook 实例
        top_k=1,           # 检索 Top-K 个码字
        temperature=1.0,   # softmax 温度
        use_weighted=True  # 是否使用加权组合
    ):
        """
        Args:
            codebook: 预训练的 VQGANCodebook
            top_k: 检索最相似的 K 个码字
            temperature: softmax 温度，控制权重分布的平滑度
            use_weighted: 是否对检索到的码字进行加权组合
        """
        
    def retrieve(self, query_features):
        """
        检索码本
        
        Args:
            query_features: (B, N, D) 查询特征（低光图像的 DINOv2 特征）
        
        Returns:
            retrieved_features: (B, K, codebook_dim, H, W) 检索到的码字特征
            similarities: (B, K) 相似度分数
            indices: (B, K) 码字索引
        """
        
    def forward(self, query_features):
        """
        检索并加权组合
        
        Args:
            query_features: (B, N, D) 查询特征
        
        Returns:
            combined_features: (B, codebook_dim, H, W) 加权组合后的特征
            info: 包含相似度、索引等信息的字典
        """
        
    @staticmethod
    def cosine_similarity(query, keys):
        """
        计算余弦相似度
        
        Args:
            query: (B, D) 查询向量
            keys: (N, D) 键向量（码本中的所有码字）
        
        Returns:
            similarities: (B, N) 相似度矩阵
        """
```

**实现细节**:
- 将 DINOv2 特征和码本中的码字都归一化到单位球面
- 使用矩阵乘法高效计算余弦相似度: `sim = query @ keys.T`
- 对相似度应用 softmax 得到权重，温度参数控制分布的尖锐程度
- 支持批量检索，优化 GPU 利用率



### 4. Cross-Attention 模块

**模块名称**: `CrossAttentionBlock`

**位置**: `models/networks/cross_attention.py`

**职责**:
- 实现 Cross-Attention 机制
- 将码本特征注入到 UNet 的特征图中
- 支持多头注意力和残差连接

**接口设计**:

```python
class CrossAttentionBlock(nn.Module):
    """Cross-Attention 块"""
    
    def __init__(
        self,
        query_dim,         # Query 的通道数（UNet 特征图）
        context_dim,       # Context 的通道数（码本特征）
        num_heads=8,       # 注意力头数
        head_dim=64,       # 每个头的维度
        dropout=0.0
    ):
        """
        Args:
            query_dim: Query 特征的通道数
            context_dim: Context 特征的通道数
            num_heads: 多头注意力的头数
            head_dim: 每个头的维度
            dropout: Dropout 概率
        """
        
    def forward(self, x, context):
        """
        Args:
            x: (B, C, H, W) Query 特征（UNet 的特征图）
            context: (B, D, H', W') Context 特征（码本特征）
        
        Returns:
            out: (B, C, H, W) 注入码本信息后的特征
        """


class SpatialCrossAttention(nn.Module):
    """空间 Cross-Attention（处理 2D 特征图）"""
    
    def __init__(
        self,
        query_dim,
        context_dim,
        num_heads=8,
        head_dim=64,
        dropout=0.0
    ):
        """与 CrossAttentionBlock 类似，但针对空间特征图优化"""
        
    def forward(self, x, context):
        """
        Args:
            x: (B, C, H, W) Query 特征
            context: (B, D, H', W') Context 特征
        
        Returns:
            out: (B, C, H, W) 输出特征
        """
```

**实现细节**:
- 将 2D 特征图 flatten 为序列: `(B, C, H, W) -> (B, H*W, C)`
- Query 来自 UNet 特征图，Key 和 Value 来自码本特征
- 使用 `nn.MultiheadAttention` 或自定义实现
- 添加残差连接: `output = x + attention(x, context)`
- 可选的 LayerNorm 和 Dropout



### 5. 语义引导的 UNet

**模块名称**: `SemanticGuidedUNet`

**位置**: `models/networks/semantic_guided_unet.py`

**职责**:
- 扩展现有的 `ConditionalUNet`
- 在编码器、瓶颈层、解码器插入 Cross-Attention
- 支持时间步嵌入和条件输入

**接口设计**:

```python
class SemanticGuidedUNet(nn.Module):
    """语义引导的 UNet（基于 ConditionalUNet 扩展）"""
    
    def __init__(
        self,
        in_nc=3,
        out_nc=3,
        nf=64,
        depth=4,
        codebook_dim=256,      # 码本特征维度
        use_cross_attn=True,   # 是否使用 Cross-Attention
        cross_attn_layers=[0, 1, 2, 3],  # 在哪些层使用 Cross-Attention
        num_heads=8,
        upscale=1
    ):
        """
        Args:
            in_nc: 输入通道数
            out_nc: 输出通道数
            nf: 基础特征通道数
            depth: UNet 深度
            codebook_dim: 码本特征的维度
            use_cross_attn: 是否启用 Cross-Attention
            cross_attn_layers: 在哪些层级插入 Cross-Attention
            num_heads: 注意力头数
            upscale: 上采样倍数（保留兼容性）
        """
        
    def forward(self, xt, cond, time, codebook_features=None):
        """
        Args:
            xt: (B, C, H, W) 当前时间步的噪声图像
            cond: (B, C, H, W) 条件图像（低光图像）
            time: (B,) 或 int/float 时间步
            codebook_features: (B, D, H', W') 码本特征（可选）
        
        Returns:
            noise: (B, C, H, W) 预测的噪声
        """
```

**架构设计**:

```
输入: xt, cond, time, codebook_features

1. 时间嵌入: time -> time_emb (B, time_dim)

2. 初始卷积: concat(xt-cond, cond) -> x (B, nf, H, W)

3. 编码器:
   for each down layer:
       x = ResBlock(x, time_emb)
       x = ResBlock(x, time_emb)
       x = LinearAttention(x)
       if layer in cross_attn_layers:
           x = CrossAttention(x, codebook_features)  # ← 注入码本
       skip_connections.append(x)
       x = Downsample(x)

4. 瓶颈层:
   x = ResBlock(x, time_emb)
   x = LinearAttention(x)
   x = CrossAttention(x, codebook_features)  # ← 注入码本
   x = ResBlock(x, time_emb)

5. 解码器:
   for each up layer:
       x = concat(x, skip_connections.pop())
       x = ResBlock(x, time_emb)
       x = concat(x, skip_connections.pop())
       x = ResBlock(x, time_emb)
       x = LinearAttention(x)
       if layer in cross_attn_layers:
           x = CrossAttention(x, codebook_features)  # ← 注入码本
       x = Upsample(x)

6. 输出:
   x = concat(x, initial_x)
   x = ResBlock(x, time_emb)
   noise = Conv(x)

返回: noise
```

**实现细节**:
- 复用 `ConditionalUNet` 的主体结构
- 在指定层级插入 `CrossAttentionBlock`
- Cross-Attention 放在 ResBlock 和 LinearAttention 之后
- 码本特征需要与当前层的空间分辨率匹配（通过插值调整）



### 6. 训练模型 - 阶段1（码本学习）

**模块名称**: `VQGANModel`

**位置**: `models/vqgan_model.py`

**职责**:
- 管理 VQ-GAN 码本的训练
- 计算重建损失、感知损失、对抗损失、码本损失
- 保存和加载码本权重

**接口设计**:

```python
class VQGANModel(BaseModel):
    """VQ-GAN 码本学习模型"""
    
    def __init__(self, opt):
        """
        Args:
            opt: 配置字典
        """
        super().__init__(opt)
        
        # 构建网络
        self.dinov2_extractor = DINOv2FeatureExtractor(...)
        self.vqgan_codebook = VQGANCodebook(...)
        self.discriminator = Discriminator(...)  # 可选
        
        # 损失函数
        self.recon_loss = nn.L1Loss()
        self.perceptual_loss = LPIPS(...)
        self.gan_loss = GANLoss(...)
        
    def feed_data(self, data):
        """
        输入数据
        
        Args:
            data: 包含 'gt' 的字典
        """
        self.gt = data['gt'].to(self.device)
        
    def optimize_parameters(self, optimizer_g, optimizer_d, step):
        """
        优化参数
        
        Args:
            optimizer_g: 生成器优化器
            optimizer_d: 判别器优化器
            step: 当前步数
        """
        # 1. 提取 DINOv2 特征
        with torch.no_grad():
            dinov2_features = self.dinov2_extractor(self.gt)
        
        # 2. VQ-GAN 前向传播
        reconstructed, codebook_loss, info = self.vqgan_codebook(dinov2_features)
        
        # 3. 计算损失
        recon_loss = self.recon_loss(reconstructed, self.gt)
        perceptual_loss = self.perceptual_loss(reconstructed, self.gt)
        
        # 4. 对抗损失（可选）
        if self.use_gan:
            # 训练判别器
            optimizer_d.zero_grad()
            d_loss = self._compute_discriminator_loss(reconstructed, self.gt)
            d_loss.backward()
            optimizer_d.step()
            
            # 训练生成器
            optimizer_g.zero_grad()
            g_loss = self._compute_generator_loss(reconstructed)
        else:
            optimizer_g.zero_grad()
            g_loss = 0
        
        # 5. 总损失
        total_loss = (
            self.lambda_recon * recon_loss +
            self.lambda_perceptual * perceptual_loss +
            self.lambda_codebook * codebook_loss +
            self.lambda_gan * g_loss
        )
        
        total_loss.backward()
        optimizer_g.step()
        
        # 记录损失
        self.log_dict = {
            'recon_loss': recon_loss.item(),
            'perceptual_loss': perceptual_loss.item(),
            'codebook_loss': codebook_loss.item(),
            'perplexity': info['perplexity'],
            'total_loss': total_loss.item()
        }
```

**训练流程**:
1. 加载正常光照图像数据集
2. 使用冻结的 DINOv2 提取特征
3. 训练 VQ-GAN 编码器、向量量化层、解码器
4. 可选地训练判别器（提高重建质量）
5. 保存训练好的码本权重



### 7. 训练模型 - 阶段2（扩散模型）

**模块名称**: `SemanticGuidedIRSDEModel`

**位置**: `models/semantic_guided_irsde_model.py`

**职责**:
- 管理语义引导的 IR-SDE 扩散模型训练
- 集成 DINOv2、码本检索、SemanticGuidedUNet
- 计算匹配损失

**接口设计**:

```python
class SemanticGuidedIRSDEModel(BaseModel):
    """语义引导的 IR-SDE 模型"""
    
    def __init__(self, opt):
        """
        Args:
            opt: 配置字典
        """
        super().__init__(opt)
        
        # 构建网络
        self.dinov2_extractor = DINOv2FeatureExtractor(...)
        self.codebook = VQGANCodebook(...)  # 加载预训练权重
        self.codebook_retriever = CodebookRetriever(self.codebook, ...)
        self.netG = SemanticGuidedUNet(...)
        
        # 冻结 DINOv2 和码本
        self.dinov2_extractor.eval()
        self.codebook.eval()
        for param in self.dinov2_extractor.parameters():
            param.requires_grad = False
        for param in self.codebook.parameters():
            param.requires_grad = False
        
        # 损失函数
        self.loss_fn = MatchingLoss(...)
        
    def feed_data(self, state, LQ, GT=None):
        """
        输入数据
        
        Args:
            state: (B, C, H, W) 噪声状态
            LQ: (B, C, H, W) 低光图像
            GT: (B, C, H, W) 正常光照图像
        """
        self.state = state.to(self.device)
        self.condition = LQ.to(self.device)
        if GT is not None:
            self.state_0 = GT.to(self.device)
        
        # 提取 DINOv2 特征并检索码本
        with torch.no_grad():
            dinov2_features = self.dinov2_extractor(LQ)
            self.codebook_features, info = self.codebook_retriever(dinov2_features)
    
    def forward(self, x, t):
        """
        前向传播
        
        Args:
            x: (B, C, H, W) 输入
            t: (B,) 时间步
        
        Returns:
            noise: (B, C, H, W) 预测的噪声
        """
        return self.netG(x, self.condition, t, self.codebook_features)
    
    def optimize_parameters(self, optimizer, sde, timesteps, step):
        """
        优化参数
        
        Args:
            optimizer: 优化器
            sde: SDE 对象
            timesteps: (B,) 时间步
            step: 当前步数
        """
        sde.set_mu(self.condition)
        timesteps = timesteps.to(self.device)
        
        # 前向传播
        optimizer.zero_grad()
        
        # 预测噪声
        noise = sde.noise_fn(self.state, timesteps.squeeze())
        score = sde.get_score_from_noise(noise, timesteps)
        
        # 计算目标
        xt_1_pred = sde.reverse_sde_step_mean(self.state, score, timesteps)
        xt_1_target = sde.reverse_optimum_step(self.state, self.state_0, timesteps)
        
        # 损失
        loss = self.loss_weight * self.loss_fn(xt_1_pred, xt_1_target)
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        # 更新 EMA
        if hasattr(self, 'ema'):
            self.ema.update()
        
        # 记录损失
        self.log_dict = {'loss': loss.item()}
    
    def test(self, sde, save_states=False):
        """
        测试/推理
        
        Args:
            sde: SDE 对象
            save_states: 是否保存中间状态
        """
        sde.set_mu(self.condition)
        
        # 提取特征并检索码本（如果还没有）
        if not hasattr(self, 'codebook_features'):
            with torch.no_grad():
                dinov2_features = self.dinov2_extractor(self.condition)
                self.codebook_features, _ = self.codebook_retriever(dinov2_features)
        
        self.netG.eval()
        with torch.no_grad():
            self.output = sde.reverse_sde(self.state, save_states=save_states)
        self.netG.train()
```

**训练流程**:
1. 加载配对的低光图像和正常光照图像
2. 加载冻结的 DINOv2 和预训练的码本
3. 对每个训练样本:
   - 提取低光图像的 DINOv2 特征
   - 检索码本获取引导特征
   - 使用 IR-SDE 生成噪声状态
   - 训练 SemanticGuidedUNet 预测噪声
4. 计算匹配损失并优化



## 数据流设计

### 阶段1：码本学习

```
正常光照图像 (B, 3, H, W)
    ↓
DINOv2 特征提取 (冻结)
    ↓
DINOv2 特征 (B, N, D)  [N = H/14 * W/14, D = 768 for vitb]
    ↓
VQ-GAN 编码器
    ↓
潜在表示 (B, codebook_dim, H', W')
    ↓
向量量化
    ↓
量化特征 (B, codebook_dim, H', W') + 码本损失
    ↓
VQ-GAN 解码器
    ↓
重建图像 (B, 3, H, W)
    ↓
损失计算: L_recon + L_perceptual + L_gan + L_codebook
```

### 阶段2：扩散模型训练

```
低光图像 (B, 3, H, W)          正常光照图像 (B, 3, H, W)
    ↓                                ↓
DINOv2 特征提取 (冻结)          IR-SDE 添加噪声
    ↓                                ↓
DINOv2 特征 (B, N, D)           噪声状态 x_t (B, 3, H, W)
    ↓
码本检索 (余弦相似度)
    ↓
码本特征 (B, codebook_dim, H', W')
    ↓
    └──────────────┐
                   ↓
    ┌──────────────┴──────────────┐
    │   SemanticGuidedUNet        │
    │                             │
    │  输入: x_t, 低光图像, t     │
    │  Cross-Attention: 码本特征  │
    │                             │
    │  输出: 预测噪声             │
    └──────────────┬──────────────┘
                   ↓
            预测的逆向步骤 x_{t-1}
                   ↓
    损失: L_matching = ||x_{t-1}^pred - x_{t-1}^optimal||
```

### 推理阶段

```
低光图像 (B, 3, H, W)
    ↓
DINOv2 特征提取 (冻结)
    ↓
DINOv2 特征 (B, N, D)
    ↓
码本检索 (余弦相似度)
    ↓
码本特征 (B, codebook_dim, H', W')
    ↓
初始化: x_T = 低光图像 + 噪声
    ↓
for t = T to 1:
    ↓
    预测噪声: noise = SemanticGuidedUNet(x_t, 低光图像, t, 码本特征)
    ↓
    计算 score: score = -noise / sigma_bar(t)
    ↓
    逆向扩散: x_{t-1} = x_t + drift(x_t, score, t) + dispersion(x_t, t)
    ↓
增强后的图像 x_0
```



## 配置文件设计

### 阶段1配置：`configs/train_codebook.yml`

```yaml
#### 通用设置
name: VQGANCodebook
use_tb_logger: true
model: vqgan
gpu_ids: [0]

#### DINOv2 设置
dinov2:
  model_name: vitb  # vits, vitb, vitl, vitg
  pretrained_path: ./pretrained/dinov2_vitb14.pth
  freeze: true
  feature_layer: -1
  return_cls_token: false

#### VQ-GAN 设置
vqgan:
  dinov2_dim: 768  # vitb 的特征维度
  hidden_dim: 512
  codebook_size: 1024  # 码本大小
  codebook_dim: 256    # 码字维度
  num_res_blocks: 2
  commitment_cost: 0.25

#### 数据集
datasets:
  train:
    name: NormalLightImages
    dataroot: /path/to/normal_light_images
    use_shuffle: true
    n_workers: 8
    batch_size: 16
    image_size: 256
    use_flip: true
    use_rot: true
    color: RGB

#### 网络结构（判别器，可选）
discriminator:
  use_gan: true
  ndf: 64
  n_layers: 3

#### 训练设置
train:
  optimizer: AdamW
  lr_G: !!float 1e-4
  lr_D: !!float 4e-4
  lr_scheme: CosineAnnealingLR
  beta1: 0.5
  beta2: 0.9
  niter: 100000
  warmup_iter: 1000
  
  # 损失权重
  lambda_recon: 1.0
  lambda_perceptual: 1.0
  lambda_codebook: 1.0
  lambda_gan: 0.1
  
  manual_seed: 0
  val_freq: !!float 2e3

#### 日志
logger:
  print_freq: 100
  save_checkpoint_freq: !!float 5e3
```

### 阶段2配置：`configs/train_semantic_guided.yml`

```yaml
#### 通用设置
name: SemanticGuidedIRSDE
use_tb_logger: true
model: semantic_guided_irsde
gpu_ids: [0]

#### SDE 设置
sde:
  max_sigma: 50
  num_steps: 100
  schedule: cosine
  eps: 0.005

#### DINOv2 设置
dinov2:
  model_name: vitb
  pretrained_path: ./pretrained/dinov2_vitb14.pth
  freeze: true

#### 码本设置
codebook:
  pretrained_path: ./experiments/VQGANCodebook/models/100000_codebook.pth
  freeze: true
  top_k: 1  # 检索 Top-K 个码字
  temperature: 1.0
  use_weighted: true

#### 数据集
datasets:
  train:
    name: LOL
    dataroot_GT: /path/to/normal_images
    dataroot_LQ: /path/to/low_light_images
    use_shuffle: true
    n_workers: 8
    batch_size: 8
    GT_size: 256
    LR_size: 256
    use_flip: true
    use_rot: true
    color: RGB
  
  val:
    name: LOL
    dataroot_GT: /path/to/val/normal_images
    dataroot_LQ: /path/to/val/low_light_images

#### 网络结构
network_G:
  which_model_G: SemanticGuidedUNet
  setting:
    in_nc: 3
    out_nc: 3
    nf: 64
    depth: 4
    codebook_dim: 256
    use_cross_attn: true
    cross_attn_layers: [0, 1, 2, 3]  # 在所有层使用 Cross-Attention
    num_heads: 8

#### 训练设置
train:
  optimizer: AdamW
  lr_G: !!float 2e-5
  lr_scheme: CosineAnnealingLR
  beta1: 0.9
  beta2: 0.99
  niter: 500000
  warmup_iter: 5000
  
  # 损失设置
  is_weighted: false
  loss_type: l1
  weight: 1.0
  
  # EMA
  ema_beta: 0.995
  ema_update_every: 10
  
  manual_seed: 0
  val_freq: !!float 5e3

#### 日志
logger:
  print_freq: 100
  save_checkpoint_freq: !!float 5e3
```



## 损失函数设计

### 阶段1：码本学习损失

```python
# 1. 重建损失（L1 或 L2）
L_recon = ||reconstructed - gt||_1

# 2. 感知损失（LPIPS）
L_perceptual = LPIPS(reconstructed, gt)

# 3. 对抗损失（可选）
L_gan_G = -log(D(reconstructed))
L_gan_D = -log(D(gt)) - log(1 - D(reconstructed))

# 4. 码本损失
# 4.1 Commitment loss（编码器承诺损失）
L_commit = ||z_e - sg(z_q)||_2^2
# z_e: 编码器输出，z_q: 量化后的特征，sg: stop gradient

# 4.2 Codebook loss（码本更新损失）
L_codebook = ||sg(z_e) - z_q||_2^2

# 4.3 Codebook diversity loss（可选，鼓励码本多样性）
# 计算码本利用率（perplexity）
perplexity = exp(-sum(p_i * log(p_i)))
# p_i: 第 i 个码字被使用的概率

# 总损失
L_total = λ_recon * L_recon + 
          λ_perceptual * L_perceptual + 
          λ_gan * L_gan_G + 
          λ_commit * L_commit + 
          λ_codebook * L_codebook
```

**推荐权重**:
- `λ_recon = 1.0`
- `λ_perceptual = 1.0`
- `λ_gan = 0.1`（如果使用）
- `λ_commit = 0.25`
- `λ_codebook = 1.0`（通过 EMA 更新，不需要显式梯度）

### 阶段2：扩散模型损失

```python
# IR-SDE 匹配损失
# 预测的逆向步骤
x_{t-1}^pred = reverse_sde_step_mean(x_t, score, t)

# 最优逆向步骤（使用 GT）
x_{t-1}^optimal = reverse_optimum_step(x_t, x_0, t)

# 匹配损失
L_matching = ||x_{t-1}^pred - x_{t-1}^optimal||_1

# 可选：语义一致性损失
# 确保去噪过程保持语义结构
with torch.no_grad():
    feat_gt = DINOv2(x_0)
feat_pred = DINOv2(x_{t-1}^pred)
L_semantic = ||feat_pred - feat_gt||_2

# 总损失
L_total = L_matching + λ_semantic * L_semantic
```

**推荐权重**:
- `λ_semantic = 0.1`（可选）



## 训练脚本设计

### 阶段1训练脚本：`train_codebook.py`

```python
"""
训练 VQ-GAN 码本
"""

import argparse
import logging
import torch
from torch.utils.data import DataLoader

from utils.config import parse_config
from data.normal_light_dataset import NormalLightDataset
from models.vqgan_model import VQGANModel
from core.codebook_trainer import CodebookTrainer

def main():
    # 解析配置
    parser = argparse.ArgumentParser()
    parser.add_argument('-opt', type=str, required=True, help='配置文件路径')
    args = parser.parse_args()
    
    opt = parse_config(args.opt)
    
    # 创建数据加载器
    train_dataset = NormalLightDataset(opt['datasets']['train'])
    train_loader = DataLoader(
        train_dataset,
        batch_size=opt['datasets']['train']['batch_size'],
        shuffle=True,
        num_workers=opt['datasets']['train']['n_workers'],
        pin_memory=True
    )
    
    # 创建模型
    model = VQGANModel(opt)
    model.print_network()
    
    # 创建训练器
    trainer = CodebookTrainer(model, train_loader, None, opt)
    
    # 开始训练
    trainer.train()

if __name__ == '__main__':
    main()
```

### 阶段2训练脚本：`train_semantic_guided.py`

```python
"""
训练语义引导的 IR-SDE 扩散模型
"""

import argparse
import logging
import torch
from torch.utils.data import DataLoader

from utils.config import parse_config
from data.lol_datasets import LOLDataset
from models.semantic_guided_irsde_model import SemanticGuidedIRSDEModel
from models.SDE.irsde import IRSDE
from core.trainer import Trainer

def main():
    # 解析配置
    parser = argparse.ArgumentParser()
    parser.add_argument('-opt', type=str, required=True, help='配置文件路径')
    args = parser.parse_args()
    
    opt = parse_config(args.opt)
    
    # 创建数据加载器
    train_dataset = LOLDataset(opt['datasets']['train'])
    train_loader = DataLoader(
        train_dataset,
        batch_size=opt['datasets']['train']['batch_size'],
        shuffle=True,
        num_workers=opt['datasets']['train']['n_workers'],
        pin_memory=True
    )
    
    val_dataset = LOLDataset(opt['datasets']['val'])
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=1
    )
    
    # 创建 SDE
    sde = IRSDE(
        max_sigma=opt['sde']['max_sigma'],
        num_steps=opt['sde']['num_steps'],
        schedule=opt['sde']['schedule'],
        eps=opt['sde']['eps'],
        device='cuda'
    )
    
    # 创建模型
    model = SemanticGuidedIRSDEModel(opt)
    model.print_network()
    
    # 创建训练器
    trainer = Trainer(model, sde, train_loader, val_loader, opt)
    
    # 开始训练
    trainer.train()

if __name__ == '__main__':
    main()
```

### 推理脚本：`test_semantic_guided.py`

```python
"""
测试语义引导的 IR-SDE 模型
"""

import argparse
import os
import torch
from torch.utils.data import DataLoader

from utils.config import parse_config
from data.lol_datasets import LOLDataset
from models.semantic_guided_irsde_model import SemanticGuidedIRSDEModel
from models.SDE.irsde import IRSDE
from core.tester import Tester

def main():
    # 解析配置
    parser = argparse.ArgumentParser()
    parser.add_argument('-opt', type=str, required=True, help='配置文件路径')
    args = parser.parse_args()
    
    opt = parse_config(args.opt)
    opt['is_train'] = False
    
    # 创建数据加载器
    test_dataset = LOLDataset(opt['datasets']['test'])
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=1
    )
    
    # 创建 SDE
    sde = IRSDE(
        max_sigma=opt['sde']['max_sigma'],
        num_steps=opt['sde']['num_steps'],
        schedule=opt['sde']['schedule'],
        eps=opt['sde']['eps'],
        device='cuda'
    )
    
    # 创建模型
    model = SemanticGuidedIRSDEModel(opt)
    
    # 创建测试器
    tester = Tester(model, sde, test_loader, opt)
    
    # 开始测试
    tester.test()

if __name__ == '__main__':
    main()
```



## 实现优先级与依赖关系

### 实现顺序

```
阶段0：基础设施
├── DINOv2FeatureExtractor
├── 数据集扩展（支持正常光照图像）
└── 配置文件模板

阶段1：码本学习
├── VectorQuantizer
├── VQGANCodebook (编码器 + 解码器)
├── VQGANModel
├── CodebookTrainer
└── train_codebook.py

阶段2：扩散模型
├── CrossAttentionBlock
├── SemanticGuidedUNet
├── CodebookRetriever
├── SemanticGuidedIRSDEModel
└── train_semantic_guided.py

阶段3：测试与优化
├── test_semantic_guided.py
├── 评估指标
└── 可视化工具
```

### 模块依赖图

```
DINOv2FeatureExtractor
    ↓
    ├─→ VQGANCodebook
    │       ↓
    │   VQGANModel
    │       ↓
    │   CodebookTrainer
    │
    └─→ CodebookRetriever
            ↓
        CrossAttentionBlock
            ↓
        SemanticGuidedUNet
            ↓
        SemanticGuidedIRSDEModel
            ↓
        Trainer (复用现有)
```

## 关键技术细节

### 1. 特征维度匹配

**问题**: DINOv2 输出的特征是 `(B, N, D)`，需要转换为 2D 特征图用于卷积操作。

**解决方案**:
```python
# DINOv2 输出: (B, N, D)，其中 N = H/14 * W/14
B, N, D = dinov2_features.shape
H_feat = W_feat = int(math.sqrt(N))

# Reshape 为 2D 特征图
features_2d = dinov2_features.transpose(1, 2).reshape(B, D, H_feat, W_feat)
# 输出: (B, D, H_feat, W_feat)
```

### 2. 码本特征的空间对齐

**问题**: 码本特征的空间分辨率可能与 UNet 各层的特征图不匹配。

**解决方案**:
```python
def align_codebook_features(codebook_feat, target_size):
    """
    将码本特征插值到目标尺寸
    
    Args:
        codebook_feat: (B, D, H, W)
        target_size: (H', W')
    
    Returns:
        aligned_feat: (B, D, H', W')
    """
    return F.interpolate(
        codebook_feat,
        size=target_size,
        mode='bilinear',
        align_corners=False
    )
```

### 3. Cross-Attention 的高效实现

**问题**: 对高分辨率特征图进行 Cross-Attention 计算量大。

**解决方案**:
- 使用 `torch.nn.functional.scaled_dot_product_attention`（PyTorch 2.0+）
- 或使用 Flash Attention
- 在低分辨率层（瓶颈层）使用完整 attention，高分辨率层使用 Linear Attention

```python
# 使用 PyTorch 2.0 的高效实现
attn_output = F.scaled_dot_product_attention(
    query, key, value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False
)
```

### 4. 码本检索的批量优化

**问题**: 对每个样本单独检索码本效率低。

**解决方案**:
```python
# 批量计算余弦相似度
# query: (B, D), codebook: (N, D)
query_norm = F.normalize(query, p=2, dim=-1)  # (B, D)
codebook_norm = F.normalize(codebook, p=2, dim=-1)  # (N, D)

# 批量矩阵乘法
similarities = torch.matmul(query_norm, codebook_norm.T)  # (B, N)

# Top-K 检索
top_k_sim, top_k_idx = torch.topk(similarities, k=self.top_k, dim=-1)
```

### 5. 内存优化

**策略**:
1. **冻结不训练的模块**: DINOv2 和码本在阶段2冻结，不计算梯度
2. **梯度检查点**: 对 UNet 的深层使用 gradient checkpointing
3. **混合精度训练**: 使用 `torch.cuda.amp` 进行 FP16 训练
4. **码本特征缓存**: 在一个 epoch 内缓存 DINOv2 特征（如果数据集不大）

```python
# 混合精度训练示例
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

with autocast():
    loss = model.compute_loss(...)

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```



## 测试策略

### 单元测试

```python
# tests/test_dinov2_extractor.py
def test_dinov2_feature_extraction():
    """测试 DINOv2 特征提取"""
    extractor = DINOv2FeatureExtractor(model_name='vitb')
    x = torch.randn(2, 3, 224, 224)
    features = extractor(x)
    assert features.shape == (2, 256, 768)  # 224/14=16, 16*16=256

# tests/test_vqgan_codebook.py
def test_vector_quantization():
    """测试向量量化"""
    vq = VectorQuantizer(num_embeddings=512, embedding_dim=256)
    z = torch.randn(2, 256, 16, 16)
    quantized, loss, perplexity, _ = vq(z)
    assert quantized.shape == z.shape
    assert loss.item() >= 0
    assert perplexity > 0

# tests/test_codebook_retriever.py
def test_codebook_retrieval():
    """测试码本检索"""
    # 创建模拟码本
    codebook = MockCodebook(codebook_size=512, codebook_dim=256)
    retriever = CodebookRetriever(codebook, top_k=3)
    
    query = torch.randn(2, 256, 768)  # DINOv2 特征
    retrieved, info = retriever(query)
    
    assert retrieved.shape[0] == 2
    assert info['similarities'].shape == (2, 3)

# tests/test_cross_attention.py
def test_cross_attention():
    """测试 Cross-Attention"""
    cross_attn = CrossAttentionBlock(
        query_dim=64,
        context_dim=256,
        num_heads=8
    )
    
    x = torch.randn(2, 64, 32, 32)  # UNet 特征
    context = torch.randn(2, 256, 16, 16)  # 码本特征
    
    out = cross_attn(x, context)
    assert out.shape == x.shape
```

### 集成测试

```python
# tests/test_semantic_guided_unet.py
def test_semantic_guided_unet_forward():
    """测试 SemanticGuidedUNet 前向传播"""
    model = SemanticGuidedUNet(
        in_nc=3,
        out_nc=3,
        nf=64,
        depth=4,
        codebook_dim=256,
        use_cross_attn=True
    )
    
    xt = torch.randn(2, 3, 128, 128)
    cond = torch.randn(2, 3, 128, 128)
    time = torch.tensor([50, 50])
    codebook_feat = torch.randn(2, 256, 16, 16)
    
    noise = model(xt, cond, time, codebook_feat)
    assert noise.shape == (2, 3, 128, 128)

# tests/test_end_to_end.py
def test_end_to_end_inference():
    """测试端到端推理"""
    # 加载模型
    opt = load_config('configs/test.yml')
    model = SemanticGuidedIRSDEModel(opt)
    sde = IRSDE(...)
    
    # 准备数据
    lq = torch.randn(1, 3, 256, 256)
    noisy = sde.noise_state(lq)
    
    # 推理
    model.feed_data(noisy, lq)
    model.test(sde)
    
    # 检查输出
    output = model.get_current_visuals()['Output']
    assert output.shape == (3, 256, 256)
```

### 性能测试

```python
# tests/test_performance.py
def test_inference_speed():
    """测试推理速度"""
    model = SemanticGuidedIRSDEModel(opt)
    model.eval()
    
    x = torch.randn(1, 3, 512, 512).cuda()
    
    # 预热
    for _ in range(10):
        with torch.no_grad():
            _ = model.test(sde)
    
    # 计时
    import time
    start = time.time()
    for _ in range(100):
        with torch.no_grad():
            _ = model.test(sde)
    end = time.time()
    
    avg_time = (end - start) / 100
    print(f"Average inference time: {avg_time:.3f}s")
    assert avg_time < 5.0  # 要求小于 5 秒

def test_memory_usage():
    """测试显存占用"""
    model = SemanticGuidedIRSDEModel(opt).cuda()
    
    torch.cuda.reset_peak_memory_stats()
    
    x = torch.randn(1, 3, 512, 512).cuda()
    model.test(sde)
    
    peak_memory = torch.cuda.max_memory_allocated() / 1024**3
    print(f"Peak memory: {peak_memory:.2f} GB")
    assert peak_memory < 12.0  # 要求小于 12GB
```

## 评估指标

### 图像质量指标

1. **PSNR (Peak Signal-to-Noise Ratio)**
   - 衡量像素级重建质量
   - 目标: > 20 dB

2. **SSIM (Structural Similarity Index)**
   - 衡量结构相似性
   - 目标: > 0.80

3. **LPIPS (Learned Perceptual Image Patch Similarity)**
   - 衡量感知质量
   - 目标: < 0.20

### 色彩质量指标

4. **Delta E (CIE ΔE)**
   - 衡量色彩保真度
   - 目标: < 10

5. **Color Histogram Correlation**
   - 衡量色彩分布相似性
   - 目标: > 0.85

### 对比度指标

6. **Contrast Enhancement Ratio**
   - 衡量对比度提升程度
   - 计算: `std(output) / std(input)`

### 码本利用率

7. **Codebook Perplexity**
   - 衡量码本的有效利用率
   - 目标: > 100（对于 1024 大小的码本）

8. **Codebook Usage Rate**
   - 被使用的码字比例
   - 目标: > 80%



## 潜在风险与解决方案

### 风险1: 码本学习不充分

**问题**: 码本可能无法充分捕获正常光照图像的多样性。

**解决方案**:
- 增大码本大小（1024 → 2048）
- 使用更大的训练数据集
- 监控 codebook perplexity，确保码本利用率高
- 使用 codebook diversity loss 鼓励多样性

### 风险2: 检索到的码字不相关

**问题**: 低光图像的 DINOv2 特征可能与正常光照图像差异较大，导致检索不准确。

**解决方案**:
- 在码本学习阶段，也使用低光图像的 DINOv2 特征进行训练
- 使用 Top-K 检索而不是 Top-1，增加鲁棒性
- 调整 temperature 参数，控制权重分布
- 可选：训练一个轻量级的特征对齐网络

### 风险3: Cross-Attention 引入过多计算开销

**问题**: 在多个层级使用 Cross-Attention 可能显著增加推理时间。

**解决方案**:
- 只在关键层（瓶颈层和部分解码器层）使用 Cross-Attention
- 使用 Linear Attention 或 Efficient Attention
- 降低注意力头数（8 → 4）
- 使用混合精度推理（FP16）

### 风险4: 训练不稳定

**问题**: 两阶段训练可能导致梯度爆炸或消失。

**解决方案**:
- 使用梯度裁剪: `torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0)`
- 使用 warmup 学习率调度
- 监控梯度范数，及时调整学习率
- 使用 EMA 稳定训练

### 风险5: 过拟合到训练数据

**问题**: 模型可能过度依赖训练集中的特定模式。

**解决方案**:
- 使用数据增强（随机裁剪、翻转、旋转、色彩抖动）
- 使用 Dropout 和 Weight Decay
- 定期在验证集上评估，使用 early stopping
- 增大训练数据集的多样性

## 未来扩展方向

### 1. 多尺度码本

使用不同分辨率的码本，分别捕获全局和局部特征：
```python
class MultiScaleCodebook(nn.Module):
    def __init__(self):
        self.global_codebook = VQGANCodebook(...)  # 低分辨率
        self.local_codebook = VQGANCodebook(...)   # 高分辨率
```

### 2. 自适应码本检索

根据图像内容动态调整 Top-K 和 temperature：
```python
class AdaptiveRetriever(nn.Module):
    def __init__(self):
        self.top_k_predictor = nn.Linear(dinov2_dim, 1)
        self.temp_predictor = nn.Linear(dinov2_dim, 1)
```

### 3. 条件码本

为不同的降质类型（低光、噪声、模糊）训练不同的码本：
```python
class ConditionalCodebook(nn.Module):
    def __init__(self):
        self.codebooks = nn.ModuleDict({
            'lowlight': VQGANCodebook(...),
            'noise': VQGANCodebook(...),
            'blur': VQGANCodebook(...)
        })
```

### 4. 端到端联合训练

在阶段2同时微调码本和扩散模型：
```python
# 解冻码本的部分参数
for param in self.codebook.decoder.parameters():
    param.requires_grad = True
```

### 5. 其他语义特征提取器

尝试其他预训练模型：
- **CLIP**: 更强的语义理解
- **MAE**: 自监督学习的特征
- **SAM**: 分割先验

## 总结

本设计文档详细描述了基于 DINOv2 语义先验和 VQ-GAN 码本的 IR-SDE 低光图像增强系统。核心创新点包括：

1. **语义引导的码本**: 使用 DINOv2 提取的语义特征构建离散码本，捕获正常光照图像的色彩、对比度、纹理等视觉先验
2. **余弦相似度检索**: 通过余弦相似度在码本中检索最相关的语义特征，为低光图像提供引导
3. **Cross-Attention 注入**: 在 UNet 的多个层级使用 Cross-Attention 将码本特征注入到扩散过程中
4. **两阶段训练**: 先训练码本，再训练扩散模型，确保训练稳定性和效果

该系统充分利用了现有的 IR-SDE 框架，通过模块化设计实现了灵活的扩展和维护。
