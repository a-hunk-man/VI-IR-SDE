# 需求文档

## 简介

本系统提出一种基于**语义引导双空间扩散**的低光图像增强方法，通过 DINOv2 语义码本和时间步自适应检索机制，在特征空间和图像空间同时进行扩散重建。

**与现有方法（如 GLARE）的核心差异：**

现有的码本检索方法（如 GLARE）使用 Normalizing Flow 对齐低光和正常光的特征分布，然后进行码本检索。然而，Flow-based 方法需要严格的可逆性约束，且特征对齐和图像重建是分离的两个阶段。

**我们的创新思路：**

1. **Diffusion-Based 特征对齐 vs Flow-Based 特征对齐**
   - 用扩散模型（SDE）替代 Normalizing Flow 进行特征空间对齐
   - 更灵活，无需可逆性约束，训练更稳定

2. **双空间协同扩散**
   - **特征空间 SDE**：将低光 DINOv2 特征扩散对齐到正常光特征分布
   - **图像空间 SDE**：用 IR-SDE 进行图像重建
   - 两个扩散过程相互引导，协同优化

3. **DINOv2 语义码本**
   - 用预训练的 DINOv2 提取语义特征构建码本（而非自训练编码器）
   - 语义特征对光照变化更鲁棒，无需复杂的特征对齐即可检索

4. **时间步自适应码本检索**
   - 在扩散的不同时间步检索不同粒度的码本
   - 早期：全局语义码本；后期：局部细节码本

5. **基于 IR-SDE 的生成模型**
   - 使用 IR-SDE（图像恢复随机微分方程）而非确定性解码器
   - 更适合处理低光图像的不确定性和多样性

## 术语表

- **LowLightEnhancementSystem**: 整个低光图像增强系统
- **LowLightEnhancementSystem**: 整个低光图像增强系统
- **FeatureSpaceSDE**: 特征空间的随机微分方程，用于对齐低光和正常光的 DINOv2 特征分布
- **ImageSpaceSDE**: 图像空间的 IR-SDE，用于图像重建
- **DualSpaceDiffusion**: 双空间协同扩散模块，协调特征空间和图像空间的扩散过程
- **DINOv2Encoder**: DINOv2 视觉 Transformer 模型，用于提取图像的语义特征
- **SemanticCodebook**: 基于 DINOv2 语义特征的离散码本
- **VectorQuantizer**: 向量量化层，将连续特征映射到离散码本
- **TimeAdaptiveRetriever**: 时间步自适应码本检索模块
- **MultiScaleCodebook**: 多尺度码本，包含全局语义码本和局部细节码本
- **FeatureAlignmentNetwork**: 特征对齐网络，基于扩散模型
- **SemanticGuidedUNet**: 语义引导的 UNet 去噪网络
- **NormalLightImage**: 正常光照条件下拍摄的图像
- **LowLightImage**: 低光照条件下拍摄的图像
- **SemanticFeature**: 从 DINOv2 提取的语义特征
- **AlignedFeature**: 经过特征空间扩散对齐后的特征
- **CodebookEntry**: 码本中的单个码字
- **TimeStep**: 扩散过程的时间步

## 需求

### 需求 1: DINOv2 语义特征提取

**用户故事:** 作为系统开发者，我希望能够使用 DINOv2 从图像中提取丰富的语义特征，以便为后续的码本学习和图像重建提供高质量的语义先验。

#### 验收标准

1. WHEN 输入一张图像，THE SemanticFeatureExtractor SHALL 使用预训练的 DINOv2 模型提取多尺度语义特征
2. THE SemanticFeatureExtractor SHALL 支持提取 DINOv2 的中间层特征（patch tokens），以捕获不同层次的语义信息
3. THE SemanticFeatureExtractor SHALL 输出形状为 [B, H/14, W/14, C] 的特征图，其中 B 为批次大小，H 和 W 为输入图像尺寸，C 为特征维度
4. WHERE 使用不同的 DINOv2 模型变体（vits/vitb/vitl/vitg），THE SemanticFeatureExtractor SHALL 正确加载对应的预训练权重
5. THE SemanticFeatureExtractor SHALL 在推理时冻结 DINOv2 的权重，以保持预训练的语义表征能力

### 需求 2: VQ-GAN 码本学习

**用户故事:** 作为系统开发者，我希望能够从正常光照图像的 DINOv2 语义特征中学习一个离散码本，以便构建包含色彩、对比度、饱和度、纹理等视觉先验的"记忆库"。

#### 验收标准

1. THE CodebookLearningModule SHALL 接收正常光照图像作为输入，使用冻结的 DINOv2 提取语义特征
2. THE CodebookLearningModule SHALL 包含一个编码器，将 DINOv2 语义特征编码为连续的潜在表示
3. THE CodebookLearningModule SHALL 通过向量量化层（Vector Quantization）将连续潜在表示映射到离散码本
4. THE VQGANCodebook SHALL 包含可配置数量的码字（codebook size，建议 512-2048），每个码字的维度与 DINOv2 特征维度匹配或可配置
5. THE CodebookLearningModule SHALL 包含一个解码器，将量化后的码本特征重建为原始图像或其特征表示
6. WHEN 训练时，THE CodebookLearningModule SHALL 同时优化重建损失、感知损失、对抗损失和码本损失（commitment loss + codebook diversity loss）
7. THE VQGANCodebook SHALL 确保学到的码字能够有效编码正常光照图像的色彩、对比度、饱和度、纹理等视觉特征
8. THE CodebookLearningModule SHALL 在训练完成后冻结码本，供扩散模型使用

### 需求 3: 时间步自适应码本检索

**用户故事:** 作为系统开发者，我希望设计一个时间步自适应的码本检索机制，在扩散的不同阶段检索不同粒度的语义特征，以便更精确地引导重建过程。

#### 验收标准

1. THE TimeAdaptiveRetriever SHALL 根据当前扩散时间步动态调整检索策略
2. WHEN 时间步 t 较大（早期扩散阶段）时，THE TimeAdaptiveRetriever SHALL 检索全局语义码本，捕获整体光照和场景结构
3. WHEN 时间步 t 较小（后期扩散阶段）时，THE TimeAdaptiveRetriever SHALL 检索局部细节码本，捕获纹理和边缘信息
4. THE TimeAdaptiveRetriever SHALL 使用余弦相似度作为距离度量，计算特征与码本的相似度
5. THE TimeAdaptiveRetriever SHALL 支持 Top-K 检索，K 值可根据时间步自适应调整（早期 K 小，后期 K 大）
6. THE TimeAdaptiveRetriever SHALL 对检索到的码字进行加权组合，权重基于相似度和时间步
7. THE TimeAdaptiveRetriever SHALL 支持多尺度码本，包括全局码本（低分辨率）和局部码本（高分辨率）
8. THE TimeAdaptiveRetriever SHALL 在推理时缓存码本，避免重复加载
9. THE TimeAdaptiveRetriever SHALL 确保检索过程的计算效率，单次检索时间不超过 10ms（在 GPU 上）

### 需求 4: 特征空间扩散对齐

**用户故事:** 作为系统开发者，我希望设计一个基于扩散模型的特征对齐方法，将低光图像的 DINOv2 特征对齐到正常光特征分布，以便准确检索码本。

#### 验收标准

1. THE FeatureSpaceSDE SHALL 定义特征空间的前向扩散过程，将低光 DINOv2 特征逐步添加噪声
2. THE FeatureSpaceSDE SHALL 定义逆向去噪过程，将低光特征逐步对齐到正常光特征分布
3. THE FeatureSpaceSDE SHALL 使用与图像空间 IR-SDE 相同的噪声调度策略，保持一致性
4. THE FeatureAlignmentNetwork SHALL 预测特征空间的噪声或 score，用于逆向扩散
5. THE FeatureAlignmentNetwork SHALL 接收低光特征、时间步嵌入和可选的条件信息作为输入
6. THE FeatureSpaceSDE SHALL 支持可配置的扩散步数（建议 10-50 步，比图像空间少）
7. THE FeatureSpaceSDE SHALL 在训练时使用正常光 DINOv2 特征作为目标，计算对齐损失

### 需求 5: 双空间协同扩散

**用户故事:** 作为系统开发者，我希望设计特征空间和图像空间的协同扩散机制，使两个扩散过程相互引导，提高重建质量。

#### 验收标准

1. THE DualSpaceDiffusion SHALL 协调特征空间 SDE 和图像空间 SDE 的执行
2. THE DualSpaceDiffusion SHALL 支持两种协同模式：串行模式（先特征后图像）和并行模式（同时扩散）
3. WHEN 使用串行模式时，THE DualSpaceDiffusion SHALL 先完成特征空间对齐，再进行图像空间重建
4. WHEN 使用并行模式时，THE DualSpaceDiffusion SHALL 在每个时间步同时更新特征和图像
5. THE DualSpaceDiffusion SHALL 设计特征到图像的引导机制，将对齐后的特征用于图像去噪
6. THE DualSpaceDiffusion SHALL 设计图像到特征的反馈机制，用图像空间的中间结果优化特征对齐
7. THE DualSpaceDiffusion SHALL 支持可配置的协同权重，平衡两个空间的优化目标

### 需求 6: IR-SDE 图像空间扩散

**用户故事:** 作为系统开发者，我希望定义一个适用于图像恢复任务的随机微分方程，以便通过扩散过程实现低光图像的渐进式增强。

#### 验收标准

1. THE IRSDE SHALL 定义前向扩散过程，将正常光照图像逐步添加噪声直至纯噪声
2. THE IRSDE SHALL 定义逆向去噪过程，从噪声或低光图像逐步恢复到正常光照图像
3. THE IRSDE SHALL 支持可配置的噪声调度策略（线性、余弦等）
4. THE IRSDE SHALL 定义扩散时间步数 T，通常在 100 到 1000 之间
5. THE IRSDE SHALL 提供从任意时间步 t 采样的功能，支持训练时的随机时间步采样
6. THE IRSDE SHALL 支持条件扩散，将低光图像作为条件输入

### 需求 5: 基于 Cross-Attention 的语义引导去噪网络

**用户故事:** 作为系统开发者，我希望设计一个带有 Cross-Attention 机制的 UNet 去噪网络，能够在扩散过程的多个层级利用码本特征进行语义引导。

#### 验收标准

1. THE SemanticGuidedDenoiser SHALL 基于现有的 ConditionalUNet 架构进行扩展，保持原有的时间步嵌入和条件输入机制
2. THE SemanticGuidedDenoiser SHALL 接收当前时间步的噪声图像、时间步嵌入、低光图像条件和检索到的码本特征作为输入
3. THE SemanticGuidedDenoiser SHALL 在 UNet 的编码器、瓶颈层（bottleneck）和解码器的多个层级插入 Cross-Attention 模块
4. THE CrossAttentionModule SHALL 使用 UNet 的特征图作为 Query，码本特征作为 Key 和 Value
5. THE CrossAttentionModule SHALL 支持多头注意力机制（multi-head attention），头数可配置（建议 4-8）
6. THE SemanticGuidedDenoiser SHALL 在每个 Cross-Attention 层后添加残差连接，保持训练稳定性
7. THE SemanticGuidedDenoiser SHALL 确保 Cross-Attention 的计算不会显著增加推理时间（增加不超过 30%）
8. THE SemanticGuidedDenoiser SHALL 输出预测的噪声，用于 IR-SDE 的逆向扩散步骤

### 需求 6: 语义引导的低光图像扩散重建

**用户故事:** 作为系统用户，我希望能够输入一张低光图像，系统通过码本引导的扩散过程自动重建，输出色彩、对比度、饱和度和细节都得到增强的图像。

#### 验收标准

1. WHEN 输入一张低光图像，THE LowLightEnhancementSystem SHALL 使用冻结的 DINOv2 提取其语义特征
2. THE LowLightEnhancementSystem SHALL 使用余弦相似度在预训练的码本中检索 Top-K 最相关的码字
3. THE LowLightEnhancementSystem SHALL 对检索到的码字进行加权组合，生成用于引导的码本特征
4. THE LowLightEnhancementSystem SHALL 初始化 IR-SDE 扩散过程，从低光图像添加噪声后的状态开始
5. THE LowLightEnhancementSystem SHALL 执行 T 步逆向扩散，每步使用 SemanticGuidedDenoiser 预测噪声
6. THE LowLightEnhancementSystem SHALL 在每个去噪步骤中，通过 Cross-Attention 将码本特征注入到 UNet 的多个层级
7. THE LowLightEnhancementSystem SHALL 输出最终去噪后的增强图像，确保色彩、对比度和细节相比输入有显著提升
8. THE LowLightEnhancementSystem SHALL 支持 DDPM 和 DDIM 采样策略，DDIM 步数可配置（建议 50-100）
9. THE LowLightEnhancementSystem SHALL 在推理时处理单张 512×512 图像的时间不超过 5 秒（在 GPU 上，使用 50 步 DDIM 采样）

### 需求 7: 完整工作流程

**用户故事:** 作为系统开发者，我希望明确整个系统从训练到推理的完整工作流程，确保各模块协同工作。

#### 验收标准

1. **训练流程 - 阶段1（码本学习）：** THE LowLightEnhancementSystem SHALL 加载正常光照图像数据集
2. **训练流程 - 阶段1（码本学习）：** THE LowLightEnhancementSystem SHALL 使用冻结的 DINOv2 批量提取语义特征
3. **训练流程 - 阶段1（码本学习）：** THE LowLightEnhancementSystem SHALL 训练 VQ-GAN，学习将 DINOv2 特征量化为离散码本
4. **训练流程 - 阶段1（码本学习）：** THE LowLightEnhancementSystem SHALL 保存训练好的码本权重
5. **训练流程 - 阶段2（扩散模型）：** THE LowLightEnhancementSystem SHALL 加载配对的低光图像和正常光照图像数据集
6. **训练流程 - 阶段2（扩散模型）：** THE LowLightEnhancementSystem SHALL 加载冻结的 DINOv2 和预训练的码本
7. **训练流程 - 阶段2（扩散模型）：** THE LowLightEnhancementSystem SHALL 对每个训练样本，提取低光图像的 DINOv2 特征并检索码本
8. **训练流程 - 阶段2（扩散模型）：** THE LowLightEnhancementSystem SHALL 训练 SemanticGuidedUNet，使其能够利用码本特征进行去噪
9. **推理流程：** WHEN 输入低光图像，THE LowLightEnhancementSystem SHALL 依次执行：DINOv2 特征提取 → 码本检索 → IR-SDE 逆向扩散（带 Cross-Attention 引导）→ 输出增强图像
10. THE LowLightEnhancementSystem SHALL 确保推理流程中所有模块（DINOv2、码本、UNet）都处于评估模式

### 需求 9: 训练数据处理

**用户故事:** 作为系统开发者，我希望能够高效地加载和预处理训练数据，支持两阶段训练的不同需求。

#### 验收标准

1. **阶段1数据：** THE LowLightEnhancementSystem SHALL 支持加载正常光照图像数据集（用于码本学习）
2. **阶段2数据：** THE LowLightEnhancementSystem SHALL 支持加载配对的低光图像和正常光照图像数据集（用于扩散模型训练）
3. THE LowLightEnhancementSystem SHALL 对输入图像进行标准化预处理，使其符合 DINOv2 的输入要求（归一化到 [0, 1] 或 [-1, 1]）
4. THE LowLightEnhancementSystem SHALL 支持数据增强操作（随机裁剪、水平翻转、旋转），以提高模型泛化能力
5. THE LowLightEnhancementSystem SHALL 确保配对图像经过相同的数据增强操作，保持空间对应关系
6. THE LowLightEnhancementSystem SHALL 支持批量加载数据，批次大小可配置
7. THE LowLightEnhancementSystem SHALL 复用现有的数据加载器（如 LOLDataset），扩展以支持 DINOv2 特征提取

### 需求 8: 两阶段训练策略与损失函数

**用户故事:** 作为系统开发者，我希望采用两阶段训练策略，先训练码本，再训练扩散模型，并为每个阶段设计合适的损失函数。

#### 验收标准

1. **阶段1 - 码本学习：** THE CodebookLearningModule SHALL 使用冻结的 DINOv2 提取正常光照图像的语义特征
2. **阶段1 - 码本学习：** THE CodebookLearningModule SHALL 计算重建损失（L1 或 L2），衡量从码本重建的图像与原始图像的像素级差异
3. **阶段1 - 码本学习：** THE CodebookLearningModule SHALL 计算感知损失（LPIPS），衡量重建图像与原始图像的感知相似度
4. **阶段1 - 码本学习：** THE CodebookLearningModule SHALL 计算对抗损失（GAN loss），使用判别器提高重建图像的真实感
5. **阶段1 - 码本学习：** THE CodebookLearningModule SHALL 计算码本损失，包括 commitment loss（编码器承诺损失）和 codebook diversity loss（码本多样性损失）
6. **阶段1 - 码本学习：** THE CodebookLearningModule SHALL 在训练完成后冻结码本权重
7. **阶段2 - 扩散模型训练：** THE LowLightEnhancementSystem SHALL 使用冻结的 DINOv2 和码本
8. **阶段2 - 扩散模型训练：** THE LowLightEnhancementSystem SHALL 计算 IR-SDE 的匹配损失（matching loss），衡量预测的逆向步骤与最优逆向步骤的差异
9. **阶段2 - 扩散模型训练：** THE LowLightEnhancementSystem SHALL 支持加权损失，根据时间步调整损失权重
10. **阶段2 - 扩散模型训练：** THE LowLightEnhancementSystem SHALL 可选地计算语义一致性损失，确保去噪过程保持 DINOv2 特征的一致性
11. THE LowLightEnhancementSystem SHALL 提供可配置的损失权重，允许通过配置文件调整不同损失项的相对重要性

### 需求 11: 模型配置与管理

**用户故事:** 作为系统开发者，我希望能够灵活配置模型的各项超参数，并方便地保存和加载训练好的模型。

#### 验收标准

1. THE LowLightEnhancementSystem SHALL 支持通过配置文件指定 DINOv2 模型变体（vits/vitb/vitl/vitg）
2. THE LowLightEnhancementSystem SHALL 支持配置码本大小（codebook size）和嵌入维度（embedding dimension）
3. THE LowLightEnhancementSystem SHALL 支持配置编码器和解码器的网络架构参数（层数、通道数等）
4. THE LowLightEnhancementSystem SHALL 支持配置训练超参数（学习率、批次大小、训练轮数等）
5. THE LowLightEnhancementSystem SHALL 提供模型检查点保存功能，定期保存训练状态
6. THE LowLightEnhancementSystem SHALL 支持从检查点恢复训练或加载预训练模型进行推理

### 需求 12: 评估指标

**用户故事:** 作为系统开发者，我希望能够使用多种评估指标来量化低光图像增强的效果，以便评估和改进模型性能。

#### 验收标准

1. THE LowLightEnhancementSystem SHALL 计算 PSNR（峰值信噪比）来衡量重建图像的质量
2. THE LowLightEnhancementSystem SHALL 计算 SSIM（结构相似性）来衡量重建图像的结构保持能力
3. THE LowLightEnhancementSystem SHALL 计算 LPIPS（学习感知图像块相似度）来衡量感知质量
4. THE LowLightEnhancementSystem SHALL 计算色彩保真度指标（如 Delta E）来衡量色彩恢复效果
5. THE LowLightEnhancementSystem SHALL 在验证集上定期评估这些指标，并记录到日志中
6. THE LowLightEnhancementSystem SHALL 支持在测试集上生成增强结果的可视化对比图

### 需求 13: 推理优化

**用户故事:** 作为系统用户，我希望系统能够快速地处理低光图像，以便在实际应用中获得良好的用户体验。

#### 验收标准

1. THE LowLightEnhancementSystem SHALL 支持批量推理，一次处理多张低光图像
2. THE LowLightEnhancementSystem SHALL 支持混合精度推理（FP16），以加速计算
3. THE LowLightEnhancementSystem SHALL 缓存 DINOv2 的预训练权重，避免重复加载
4. WHERE 在 GPU 上运行时，THE LowLightEnhancementSystem SHALL 处理单张 512x512 图像的时间不超过 1 秒
5. THE LowLightEnhancementSystem SHALL 提供进度条或日志输出，显示批量处理的进度

### 需求 14: 模块化架构设计

**用户故事:** 作为系统开发者，我希望系统具有清晰的模块化设计，各组件职责明确，便于维护和扩展。

#### 验收标准

1. THE LowLightEnhancementSystem SHALL 将 DINOv2 特征提取封装为独立模块（DINOv2FeatureExtractor）
2. THE LowLightEnhancementSystem SHALL 将 VQ-GAN 码本学习封装为独立模块（VQGANCodebook），包括编码器、解码器和向量量化层
3. THE LowLightEnhancementSystem SHALL 将码本检索功能封装为独立模块（CodebookRetriever），支持余弦相似度计算和 Top-K 检索
4. THE LowLightEnhancementSystem SHALL 将 Cross-Attention 机制封装为可复用的模块（CrossAttentionBlock），可插入到 UNet 的不同层级
5. THE LowLightEnhancementSystem SHALL 扩展现有的 ConditionalUNet，添加 Cross-Attention 层，命名为 SemanticGuidedUNet
6. THE LowLightEnhancementSystem SHALL 保持与现有 IR-SDE 框架的兼容性，复用 IRSDE、BaseSDE 等模块
7. THE LowLightEnhancementSystem SHALL 定义清晰的配置接口，通过 YAML 配置文件控制所有超参数
8. THE LowLightEnhancementSystem SHALL 支持两阶段训练的独立脚本（train_codebook.py 和 train_diffusion.py）
