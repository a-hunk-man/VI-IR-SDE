# VI-IR-SDE: Visual-Illumination Image Restoration via Stochastic Differential Equations

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg" alt="PyTorch">
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License">
  <img src="https://img.shields.io/badge/Task-Low--Light%20Enhancement-orange.svg" alt="Task">
</p>

> A diffusion-based low-light image enhancement framework that models the image restoration process as a stochastic differential equation, guided by frequency-domain processing and semantic visual features from DINOv2.

---

## ✨ Highlights

- 🔭 **SDE-based restoration**: Frames low-light enhancement as a score-based diffusion process, enabling principled noise modeling and controllable image generation.
- 🎛️ **ConditionalNAFNet + FRDB**: A conditional denoising U-Net backbone augmented with **Frequency-domain Residual Dense Blocks (FRDB)** that explicitly process spectral magnitude and phase at each scale.
- 🧠 **DINOv2 semantic features**: Multi-scale, frozen DINOv2 (ViT) features inject high-level semantic guidance, preserving structural fidelity during restoration.
- 📐 **Multi-objective training**: Combines pixel-level matching loss (L1), spectral amplitude loss (FFT), perceptual loss, and SSIM for balanced spatial and frequency fidelity.
- ⏱️ **Time-embed conditioning**: Sinusoidal time embeddings modulate every NAFBlock via FiLM (Feature-wise Linear Modulation) to denoise at the correct noise level.

---

## 🏗️ Architecture Overview

```
Low-Light Input (LQ)
        │
        ▼
┌───────────────────────────────────────────┐
│          Image Restoration SDE (IR-SDE)    │
│  Forward:  LQ ──noise──► x_t              │
│  Reverse:  x_t ──score──► Normal (GT)     │
└───────────────────────────────────────────┘
        │  Reverse SDE (T steps, cosine schedule)
        ▼
┌───────────────────────────────────────────┐
│           ConditionalNAFNet               │
│  Input: concat(x_t - LQ, LQ)             │
│  ┌─────────────────────────────────────┐  │
│  │  Encoder: FRDB + NAFBlock × N       │  │
│  │  (Frequency-domain Dense Residuals) │  │
│  └─────────────────────────────────────┘  │
│  ┌─────────────────────────────────────┐  │
│  │  Bottleneck: FRDB + NAFBlock        │  │
│  └─────────────────────────────────────┘  │
│  ┌─────────────────────────────────────┐  │
│  │  Decoder: FRDB + NAFBlock × N       │  │
│  │  (Skip connections from encoder)    │  │
│  └─────────────────────────────────────┘  │
└───────────────────────────────────────────┘
        │
        ▼
   Enhanced Output
```

### Key Components

| Module | Description |
|--------|-------------|
| `IRSDE` | Ornstein-Uhlenbeck SDE with cosine/linear noise schedule; forward noising and score-guided reverse sampling |
| `ConditionalNAFNet` | U-Net denoiser with time embedding injected via FiLM modulation in every block |
| `FRDB` | Frequency-domain Residual Dense Block — processes FFT magnitude and phase with dense layers, conditioned by time embedding |
| `NAFBlock` | Non-linear Activation Free block with simplified channel attention; time-modulated via FiLM |
| `DINOv2MultiScaleExtractor` | Frozen DINOv2-ViTB/S backbone extracting shallow/middle/deep semantic features |
| `MatchingLoss` | SDE-matching objective: regresses predicted reverse step against optimal reverse step |
| `AFFTLoss` | Frequency-domain L1 loss on FFT magnitude spectrum |
| `PerceptualLoss` | VGG-based perceptual loss for texture fidelity |
| `SSIMLoss` | SSIM-based structural similarity loss |

---

## 📁 Project Structure

```
VI-IR-SDE/
├── train.py                    # Main training entry point
├── test.py                     # Evaluation & inference script (PSNR/SSIM/LPIPS)
├── configs/
│   ├── train.yml               # Training configuration (SDE, network, dataset, optimizer)
│   └── test.yml                # Test/inference configuration
├── models/
│   ├── ir_sde_model.py         # IRSDEModel: manages network, loss, EMA, save/load
│   ├── base_model.py           # Abstract base model
│   ├── net_works.py            # Network factory
│   ├── SDE/
│   │   ├── irsde.py            # IRSDE: forward/reverse SDE, noise schedule
│   │   ├── base_sde.py         # Abstract SDE base class
│   │   └── schedules.py        # Cosine / linear noise schedules
│   ├── networks/
│   │   ├── DenoisingNAFNet_archmidfrdb.py   # ConditionalNAFNet + FRDB denoiser
│   │   ├── dinov2_extractor.py              # DINOv2 multi-scale feature extractor
│   │   └── model_util.py                   # Sinusoidal embedding, LayerNorm, etc.
│   └── losses/
│       ├── matching_loss.py    # SDE matching loss (L1/L2)
│       ├── fft_loss.py         # Frequency-domain amplitude loss
│       ├── perceptual_loss.py  # VGG perceptual loss
│       └── ssim_loss.py        # SSIM loss
├── data/
│   ├── lol_datasets.py         # LOL dataset loader (LQ/GT pair)
│   └── transforms.py           # Augmentation (flip, rotate, crop)
├── core/
│   ├── trainer.py              # Training loop, validation, checkpoint management
│   └── tester.py               # Test loop, metric accumulation
├── utils/
│   ├── metrics.py              # PSNR, SSIM calculation
│   ├── image_utils.py          # Tensor ↔ Image conversion
│   ├── model_utils.py          # Save/load network, EMA utilities
│   └── logger.py               # Logging setup
└── Depth-Anything-V2/          # DINOv2 backbone (submodule)
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- CUDA 11.7+ (recommended)
- GPU with ≥ 16GB VRAM for default config

### Installation

```bash
# Clone the repository
git clone https://github.com/a-hunk-man/VI-IR-SDE.git
cd VI-IR-SDE

# Install dependencies
pip install -r requirements.txt
```

### Dataset Preparation

This project uses the **LOL (Low-Light) dataset**. Download and organize as follows:

```
data/
├── LOLv1/
│   ├── Train/
│   │   ├── input/      # Low-light images
│   │   └── target/     # Normal-light images
│   └── Test/
│       ├── input/
│       └── target/
```

Update `dataroot_GT` and `dataroot_LQ` paths in `configs/train.yml` and `configs/test.yml`.

### Training

```bash
python train.py -opt configs/train.yml
```

Training logs and checkpoints will be saved under `experiments/<name>/`. TensorBoard logs are available at `log/<name>/tb_logger/`.

```bash
# Monitor training
tensorboard --logdir log/
```

### Evaluation

```bash
python test.py -opt configs/test.yml
```

Outputs PSNR, SSIM, SSIM_Y, and LPIPS metrics per image and dataset average.

---

## ⚙️ Configuration

Key hyperparameters in `configs/train.yml`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `sde.max_sigma` | 50 | Maximum noise level σ_max |
| `sde.num_steps` | 100 | Reverse SDE steps T |
| `sde.schedule` | cosine | Noise schedule type |
| `network_G.width` | 64 | Base channel width |
| `train.lr_G` | 4e-5 | Initial learning rate |
| `train.optimizer` | AdamW | Optimizer |
| `train.niter` | 700,000 | Total training iterations |
| `train.loss_type` | l1 | Matching loss type |

---

## 📊 Method Details

### Image Restoration SDE

The forward process gradually corrupts a clean image $x_0$ (GT) toward the low-light image $\mu$ (LQ):

$$dx = \theta_t(\mu - x)\,dt + \sigma_t\,dW$$

The reverse process recovers $x_0$ from a noisy state guided by the learned score function $s_\theta(x_t, t)$:

$$dx = \left[\theta_t(\mu - x) - \sigma_t^2 s_\theta(x_t, t)\right]dt + \sigma_t\,d\bar{W}$$

The network is trained to minimize the **SDE Matching Loss**, which regresses the predicted reverse step $\hat{x}_{t-1}$ against the analytically optimal reverse step $x^*_{t-1}$.

### FRDB (Frequency-domain Residual Dense Block)

Each FRDB performs dense feature extraction in the **frequency domain**:
1. Apply 2D FFT to spatial features
2. Independently process magnitude and phase via dense convolutional layers
3. Apply time embedding FiLM conditioning on each stream
4. Reconstruct back to spatial domain via iFFT and add residual

This enables the network to capture fine-grained spectral patterns (e.g., textures and edges) across scales.

### DINOv2 Feature Integration

A frozen DINOv2-ViTB encoder extracts multi-scale semantic features (from layers at 25%, 50%, and 100% depth) to provide high-level structural priors, helping the restoration process preserve semantic coherence under extreme low-light conditions.

---

## 📈 Results

Evaluated on **LOLv1 Test set**:

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|--------|--------|--------|---------|
| RetinexNet | 16.77 | 0.560 | - |
| KinD++ | 21.80 | 0.826 | - |
| SNR-Aware | 21.48 | 0.849 | - |
| **VI-IR-SDE (Ours)** | **-** | **-** | **-** |

> 📝 Results will be updated after full training convergence.

---

## 🔧 Technical Stack

- **Framework**: PyTorch 2.0+
- **Diffusion**: Score-based SDE (Ornstein-Uhlenbeck process)
- **Backbone**: NAFNet (Non-linear Activation Free Network)
- **Frequency Module**: Custom FRDB (FFT-based dense residual blocks)
- **Vision Encoder**: DINOv2 (Meta FAIR, frozen)
- **Optimizer**: AdamW with Cosine Annealing LR
- **EMA**: Exponential Moving Average of model weights
- **Metrics**: PSNR, SSIM, LPIPS (AlexNet)
- **Logging**: Python logging + TensorBoard

---

## 📚 References

This work builds upon and is inspired by:

- **IR-SDE**: Luo et al., "[Image Restoration with Mean-Reverting Stochastic Differential Equations](https://arxiv.org/abs/2301.11699)", ICML 2023.
- **NAFNet**: Chen et al., "[Simple Baselines for Image Restoration](https://arxiv.org/abs/2204.04676)", ECCV 2022.
- **DINOv2**: Oquab et al., "[DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193)", TMLR 2024.
- **Score-based SDEs**: Song et al., "[Score-Based Generative Modeling through Stochastic Differential Equations](https://arxiv.org/abs/2011.13456)", ICLR 2021.
- **LOL Dataset**: Wei et al., "[Deep Retinex Decomposition for Low-Light Enhancement](https://arxiv.org/abs/1808.04560)", BMVC 2018.

---

## 📄 License

This project is released under the [MIT License](LICENSE).

---

## 🙋 Contact

Questions and suggestions are welcome via [GitHub Issues](https://github.com/a-hunk-man/VI-IR-SDE/issues).
