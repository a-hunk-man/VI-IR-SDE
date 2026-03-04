"""
图像质量评估指标
职责：
1. PSNR计算
2. SSIM计算
3. 其他评估指标
"""

import math
import cv2
import numpy as np
import torch
import torch.nn.functional as F


def calculate_psnr(img1, img2, crop_border=0, input_order='HWC'):
    """
    计算PSNR
    
    Args:
        img1, img2: 图像 [0, 255]
        crop_border: 裁剪边界（像素）
        input_order: 'HWC' 或 'CHW'
    
    Returns:
        psnr: PSNR值
    
    Example:
        >>> img1 = cv2.imread('img1.png')
        >>> img2 = cv2.imread('img2.png')
        >>> psnr = calculate_psnr(img1, img2)
    """
    assert img1.shape == img2.shape, "Input images must have the same dimensions."
    
    if input_order == 'CHW':
        img1 = img1.transpose(1, 2, 0)
        img2 = img2.transpose(1, 2, 0)
    
    if crop_border > 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, ...]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, ...]
    
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    
    return 20 * math.log10(255.0 / math.sqrt(mse))


def _ssim(img1, img2):
    """SSIM核心计算"""
    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2
    
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())
    
    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img1 ** 2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2 ** 2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2
    
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    
    return ssim_map.mean()


def calculate_ssim(img1, img2, crop_border=0, input_order='HWC'):
    """
    计算SSIM（与MATLAB结果一致）
    
    Args:
        img1, img2: 图像 [0, 255]
        crop_border: 裁剪边界
        input_order: 'HWC' 或 'CHW'
    
    Returns:
        ssim: SSIM值
    
    Example:
        >>> img1 = cv2.imread('img1.png')
        >>> img2 = cv2.imread('img2.png')
        >>> ssim = calculate_ssim(img1, img2)
    """
    assert img1.shape == img2.shape, "Input images must have the same dimensions."
    
    if input_order == 'CHW':
        img1 = img1.transpose(1, 2, 0)
        img2 = img2.transpose(1, 2, 0)
    
    if crop_border > 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, ...]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, ...]
    
    if img1.ndim == 2:
        return _ssim(img1, img2)
    elif img1.ndim == 3:
        if img1.shape[2] == 3:
            ssims = []
            for i in range(3):
                ssims.append(_ssim(img1[..., i], img2[..., i]))
            return np.array(ssims).mean()
        elif img1.shape[2] == 1:
            return _ssim(np.squeeze(img1), np.squeeze(img2))
    else:
        raise ValueError("Wrong input image dimensions.")


def calculate_psnr_batch(preds, targets):
    """
    批量计算PSNR
    
    Args:
        preds: (B, C, H, W) tensor, [0, 1]
        targets: (B, C, H, W) tensor, [0, 1]
    
    Returns:
        psnr: 平均PSNR
    """
    preds = (preds * 255).cpu().numpy()
    targets = (targets * 255).cpu().numpy()
    
    psnrs = []
    for pred, target in zip(preds, targets):
        psnr = calculate_psnr(pred, target, input_order='CHW')
        psnrs.append(psnr)
    
    return np.mean(psnrs)


def calculate_ssim_batch(preds, targets):
    """
    批量计算SSIM
    
    Args:
        preds: (B, C, H, W) tensor, [0, 1]
        targets: (B, C, H, W) tensor, [0, 1]
    
    Returns:
        ssim: 平均SSIM
    """
    preds = (preds * 255).cpu().numpy()
    targets = (targets * 255).cpu().numpy()
    
    ssims = []
    for pred, target in zip(preds, targets):
        ssim = calculate_ssim(pred, target, input_order='CHW')
        ssims.append(ssim)
    
    return np.mean(ssims)