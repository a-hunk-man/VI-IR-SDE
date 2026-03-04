"""
图像处理工具（完整版）
职责：
1. 图像读取和保存
2. 图像路径获取
3. Tensor与Numpy互转
4. 图像格式转换
"""

import os
import math
import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.utils import make_grid


# ==================== 图像路径操作 ====================

def get_image_paths(dataroot, extensions=None):
    """
    获取目录下所有图像路径
    
    Args:
        dataroot: 数据根目录
        extensions: 允许的扩展名列表
    
    Returns:
        paths: 排序后的图像路径列表
    
    Example:
        >>> paths = get_image_paths('data/images')
        >>> print(len(paths))
    """
    if extensions is None:
        extensions = ['.jpg', '.JPG', '.jpeg', '.JPEG', 
                     '.png', '.PNG', '.bmp', '.BMP']
    
    paths = []
    if not os.path.isdir(dataroot):
        return paths
    
    for root, dirs, files in os.walk(dataroot):
        for file in sorted(files):
            if any(file.endswith(ext) for ext in extensions):
                paths.append(os.path.join(root, file))
    
    return sorted(paths)


# ==================== 图像读取和保存 ====================

def read_img(img_path, mode='BGR'):
    """
    读取图像
    
    Args:
        img_path: 图像路径
        mode: 'BGR' 或 'RGB'
    
    Returns:
        img: numpy数组 (H, W, C), [0, 255], np.uint8
    
    Example:
        >>> img = read_img('image.jpg', mode='RGB')
    """
    img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
    
    if img is None:
        raise ValueError(f"Failed to read image: {img_path}")
    
    # 处理灰度图
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    
    # BGR转RGB
    if mode == 'RGB' and img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    return img


def save_img(img, img_path, mode='BGR'):
    """
    保存图像
    
    Args:
        img: numpy数组 (H, W, C), [0, 255], np.uint8
        img_path: 保存路径
        mode: 'BGR' 或 'RGB'
    
    Example:
        >>> save_img(img, 'output.png', mode='RGB')
    """
    os.makedirs(os.path.dirname(img_path), exist_ok=True)
    
    if mode == 'RGB' and img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    
    cv2.imwrite(img_path, img)


# ==================== Tensor和Numpy互转 ====================

def img2tensor(img, bgr2rgb=True, float32=True):
    """
    将numpy图像转换为tensor
    
    Args:
        img: (H, W, C), [0, 255], np.uint8
        bgr2rgb: 是否BGR转RGB
        float32: 是否转为float32并归一化
    
    Returns:
        tensor: (C, H, W), [0, 1] if float32 else [0, 255]
    
    Example:
        >>> img = cv2.imread('image.jpg')
        >>> tensor = img2tensor(img)
        >>> print(tensor.shape)  # torch.Size([3, H, W])
    """
    # BGR to RGB
    if bgr2rgb and img.ndim == 3 and img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # HWC to CHW
    if img.ndim == 3:
        img = np.transpose(img, (2, 0, 1))
    elif img.ndim == 2:
        img = np.expand_dims(img, axis=0)
    
    img = np.ascontiguousarray(img)
    tensor = torch.from_numpy(img)
    
    if float32:
        tensor = tensor.float() / 255.0
    
    return tensor


def tensor2img(tensor, rgb2bgr=True, out_type=np.uint8, min_max=(0, 1)):
    """
    将tensor转换为numpy图像
    
    Args:
        tensor: 4D(B,C,H,W), 3D(C,H,W), or 2D(H,W)
        rgb2bgr: 是否RGB转BGR
        out_type: 输出类型
        min_max: tensor的值范围
    
    Returns:
        img: (H, W, C) or (H, W), [0, 255], np.uint8
    
    Example:
        >>> tensor = torch.randn(3, 256, 256)
        >>> img = tensor2img(tensor)
        >>> print(img.shape)  # (256, 256, 3)
    """
    tensor = tensor.squeeze().float().cpu().clamp_(*min_max)
    tensor = (tensor - min_max[0]) / (min_max[1] - min_max[0])  # to [0,1]
    
    n_dim = tensor.dim()
    
    if n_dim == 4:
        # Batch: 制作网格
        n_img = len(tensor)
        img_np = make_grid(tensor, nrow=int(math.sqrt(n_img)), normalize=False).numpy()
        img_np = np.transpose(img_np, (1, 2, 0))  # CHW to HWC
        if rgb2bgr and img_np.shape[2] == 3:
            img_np = img_np[:, :, [2, 1, 0]]
    elif n_dim == 3:
        # 单张图像
        img_np = tensor.numpy()
        img_np = np.transpose(img_np, (1, 2, 0))  # CHW to HWC
        if rgb2bgr and img_np.shape[2] == 3:
            img_np = img_np[:, :, [2, 1, 0]]
    elif n_dim == 2:
        # 灰度图
        img_np = tensor.numpy()
    else:
        raise TypeError(
            f"Only support 4D, 3D and 2D tensor, but got {n_dim}D"
        )
    
    if out_type == np.uint8:
        img_np = (img_np * 255.0).round()
    
    return img_np.astype(out_type)


# ==================== 便捷函数 ====================

def save_img_tensor(tensor, img_path, rgb2bgr=True, min_max=(0, 1)):
    """
    直接保存tensor为图像
    
    Args:
        tensor: (C,H,W) or (B,C,H,W)
        img_path: 保存路径
        rgb2bgr: 是否RGB转BGR
        min_max: tensor范围
    
    Example:
        >>> tensor = torch.randn(3, 256, 256)
        >>> save_img_tensor(tensor, 'output.png')
    """
    img_np = tensor2img(tensor, rgb2bgr=rgb2bgr, min_max=min_max)
    save_img(img_np, img_path, mode='BGR')


def load_img_tensor(img_path, bgr2rgb=True):
    """
    加载图像为tensor
    
    Args:
        img_path: 图像路径
        bgr2rgb: 是否BGR转RGB
    
    Returns:
        tensor: (C, H, W), [0, 1]
    
    Example:
        >>> tensor = load_img_tensor('image.jpg')
        >>> print(tensor.shape)
    """
    img = read_img(img_path, mode='BGR')
    return img2tensor(img, bgr2rgb=bgr2rgb)


# ==================== 颜色空间转换 ====================

def rgb2ycbcr(img, only_y=True):
    """
    RGB转YCbCr（用于PSNR/SSIM计算）
    
    Args:
        img: RGB图像 (H, W, C), [0, 255]
        only_y: 是否只返回Y通道
    
    Returns:
        Y通道或YCbCr图像
    """
    img = img.astype(np.float32)
    if only_y:
        rlt = np.dot(img, [65.481, 128.553, 24.966]) / 255.0 + 16.0
    else:
        rlt = np.matmul(
            img, 
            [[65.481, -37.797, 112.0], 
             [128.553, -74.203, -93.786],
             [24.966, 112.0, -18.214]]
        ) / 255.0 + [16, 128, 128]
    return rlt


def bgr2ycbcr(img, only_y=True):
    """BGR转YCbCr"""
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return rgb2ycbcr(img_rgb, only_y=only_y)