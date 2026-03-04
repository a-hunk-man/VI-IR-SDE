"""
数据增强
职责：
1. 随机裁剪
2. 随机翻转
3. 随机旋转
4. 配对增强（确保LQ和GT使用相同的变换）
"""

import random
import cv2
import numpy as np
import torch


class PairedRandomCrop:
    """配对随机裁剪"""
    
    def __init__(self, crop_size):
        """
        Args:
            crop_size: 裁剪大小（int或tuple）
        """
        if isinstance(crop_size, int):
            self.crop_h = crop_size
            self.crop_w = crop_size
        else:
            self.crop_h, self.crop_w = crop_size
    
    def __call__(self, imgs):
        """
        Args:
            imgs: 图像列表 [(H, W, C), ...]
        
        Returns:
            cropped_imgs: 裁剪后的图像列表
        """
        H, W = imgs[0].shape[:2]
        
        # 检查所有图像尺寸是否一致
        for img in imgs:
            assert img.shape[:2] == (H, W), "All images must have the same size"
        
        # 随机裁剪位置
        if H > self.crop_h:
            rnd_h = random.randint(0, H - self.crop_h)
        else:
            rnd_h = 0
        
        if W > self.crop_w:
            rnd_w = random.randint(0, W - self.crop_w)
        else:
            rnd_w = 0
        
        # 裁剪所有图像
        cropped_imgs = []
        for img in imgs:
            cropped = img[rnd_h:rnd_h + self.crop_h, rnd_w:rnd_w + self.crop_w, ...]
            cropped_imgs.append(cropped)
        
        return cropped_imgs


class PairedCenterCrop:
    """配对中心裁剪"""
    
    def __init__(self, crop_size):
        if isinstance(crop_size, int):
            self.crop_h = crop_size
            self.crop_w = crop_size
        else:
            self.crop_h, self.crop_w = crop_size
    
    def __call__(self, imgs):
        H, W = imgs[0].shape[:2]
        
        # 中心裁剪位置
        start_h = max(0, (H - self.crop_h) // 2)
        start_w = max(0, (W - self.crop_w) // 2)
        
        cropped_imgs = []
        for img in imgs:
            cropped = img[start_h:start_h + self.crop_h, start_w:start_w + self.crop_w, ...]
            cropped_imgs.append(cropped)
        
        return cropped_imgs


class PairedRandomFlip:
    """配对随机翻转"""
    
    def __init__(self, prob=0.5, direction='horizontal'):
        """
        Args:
            prob: 翻转概率
            direction: 'horizontal', 'vertical', 或 'both'
        """
        self.prob = prob
        self.direction = direction
    
    def __call__(self, imgs):
        """
        Args:
            imgs: 图像列表
        
        Returns:
            flipped_imgs: 翻转后的图像列表
        """
        # 水平翻转
        if self.direction in ['horizontal', 'both']:
            if random.random() < self.prob:
                imgs = [cv2.flip(img, 1) for img in imgs]
        
        # 垂直翻转
        if self.direction in ['vertical', 'both']:
            if random.random() < self.prob:
                imgs = [cv2.flip(img, 0) for img in imgs]
        
        return imgs


class PairedRandomRotation:
    """配对随机旋转"""
    
    def __init__(self, prob=0.5, angles=[0, 90, 180, 270]):
        """
        Args:
            prob: 旋转概率
            angles: 可选的旋转角度列表
        """
        self.prob = prob
        self.angles = angles
    
    def __call__(self, imgs):
        if random.random() < self.prob:
            angle = random.choice(self.angles)
            
            if angle == 0:
                return imgs
            elif angle == 90:
                return [cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE) for img in imgs]
            elif angle == 180:
                return [cv2.rotate(img, cv2.ROTATE_180) for img in imgs]
            elif angle == 270:
                return [cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE) for img in imgs]
            else:
                # 任意角度旋转
                rotated_imgs = []
                for img in imgs:
                    h, w = img.shape[:2]
                    center = (w // 2, h // 2)
                    M = cv2.getRotationMatrix2D(center, angle, 1.0)
                    rotated = cv2.warpAffine(img, M, (w, h))
                    rotated_imgs.append(rotated)
                return rotated_imgs
        
        return imgs


class Compose:
    """组合多个变换"""
    
    def __init__(self, transforms):
        """
        Args:
            transforms: 变换列表
        """
        self.transforms = transforms
    
    def __call__(self, imgs):
        for t in self.transforms:
            imgs = t(imgs)
        return imgs


def get_train_transforms(opt):
    """
    获取训练时的数据增强
    
    Args:
        opt: 配置字典
    
    Returns:
        transform: Compose对象
    """
    transforms = []
    
    # 随机裁剪
    if opt.get('GT_size') or opt.get('LR_size'):
        crop_size = opt.get('GT_size', opt.get('LR_size'))
        transforms.append(PairedRandomCrop(crop_size))
    
    # 随机翻转
    if opt.get('use_flip', False):
        transforms.append(PairedRandomFlip(prob=0.5, direction='horizontal'))
    
    # 随机旋转
    if opt.get('use_rot', False):
        transforms.append(PairedRandomRotation(prob=0.5))
    
    return Compose(transforms) if transforms else None


def get_val_transforms(opt):
    """
    获取验证时的数据增强（通常只有中心裁剪）
    
    Args:
        opt: 配置字典
    
    Returns:
        transform: Compose对象
    """
    transforms = []
    
    # 中心裁剪
    if opt.get('GT_size') or opt.get('LR_size'):
        crop_size = opt.get('GT_size', opt.get('LR_size'))
        transforms.append(PairedCenterCrop(crop_size))
    
    return Compose(transforms) if transforms else None