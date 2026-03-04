"""
LOL低光照增强数据集
支持：
1. LQ-GT配对数据
2. 可选的深度图加载
3. 训练/验证数据增强
"""

import os
import random
import torch
import numpy as np

from .base_dataset import BaseDataset
from utils.image_utils import get_image_paths, read_img, img2tensor
from .transforms import get_train_transforms, get_val_transforms


class LOLDataset(BaseDataset):
    """
    LOL (Low-light) 数据集
    
    数据结构：
    dataroot_LQ/  # 低照度图像
        ├── img1.png
        └── img2.png
    dataroot_GT/  # 正常照度图像
        ├── img1.png
        └── img2.png
    dataroot_depth/  # [可选] 深度图
        ├── img1.png
        └── img2.png
    """
    
    def __init__(self, opt):
        super().__init__(opt)
        
        self.opt = opt
        self.phase = opt['phase']  # 'train', 'val', or 'test'
        
        # 加载图像路径
        self.lq_paths = get_image_paths(opt['dataroot_LQ'])
        self.gt_paths = get_image_paths(opt['dataroot_GT'])
        
        # 检查数据
        assert self.gt_paths, "Error: GT paths are empty."
        assert len(self.lq_paths) == len(self.gt_paths), \
            f"LQ and GT have different number of images: {len(self.lq_paths)} vs {len(self.gt_paths)}"
        
        # [可选] 深度图路径
        self.use_depth = 'dataroot_depth' in opt and opt['dataroot_depth']
        if self.use_depth:
            self.depth_paths = get_image_paths(opt['dataroot_depth'])
            assert len(self.depth_paths) == len(self.gt_paths), \
                f"Depth and GT have different number of images"
        
        # 获取数据增强
        if self.phase == 'train':
            self.transform = get_train_transforms(opt)
        else:
            self.transform = get_val_transforms(opt)
        
        print(f"✅ LOLDataset [{self.phase}]: {len(self.gt_paths)} image pairs loaded")
        if self.use_depth:
            print(f"   With depth maps: {len(self.depth_paths)}")
    
    def __getitem__(self, index):
        """
        Returns:
            dict: {
                'lq': (C, H, W) tensor, [0, 1]
                'gt': (C, H, W) tensor, [0, 1]
                'depth': (1, H, W) tensor, [0, 1] (可选)
                'lq_path': str
                'gt_path': str
            }
        """
        # 读取图像
        lq_path = self.lq_paths[index]
        gt_path = self.gt_paths[index]
        
        img_lq = read_img(lq_path, mode='BGR')
        img_gt = read_img(gt_path, mode='BGR')
        
        # [可选] 读取深度图
        if self.use_depth:
            depth_path = self.depth_paths[index]
            img_depth = read_img(depth_path, mode='BGR')
            # 转为灰度
            if img_depth.ndim == 3:
                img_depth = img_depth[:, :, 0:1]  # 只取一个通道
        
        # 数据增强（配对变换）
        if self.transform:
            if self.use_depth:
                img_lq, img_gt, img_depth = self.transform([img_lq, img_gt, img_depth])
            else:
                img_lq, img_gt = self.transform([img_lq, img_gt])
        
        # 转换为tensor
        img_lq = img2tensor(img_lq, bgr2rgb=True, float32=True)
        img_gt = img2tensor(img_gt, bgr2rgb=True, float32=True)
        
        result = {
            'lq': img_lq,
            'gt': img_gt,
            'lq_path': lq_path,
            'gt_path': gt_path
        }
        
        # 添加深度图
        if self.use_depth:
            img_depth = torch.from_numpy(
                np.ascontiguousarray(np.transpose(img_depth, (2, 0, 1)))
            ).float() / 255.0
            result['depth'] = img_depth
        
        return result
    
    def __len__(self):
        return len(self.gt_paths)