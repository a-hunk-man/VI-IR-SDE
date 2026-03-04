"""
基础数据集类
"""

import torch.utils.data as data


class BaseDataset(data.Dataset):
    """数据集基类"""
    
    def __init__(self, opt):
        """
        Args:
            opt: 配置字典
        """
        super().__init__()
        self.opt = opt
    
    def __getitem__(self, index):
        raise NotImplementedError
    
    def __len__(self):
        raise NotImplementedError