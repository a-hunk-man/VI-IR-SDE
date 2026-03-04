"""
模型抽象基类
职责：定义所有模型必须实现的接口
"""

from abc import ABC, abstractmethod


class BaseModel(ABC):
    """所有模型的抽象基类"""
    
    def __init__(self, opt):
        """
        Args:
            opt: 配置字典
        """
        self.opt = opt
        self.is_train = opt['is_train']
    
    @abstractmethod
    def feed_data(self, data):
        """
        输入数据到模型
        
        Args:
            data: 数据字典
        """
        pass
    
    @abstractmethod
    def optimize_parameters(self, *args, **kwargs):
        """
        优化参数（训练一步）
        """
        pass
    
    @abstractmethod
    def test(self, *args, **kwargs):
        """
        测试/推理
        """
        pass
    
    @abstractmethod
    def get_current_visuals(self):
        """
        获取当前可视化结果
        
        Returns:
            OrderedDict: 包含可视化图像的字典
        """
        pass
    
    @abstractmethod
    def get_current_losses(self):
        """
        获取当前损失
        
        Returns:
            OrderedDict: 包含损失值的字典
        """
        pass
    
    @abstractmethod
    def save(self, label):
        """
        保存模型
        
        Args:
            label: 保存标签（如迭代次数）
        """
        pass
    
    @abstractmethod
    def load(self):
        """
        加载预训练模型
        """
        pass
    
    @abstractmethod
    def print_network(self):
        """
        打印网络结构信息
        """
        pass