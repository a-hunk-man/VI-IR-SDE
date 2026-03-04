"""
日志系统
职责：
1. 设置日志记录器
2. 配置日志格式
3. 支持文件和终端输出
"""

import logging
import os
from .file_utils import get_timestamp


def setup_logger(
    logger_name='base',
    log_dir=None,
    phase='train',
    level=logging.INFO,
    screen=True,
    tofile=True
):
    """
    设置日志记录器
    
    Args:
        logger_name: 日志记录器名称
        log_dir: 日志文件保存目录
        phase: 阶段名称（'train' 或 'test'）
        level: 日志级别
        screen: 是否输出到终端
        tofile: 是否保存到文件
    
    Returns:
        logger: 配置好的日志记录器
    
    Example:
        >>> logger = setup_logger('base', 'experiments/exp1/logs', 'train')
        >>> logger.info('Training started')
    """
    # 创建或获取logger
    logger = logging.getLogger(logger_name)
    
    # 清除已有的handler（避免重复）
    logger.handlers.clear()
    
    # 设置日志级别
    logger.setLevel(level)
    
    # 设置日志格式
    formatter = logging.Formatter(
        '%(asctime)s.%(msecs)03d - %(levelname)s: %(message)s',
        datefmt='%y-%m-%d %H:%M:%S'
    )
    
    # 文件输出
    if tofile and log_dir:
        os.makedirs(log_dir, exist_ok=True)
        log_file = os.path.join(log_dir, f"{phase}_{get_timestamp()}.log")
        file_handler = logging.FileHandler(log_file, mode='w')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    # 终端输出
    if screen:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)
    
    return logger


def get_logger(name='base'):
    """
    获取已存在的logger
    
    Args:
        name: logger名称
    
    Returns:
        logger: 日志记录器
    """
    return logging.getLogger(name)