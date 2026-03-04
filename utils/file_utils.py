"""
文件和目录操作工具
职责：
1. 目录创建
2. 目录重命名
3. 路径检查
"""

import os
import logging
from datetime import datetime

logger = logging.getLogger('base')


def get_timestamp():
    """
    获取当前时间戳字符串
    
    Returns:
        str: 格式为 'YYMMDD-HHMMSS'
    
    Example:
        >>> get_timestamp()
        '241203-153042'
    """
    return datetime.now().strftime('%y%m%d-%H%M%S')


def mkdir(path):
    """
    创建单个目录（如果不存在）
    
    Args:
        path: 目录路径
    
    Example:
        >>> mkdir('experiments/exp1')
    """
    if not os.path.exists(path):
        os.makedirs(path)


def mkdirs(paths):
    """
    创建多个目录
    
    Args:
        paths: 目录路径（字符串或列表）
    
    Example:
        >>> mkdirs(['exp1/models', 'exp1/logs'])
        >>> mkdirs('exp1/results')
    """
    if isinstance(paths, str):
        mkdir(paths)
    else:
        for path in paths:
            mkdir(path)


def mkdir_and_rename(path):
    """
    创建目录，如果已存在则重命名旧目录
    
    Args:
        path: 目录路径
    
    Example:
        >>> mkdir_and_rename('experiments/exp1')
        # 如果已存在，会重命名为 'experiments/exp1_archived_241203-153042'
    """
    if os.path.exists(path):
        new_name = f"{path}_archived_{get_timestamp()}"
        print(f"Path already exists. Rename it to [{new_name}]")
        logger.info(f"Path already exists. Rename it to [{new_name}]")
        os.rename(path, new_name)
    os.makedirs(path)


def check_file_exists(filepath):
    """
    检查文件是否存在
    
    Args:
        filepath: 文件路径
    
    Returns:
        bool: 是否存在
    """
    return os.path.isfile(filepath)


def check_dir_exists(dirpath):
    """
    检查目录是否存在
    
    Args:
        dirpath: 目录路径
    
    Returns:
        bool: 是否存在
    """
    return os.path.isdir(dirpath)


def get_file_list(dir_path, extensions=None):
    """
    获取目录下所有指定扩展名的文件
    
    Args:
        dir_path: 目录路径
        extensions: 文件扩展名列表，如 ['.png', '.jpg']
                   如果为None，返回所有文件
    
    Returns:
        list: 文件路径列表
    
    Example:
        >>> files = get_file_list('data/images', ['.png', '.jpg'])
    """
    if not os.path.isdir(dir_path):
        return []
    
    file_list = []
    for root, dirs, files in os.walk(dir_path):
        for file in files:
            if extensions is None:
                file_list.append(os.path.join(root, file))
            else:
                if any(file.lower().endswith(ext) for ext in extensions):
                    file_list.append(os.path.join(root, file))
    
    return sorted(file_list)