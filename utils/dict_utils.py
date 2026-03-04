"""
字典工具函数
职责：
1. NoneDict - 容错字典
2. dict_to_str - 格式化打印
3. dict_to_nonedict - 递归转换
"""


class NoneDict(dict):
    """
    容错字典：访问不存在的键返回None
    
    Example:
        >>> d = NoneDict({'a': 1})
        >>> print(d['b'])  # None (不报错)
    """
    def __missing__(self, key):
        return None


def dict_to_nonedict(opt):
    """
    递归转换为NoneDict
    
    Args:
        opt: dict/list/other
    
    Returns:
        转换后的对象
    """
    if isinstance(opt, dict):
        new_opt = {}
        for key, sub_opt in opt.items():
            new_opt[key] = dict_to_nonedict(sub_opt)
        return NoneDict(**new_opt)
    elif isinstance(opt, list):
        return [dict_to_nonedict(sub_opt) for sub_opt in opt]
    else:
        return opt


def dict_to_str(opt, indent_level=1):
    """
    字典转字符串（用于日志）
    
    Args:
        opt: 字典
        indent_level: 缩进级别
    
    Returns:
        格式化字符串
    """
    msg = ""
    for key, value in opt.items():
        if isinstance(value, dict):
            msg += " " * (indent_level * 2) + f"{key}:[\n"
            msg += dict_to_str(value, indent_level + 1)
            msg += " " * (indent_level * 2) + "]\n"
        else:
            msg += " " * (indent_level * 2) + f"{key}: {value}\n"
    return msg


# 兼容旧版本
dict2str = dict_to_str