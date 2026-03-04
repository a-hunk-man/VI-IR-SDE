"""
网络工厂
"""

import logging
from models import networks as M

logger = logging.getLogger('base')


def define_G(opt):
    """
    创建生成器网络
    
    Args:
        opt: 配置字典，包含 network_G 或 network 配置
    
    Returns:
        netG: 网络实例
    
    Raises:
        ValueError: 如果网络类型不存在
    """

    
# # Generator
# def define_G(opt):
#     opt_net = opt["network_G"]
#     which_model = opt_net["which_model_G"]
#     setting = opt_net["setting"]
#     netG = getattr(M, which_model)(**setting)
#     return netG

    # 兼容不同的配置结构
    opt_net = opt.get('network_G', opt.get('network', {}))
    
    # 获取网络类型和配置
    which_model = opt_net.get('which_model_G', opt_net.get('type', 'UNet'))
    setting = opt_net.get('setting', {})
    
    logger.info(f"🔧 Creating network: {which_model}")
    
    # 动态创建网络
    try:
        if not hasattr(M, which_model):
            raise ValueError(
                f"Network '{which_model}' not found in models.modules. "
                f"Available: {[name for name in dir(M) if not name.startswith('_')]}"
            )
        
        netG = getattr(M, which_model)(**setting)
        
    except TypeError as e:
        logger.error(f"Failed to initialize {which_model}: {e}")
        logger.error(f"Check your network settings: {setting}")
        raise
    except Exception as e:
        logger.error(f"Error creating network: {e}")
        raise
    
    logger.info(f"✅ Network created successfully: {which_model}")
    
    return netG