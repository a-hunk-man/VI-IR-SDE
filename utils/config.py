"""
配置解析器
职责：
1. 解析YAML配置文件
2. 处理所有路径（自动推断、规范化、创建目录）
3. 设置GPU环境变量
4. 提供统一的配置接口
"""

import os
import os.path as osp
import yaml
from .dict_utils import dict_to_nonedict

try:
    from utils import OrderedYaml
    Loader, Dumper = OrderedYaml()
except ImportError:
    Loader = yaml.SafeLoader
    Dumper = yaml.SafeDumper


def parse(opt_path, is_train=True):
    """
    解析配置文件（主入口函数）
    
    Args:
        opt_path: 配置文件路径
        is_train: 是否训练模式
    
    Returns:
        opt: 配置字典（NoneDict格式，访问不存在的键返回None）
    
    Example:
        >>> opt = parse('configs/train.yml', is_train=True)
        >>> print(opt['name'])
        >>> print(opt['nonexistent_key'])  # None，不报错
    """
    # ===== 1. 加载YAML配置 =====
    with open(opt_path, mode='r') as f:
        opt = yaml.load(f, Loader=Loader)
    
    opt['is_train'] = is_train
    
    # ===== 2. 设置GPU环境变量 =====
    _setup_gpu(opt)
    
    # ===== 3. 推断项目根路径 =====
    _setup_root_path(opt, opt_path)
    
    # ===== 4. 规范化所有路径 =====
    _normalize_paths(opt)
    
    # ===== 5. 规范化数据集路径 =====
    _normalize_dataset_paths(opt)
    
    # ===== 6. 创建实验目录结构 =====
    _setup_experiment_dirs(opt, is_train)
    
    # ===== 7. 转换为NoneDict（容错） =====
    opt = dict_to_nonedict(opt)
    
    return opt


def _setup_gpu(opt):
    """设置GPU环境变量"""
    gpu_ids = opt.get('gpu_ids', [])
    if gpu_ids:
        gpu_list = ','.join(str(x) for x in gpu_ids)
        os.environ['CUDA_VISIBLE_DEVICES'] = gpu_list
        print(f"🔧 export CUDA_VISIBLE_DEVICES={gpu_list}")
    else:
        print("⚠️  No GPU specified, using CPU or default GPU")


def _setup_root_path(opt, opt_path):
    """
    自动推断项目根路径
    
    假设目录结构：
    project_root/
    ├── configs/
    │   └── train.yml      <- opt_path
    ├── utils/
    │   └── config.py      <- 当前文件
    └── ...
    """
    # 当前文件路径：project_root/utils/config.py
    current_file = osp.abspath(__file__)
    
    # 项目根路径 = utils的上一级
    root = osp.dirname(osp.dirname(current_file))
    opt['path']['root'] = root
    
    # 获取配置文件所在目录名（用于组织实验）
    # 如 configs/depth/train.yml -> config_dir = 'depth'
    config_dir = osp.basename(osp.dirname(opt_path))
    opt['path']['config_dir'] = config_dir


def _normalize_paths(opt):
    """扩展路径中的 '~' 为用户主目录"""
    for key, path in opt['path'].items():
        # 跳过非路径的键
        if key in ['strict_load', 'root', 'config_dir']:
            continue
        if path:
            opt['path'][key] = osp.expanduser(path)


def _normalize_dataset_paths(opt):
    """规范化数据集路径"""
    if 'datasets' not in opt:
        return
    
    for phase, dataset in opt['datasets'].items():
        # 设置阶段标识（支持 'train_LOL' -> 'train'）
        dataset['phase'] = phase.split('_')[0]
        
        # 扩展数据集路径
        for key in ['dataroot_GT', 'dataroot_LQ', 'dataroot_depth']:
            if key in dataset and dataset[key]:
                dataset[key] = osp.expanduser(dataset[key])


def _setup_experiment_dirs(opt, is_train):
    """
    根据训练/测试模式创建实验目录
    
    训练模式目录结构：
    experiments/
    └── {config_dir}/
        └── {exp_name}/
            ├── models/          # 模型权重
            ├── training_state/  # 训练状态
            ├── logs/            # 日志文件
            └── val_images/      # 验证图像
    
    测试模式目录结构：
    results/
    └── {config_dir}/
        └── {exp_name}/
            ├── images/          # 测试结果图像
            └── logs/            # 日志文件
    """
    root = opt['path']['root']
    config_dir = opt['path']['config_dir']
    exp_name = opt['name']
    
    if is_train:
        # ===== 训练模式 =====
        exp_root = osp.join(root, 'experiments', config_dir, exp_name)
        opt['path']['experiments_root'] = exp_root
        opt['path']['models'] = osp.join(exp_root, 'models')
        opt['path']['training_state'] = osp.join(exp_root, 'training_state')
        opt['path']['log'] = osp.join(exp_root, 'logs')
        opt['path']['val_images'] = osp.join(exp_root, 'val_images')
        
        # 创建所有目录
        for key in ['models', 'training_state', 'log', 'val_images']:
            os.makedirs(opt['path'][key], exist_ok=True)
        
        # 调试模式特殊设置
        if 'debug' in exp_name.lower():
            opt['train']['val_freq'] = opt['train'].get('val_freq', 8)
            opt['logger']['print_freq'] = 1
            opt['logger']['save_checkpoint_freq'] = 8
            print("🐛 Debug mode enabled: 更高频率的日志和保存")
    
    else:
        # ===== 测试模式 =====
        results_root = osp.join(root, 'results', config_dir, exp_name)
        opt['path']['results_root'] = results_root
        opt['path']['log'] = osp.join(results_root, 'logs')
        opt['path']['images'] = osp.join(results_root, 'images')
        
        # 创建目录
        os.makedirs(results_root, exist_ok=True)
        os.makedirs(opt['path']['log'], exist_ok=True)
        os.makedirs(opt['path']['images'], exist_ok=True)