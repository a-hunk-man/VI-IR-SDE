"""
测试器
职责：
1. 管理测试流程
2. 保存测试结果
3. 计算评估指标
"""

import logging
import os
import torch
from tqdm import tqdm
from collections import OrderedDict

from utils.image_utils import tensor2img, save_img
from utils.metrics import calculate_psnr, calculate_ssim

logger = logging.getLogger('base')


class Tester:
    """测试器"""
    
    def __init__(self, model, sde, test_loader, opt):
        """
        Args:
            model: IRSDEModel实例
            sde: IRSDE实例
            test_loader: 测试数据加载器
            opt: 配置字典
        """
        self.model = model
        self.sde = sde
        self.test_loader = test_loader
        self.opt = opt
        
        # 设置SDE的模型
        self.sde.set_model(self.model.netG)
        
        # 结果保存路径
        self.results_root = opt['path']['results_root']
        self.save_images = opt.get('save_images', True)
        
        # 创建保存目录
        if self.save_images:
            self.save_dir = os.path.join(self.results_root, 'images')
            os.makedirs(self.save_dir, exist_ok=True)
        
        logger.info("✅ Tester initialized")
        logger.info(f"   Results dir: {self.results_root}")
    
    def test(self):
        """主测试流程"""
        logger.info("=" * 80)
        logger.info("🧪 Starting testing...")
        logger.info("=" * 80)
        
        self.model.netG.eval()
        
        # 存储所有指标
        metrics_dict = OrderedDict()
        metrics_dict['psnr'] = []
        metrics_dict['ssim'] = []
        
        with torch.no_grad():
            for idx, batch in enumerate(tqdm(self.test_loader, desc="Testing", ncols=100)):
                # 获取图像名称
                lq_path = batch['lq_path'][0]
                img_name = os.path.splitext(os.path.basename(lq_path))[0]
                
                # 添加噪声
                noisy = self.sde.noise_state(batch['lq'].to(self.model.device))
                
                # 输入数据
                self.model.feed_data(noisy, batch['lq'], batch.get('gt'))
                
                # 测试
                self.model.test(self.sde, save_states=False)
                
                # 获取结果
                visuals = self.model.get_current_visuals(need_GT='gt' in batch)
                
                # 保存图像
                if self.save_images:
                    self._save_visuals(visuals, img_name)
                
                # 计算指标（如果有GT）
                if 'gt' in batch:
                    psnr, ssim = self._calculate_metrics(visuals)
                    metrics_dict['psnr'].append(psnr)
                    metrics_dict['ssim'].append(ssim)
                    
                    logger.info(
                        f"Image: {img_name:25s} | "
                        f"PSNR: {psnr:6.2f} dB | "
                        f"SSIM: {ssim:.4f}"
                    )
        
        # 计算平均指标
        if metrics_dict['psnr']:
            self._log_average_metrics(metrics_dict)
        
        # 保存指标到文件
        self._save_metrics(metrics_dict)
        
        logger.info("=" * 80)
        logger.info("✅ Testing finished!")
        logger.info("=" * 80)
    
    def _save_visuals(self, visuals, img_name):
        """保存可视化结果"""
        for key, tensor in visuals.items():
            if key.endswith('_path'):
                continue
            
            # 转换为图像
            img = tensor2img(tensor, rgb2bgr=True)
            
            # 保存路径
            save_path = os.path.join(self.save_dir, f"{img_name}_{key}.png")
            
            # 保存
            save_img(img, save_path)
    
    def _calculate_metrics(self, visuals):
        """计算评估指标"""
        output_tensor = visuals['Output']
        gt_tensor = visuals['GT']
        
        # 转换为numpy
        output_img = tensor2img(output_tensor, rgb2bgr=False)
        gt_img = tensor2img(gt_tensor, rgb2bgr=False)
        
        # 计算PSNR和SSIM
        psnr = calculate_psnr(output_img, gt_img)
        ssim = calculate_ssim(output_img, gt_img)
        
        return psnr, ssim
    
    def _log_average_metrics(self, metrics_dict):
        """记录平均指标"""
        import numpy as np
        
        avg_psnr = np.mean(metrics_dict['psnr'])
        avg_ssim = np.mean(metrics_dict['ssim'])
        
        logger.info("=" * 80)
        logger.info("📊 Average Metrics:")
        logger.info(f"   PSNR: {avg_psnr:.2f} dB")
        logger.info(f"   SSIM: {avg_ssim:.4f}")
        logger.info("=" * 80)
    
    def _save_metrics(self, metrics_dict):
        """保存指标到文件"""
        import numpy as np
        import json
        
        if not metrics_dict['psnr']:
            return
        
        # 计算统计信息
        results = {
            'psnr': {
                'mean': float(np.mean(metrics_dict['psnr'])),
                'std': float(np.std(metrics_dict['psnr'])),
                'values': [float(x) for x in metrics_dict['psnr']]
            },
            'ssim': {
                'mean': float(np.mean(metrics_dict['ssim'])),
                'std': float(np.std(metrics_dict['ssim'])),
                'values': [float(x) for x in metrics_dict['ssim']]
            }
        }
        
        # 保存为JSON
        json_path = os.path.join(self.results_root, 'metrics.json')
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=4)
        
        logger.info(f"💾 Metrics saved to {json_path}")