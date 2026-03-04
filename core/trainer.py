"""
训练器 - 修复进度条版
关键修复：
1. 使用 tqdm.write() 替代 logger.info()
2. 添加 leave=False 防止进度条堆积
3. 统一进度条配置
4. 添加可选的无tqdm模式
"""

import logging
import os
import time
import sys
import torch
from tqdm import tqdm

from utils.model_utils import (
    get_current_learning_rate,
    save_training_state,
    load_training_state
)

logger = logging.getLogger('base')


class Trainer:
    """训练器"""
    
    def __init__(self, model, sde, train_loader, val_loader, opt):
        """
        Args:
            model: IRSDEModel实例
            sde: IRSDE实例
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器（可选）
            opt: 配置字典
        """
        self.model = model
        self.sde = sde
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.opt = opt
        
        train_opt = opt['train']
        
        # ===== 训练状态 =====
        self.current_iter = 0
        self.current_epoch = 0
        self.total_iters = train_opt.get('niter', 700000)
        self.warmup_iter = train_opt.get('warmup_iter', -1)
        
        # ===== 优化器 =====
        self.optimizer = self._build_optimizer(train_opt)
        
        # ===== 学习率调度器 =====
        self.scheduler = self._build_scheduler(train_opt)
        
        # ===== 数据集信息 =====
        self.batch_size = opt['datasets']['train']['batch_size']
        self.total_batches = len(train_loader)
        
        # ===== 日志和保存频率 =====
        logger_opt = opt['logger']
        self.print_freq = logger_opt.get('print_freq', 100)
        self.save_freq = logger_opt.get('save_checkpoint_freq', 5000)
        self.val_freq = train_opt.get('val_freq', 5000)
        
        # ===== 新增：进度条配置 =====
        self.use_tqdm = train_opt.get('use_tqdm', True)  # 可以关闭tqdm
        self.tqdm_ncols = train_opt.get('tqdm_ncols', 120)  # 进度条宽度
        
        # ===== 路径 =====
        self.experiments_root = opt['path']['experiments_root']
        self.models_dir = opt['path']['models']
        self.training_state_dir = opt['path']['training_state']
        
        # ===== 统计信息 =====
        self.loss_recorder = []
        self.start_time = time.time()
        
        logger.info("=" * 80)
        logger.info("✅ Trainer initialized")
        logger.info(f"   Total iterations: {self.total_iters:,}")
        logger.info(f"   Batch size: {self.batch_size}")
        logger.info(f"   Batches per epoch: {self.total_batches}")
        logger.info(f"   Estimated epochs: {self.total_iters // self.total_batches}")
        logger.info(f"   Optimizer: {train_opt['optimizer']}")
        logger.info(f"   Learning rate: {train_opt['lr_G']}")
        logger.info(f"   Use tqdm: {self.use_tqdm}")
        logger.info("=" * 80)
    
    def _build_optimizer(self, train_opt):
        """构建优化器"""
        from optimizer.lion import Lion
        
        params = [p for p in self.model.netG.parameters() if p.requires_grad]
        
        opt_type = train_opt['optimizer']
        lr = train_opt['lr_G']
        wd = train_opt.get('weight_decay_G', 0)
        betas = (train_opt.get('beta1', 0.9), train_opt.get('beta2', 0.999))
        
        if opt_type == 'Adam':
            optimizer = torch.optim.Adam(params, lr=lr, weight_decay=wd, betas=betas)
        elif opt_type == 'AdamW':
            optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=wd, betas=betas)
        elif opt_type == 'Lion':
            optimizer = Lion(params, lr=lr, weight_decay=wd, betas=betas)
        else:
            logger.warning(f"Unknown optimizer {opt_type}, using AdamW")
            optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=wd, betas=betas)
        
        return optimizer
    
    def _build_scheduler(self, train_opt):
        """构建学习率调度器"""
        import optimizer.lr_scheduler as lr_scheduler
        
        lr_scheme = train_opt.get('lr_scheme', 'MultiStepLR')
        
        if lr_scheme == 'MultiStepLR':
            scheduler = lr_scheduler.MultiStepLR_Restart(
                self.optimizer,
                train_opt.get('lr_steps', [200000, 400000]),
                restarts=train_opt.get('restarts'),
                weights=train_opt.get('restart_weights'),
                gamma=train_opt.get('lr_gamma', 0.5),
                clear_state=train_opt.get('clear_state', False)
            )
        elif lr_scheme == 'CosineAnnealingLR':
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=train_opt.get('niter', self.total_iters),
                eta_min=train_opt.get('eta_min', 1e-7)
            )
        else:
            raise NotImplementedError(f"Scheduler {lr_scheme} not implemented")
        
        return scheduler
    
    def train(self):
        """主训练循环"""
        logger.info("=" * 80)
        logger.info("🚀 Starting training...")
        logger.info(f"   Start iteration: {self.current_iter}")
        logger.info(f"   Target iteration: {self.total_iters:,}")
        logger.info("=" * 80)
        
        # 设置SDE的模型
        self.sde.set_model(self.model.netG)
        
        # 训练循环
        while self.current_iter < self.total_iters:
            self.current_epoch += 1
            self._train_epoch()
            
            if self.current_iter >= self.total_iters:
                break
        
        # 训练完成
        total_time = time.time() - self.start_time
        logger.info("=" * 80)
        logger.info("✅ Training completed!")
        logger.info(f"   Final iteration: {self.current_iter:,}")
        logger.info(f"   Total epochs: {self.current_epoch}")
        logger.info(f"   Total time: {total_time / 3600:.2f} hours")
        logger.info("=" * 80)
        
        # 保存最终模型
        self.save_checkpoint('final')
    
    def _train_epoch(self):
        """训练一个epoch（修复版）"""
        self.model.netG.train()
        
        if self.use_tqdm:
            # ===== 使用tqdm进度条 =====
            epoch_desc = f"Epoch {self.current_epoch:03d}"
            
            # ✅ 关键修复：添加正确的参数
            pbar = tqdm(
                enumerate(self.train_loader),
                total=len(self.train_loader),
                desc=epoch_desc,
                ncols=self.tqdm_ncols,
                leave=False,              # ✅ 不留下进度条
                file=sys.stdout,           # ✅ 输出到标准输出
                position=0,                # ✅ 固定位置
                dynamic_ncols=False,       # ✅ 禁用动态宽度
                bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]'
            )
            
            for batch_idx, batch in pbar:
                # 训练一步
                loss_dict = self._train_step(batch)
                
                # ✅ 更新进度条
                lr = get_current_learning_rate(self.optimizer)
                postfix = {
                    'iter': f"{self.current_iter}/{self.total_iters}",
                    'loss': f"{loss_dict.get('total_loss', 0):.4f}",
                    'lr': f"{lr:.2e}"
                }
                pbar.set_postfix(postfix)
                
                # 检查是否完成
                if self.current_iter >= self.total_iters:
                    break
            
            # ✅ 关闭进度条
            pbar.close()
        
        else:
            # ===== 不使用tqdm（简单打印）=====
            for batch_idx, batch in enumerate(self.train_loader):
                loss_dict = self._train_step(batch)
                
                # 每N个batch打印一次
                if (batch_idx + 1) % 10 == 0:
                    progress = (batch_idx + 1) / len(self.train_loader) * 100
                    logger.info(
                        f"Epoch {self.current_epoch:03d} "
                        f"[{batch_idx+1}/{len(self.train_loader)}] "
                        f"({progress:.1f}%) | "
                        f"Iter: {self.current_iter}/{self.total_iters} | "
                        f"Loss: {loss_dict.get('total_loss', 0):.4f}"
                    )
                
                if self.current_iter >= self.total_iters:
                    break
    
    def _train_step(self, batch):
        """训练一步"""
        self.current_iter += 1
        
        # ===== 生成训练样本 =====
        timesteps, noisy_states = self.sde.generate_random_states(
            batch['gt'].to(self.model.device),
            batch['lq'].to(self.model.device)
        )
        
        # ===== 输入数据 =====
        self.model.feed_data(
            noisy_states,
            batch['lq'],
            batch['gt']
        )
        
        # ===== Warmup学习率 =====
        if self.warmup_iter > 0 and self.current_iter <= self.warmup_iter:
            self._warmup_learning_rate()
        
        # ===== 前向+反向+优化 =====
        self.model.optimize_parameters(self.optimizer, self.sde, timesteps, self.current_iter)
        
        # ===== 更新学习率 =====
        if self.warmup_iter < 0 or self.current_iter > self.warmup_iter:
            self.scheduler.step()
        
        # ===== 获取损失 =====
        loss_dict = self.model.get_current_losses()
        
        # ===== 记录损失 =====
        self.loss_recorder.append(loss_dict.get('total_loss', 0))
        
        # ===== 打印日志（修复版）=====
        if self.current_iter % self.print_freq == 0:
            self._print_log(loss_dict)
        
        # ===== 验证 =====
        if self.val_loader and self.current_iter % self.val_freq == 0:
            self.validate()
            self.model.netG.train()
        
        # ===== 保存检查点 =====
        if self.current_iter % self.save_freq == 0:
            self.save_checkpoint(self.current_iter)
        
        return loss_dict
    
    def _warmup_learning_rate(self):
        """Warmup学习率"""
        base_lr = self.opt['train']['lr_G']
        warmup_lr = base_lr * self.current_iter / self.warmup_iter
        
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = warmup_lr
    
    def _print_log(self, loss_dict):
        """
        打印训练日志（修复版）
        关键修复：使用 tqdm.write() 而不是 logger.info()
        """
        lr = get_current_learning_rate(self.optimizer)
        
        # 计算速度
        elapsed_time = time.time() - self.start_time
        iter_per_sec = self.current_iter / elapsed_time if elapsed_time > 0 else 0
        eta_seconds = (self.total_iters - self.current_iter) / iter_per_sec if iter_per_sec > 0 else 0
        eta_str = self._format_time(eta_seconds)
        
        # 构建日志消息
        log_msg = f"[{self.current_epoch:03d}] "
        log_msg += f"Iter: {self.current_iter:>7}/{self.total_iters} | "
        log_msg += f"LR: {lr:.2e} | "
        
        # 添加所有损失
        for k, v in loss_dict.items():
            log_msg += f"{k}: {v:.4f} | "
        
        log_msg += f"Speed: {iter_per_sec:.2f}it/s | "
        log_msg += f"ETA: {eta_str}"
        
        # ✅ 关键修复：使用 tqdm.write() 而不是 logger.info()
        if self.use_tqdm:
            tqdm.write(log_msg)  # ✅ 不会干扰进度条
        else:
            logger.info(log_msg)
    
    def _format_time(self, seconds):
        """格式化时间"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        return f"{hours:02d}h{minutes:02d}m"
    
    def validate(self):
        """验证（修复版）"""
        if not self.val_loader:
            return
        
        # ✅ 验证开始时的日志
        if self.use_tqdm:
            tqdm.write("=" * 80)
            tqdm.write(f"🔍 Validation at iteration {self.current_iter:,}")
        else:
            logger.info("=" * 80)
            logger.info(f"🔍 Validation at iteration {self.current_iter:,}")
        
        self.model.netG.eval()
        
        psnr_list = []
        ssim_list = []
        val_loss_list = []
        
        if self.use_tqdm:
            # ✅ 使用tqdm进度条
            pbar = tqdm(
                self.val_loader,
                desc="Validating",
                ncols=100,
                leave=False,              # ✅ 不留下进度条
                file=sys.stdout,
                position=0,
                bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}]'
            )
            iterator = pbar
        else:
            iterator = self.val_loader
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(iterator):
                # ===== 1. 准备数据 =====
                lq = batch['lq'].to(self.model.device)
                gt = batch['gt'].to(self.model.device)
                
                # ===== 2. 添加噪声 =====
                noisy = self.sde.noise_state(lq)
                
                # ===== 3. 输入数据 =====
                self.model.feed_data(noisy, lq, gt)
                
                # ===== 4. 测试 =====
                self.model.test(self.sde)
                
                # ===== 5. 获取结果 =====
                visuals = self.model.get_current_visuals(need_GT=True)
                
                # ===== 6. 计算指标 =====
                metrics = self._calculate_metrics(visuals)
                
                psnr_list.append(metrics['psnr'])
                ssim_list.append(metrics['ssim'])
                
                # 如果有验证损失
                losses = self.model.get_current_losses()
                if 'total_loss' in losses or 'loss' in losses:
                    val_loss_list.append(losses.get('total_loss', losses.get('loss', 0)))
                
                # 更新进度条
                if self.use_tqdm:
                    pbar.set_postfix({
                        'PSNR': f"{metrics['psnr']:.2f}",
                        'SSIM': f"{metrics['ssim']:.4f}"
                    })
        
        if self.use_tqdm:
            pbar.close()
        
        # ===== 7. 计算平均指标 =====
        avg_psnr = sum(psnr_list) / len(psnr_list) if psnr_list else 0
        avg_ssim = sum(ssim_list) / len(ssim_list) if ssim_list else 0
        avg_loss = sum(val_loss_list) / len(val_loss_list) if val_loss_list else 0
        
        # ===== 8. 打印结果（修复版）=====
        if self.use_tqdm:
            tqdm.write(f"📊 Validation Results:")
            tqdm.write(f"   PSNR: {avg_psnr:.2f} dB")
            tqdm.write(f"   SSIM: {avg_ssim:.4f}")
            if val_loss_list:
                tqdm.write(f"   Loss: {avg_loss:.4f}")
            tqdm.write("=" * 80)
        else:
            logger.info(f"📊 Validation Results:")
            logger.info(f"   PSNR: {avg_psnr:.2f} dB")
            logger.info(f"   SSIM: {avg_ssim:.4f}")
            if val_loss_list:
                logger.info(f"   Loss: {avg_loss:.4f}")
            logger.info("=" * 80)
        
        self.model.netG.train()
        
        return {'psnr': avg_psnr, 'ssim': avg_ssim, 'loss': avg_loss}
    
    def _calculate_metrics(self, visuals):
        """计算评估指标"""
        from utils.image_utils import tensor2img
        from utils.metrics import calculate_psnr, calculate_ssim
        
        output_tensor = visuals['Output']
        gt_tensor = visuals['GT']
        
        output_img = tensor2img(output_tensor, rgb2bgr=False)
        gt_img = tensor2img(gt_tensor, rgb2bgr=False)
        
        try:
            psnr = calculate_psnr(output_img, gt_img)
            ssim = calculate_ssim(output_img, gt_img)
        except Exception as e:
            logger.warning(f"Failed to calculate metrics: {e}")
            psnr = 0.0
            ssim = 0.0
        
        return {'psnr': psnr, 'ssim': ssim}
    
    def save_checkpoint(self, label):
        """保存检查点（修复版）"""
        msg = f"💾 Saving checkpoint: iter_{label}"
        
        # ✅ 使用 tqdm.write() 避免干扰进度条
        if self.use_tqdm:
            tqdm.write(msg)
        else:
            logger.info(msg)
        
        # 保存模型
        self.model.save(label)
        
        # 保存训练状态
        save_training_state(
            self.current_epoch,
            self.current_iter,
            [self.scheduler],
            [self.optimizer],
            self.training_state_dir
        )
    
    def resume_training(self, resume_path):
        """恢复训练"""
        logger.info(f"📂 Resuming training from {resume_path}")
        
        state = load_training_state(
            resume_path,
            [self.scheduler],
            [self.optimizer]
        )
        
        if state:
            self.current_epoch = state['epoch']
            self.current_iter = state['iter']
            logger.info(f"✅ Resumed from epoch {self.current_epoch}, iter {self.current_iter}")
        else:
            logger.warning("⚠️  Failed to load training state")