import argparse
import logging
import math
import os
import random
import sys
import copy                                                                                                                                           
import cv2
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
# from IPython import embed
import options as option
from models import create_model
sys.path.insert(0, "../../")
import utils as util
from data import create_dataloader, create_dataset                                                                           
# from data.util import bgr2ycbcr


def main():
    '''
    设置超参数
    '''
    parser = argparse.ArgumentParser()
    parser.add_argument("-opt", type=str, help="Path to option YMAL file.")
    args = parser.parse_args()
    opt = option.parse(args.opt, is_train=True)

    
    opt = option.dict_to_nonedict(opt)
    seed = opt["train"]["manual_seed"]
    torch.backends.cudnn.benchmark = True
  
    util.mkdir_and_rename(
        opt["path"]["experiments_root"]
    )  # rename experiment folder if exists
    util.mkdirs(
        (
            path
            for key, path in opt["path"].items()
            if not key == "experiments_root"
            and "pretrain_model" not in key
            and "resume" not in key
        )
    )
    os.system("rm ./log")
    os.symlink(os.path.join(opt["path"]["experiments_root"], ".."), "./log")

    # config loggers. Before it, the log will not work
    util.setup_logger("base",opt["path"]["log"],"train_" + opt["name"],level=logging.INFO,screen=False,tofile=True,)
    util.setup_logger( "val",opt["path"]["log"],"val_" + opt["name"],level=logging.INFO,screen=False,tofile=True,)
    logger = logging.getLogger("base")
    logger.info(option.dict2str(opt))
    # tensorboard logger
    if opt["use_tb_logger"] and "debug" not in opt["name"]:
        version = float(torch.__version__[0:3])
        from torch.utils.tensorboard import SummaryWriter   # PyTorch version>=1.1
        tb_logger = SummaryWriter(log_dir="log/{}/tb_logger/".format(opt["name"]))


    #### create train and val dataloader
    dataset_ratio = 200  # enlarge the size of each epoch
    for phase, dataset_opt in opt["datasets"].items():
        if phase == "train":
            train_set = create_dataset(dataset_opt)
            train_size = int(math.ceil(len(train_set) / dataset_opt["batch_size"]))
            total_iters = int(opt["train"]["niter"])
            total_epochs = int(math.ceil(total_iters / train_size))
                                             
            train_sampler = None
            train_loader = create_dataloader(train_set, dataset_opt, opt, train_sampler)

            
            logger.info(
                "Number of train images: {:,d}, iters: {:,d}".format(
                    len(train_set), train_size
                )
            )
            logger.info(
                "Total epochs needed: {:d} for iters {:,d}".format(
                    total_epochs, total_iters
                )
            )
        elif phase == "val":
            val_set = create_dataset(dataset_opt)
            val_loader = create_dataloader(val_set, dataset_opt, opt, None)
            logger.info(
                "Number of val images in [{:s}]: {:d}".format(
                    dataset_opt["name"], len(val_set)
                )
            )
        else:
            raise NotImplementedError("Phase [{:s}] is not recognized.".format(phase))
    assert train_loader is not None
    assert val_loader is not None

    #### create model
    model = create_model(opt) 
    device = model.device

    current_step = 0
    start_epoch = 0

    sde = util.IRSDE(max_sigma=opt["sde"]["max_sigma"], T=opt["sde"]["T"], schedule=opt["sde"]["schedule"], eps=opt["sde"]["eps"], device=device)
    sde.set_model(model.model)

    scale = opt['degradation']['scale']

    #### training
    logger.info(
        "Start training from epoch: {:d}, iter: {:d}".format(start_epoch, current_step)
    )

    best_psnr = 0.0
    best_ssim = 0.0
    best_iter = 0
    error = mp.Value('b', False)

    for epoch in range(start_epoch, total_epochs + 1):
        for label, train_data in enumerate(train_loader):
            current_step += 1

            if current_step > total_iters:
                break

            LQ, GT = train_data["LQ"], train_data["GT"]
        
            timesteps, states = sde.generate_random_states(x0=GT, mu=LQ)

            model.feed_data(states, LQ, GT) # xt, mu, x0
            model.optimize_parameters(current_step, timesteps, sde)
            model.update_learning_rate(
                current_step, warmup_iter=opt["train"]["warmup_iter"]
            )

            if current_step % opt["logger"]["print_freq"] == 0:
                logs = model.get_current_log()
                message = "<epoch:{:3d}, iter:{:8,d}, lr:{:.3e}> ".format(
                    epoch, current_step, model.get_current_learning_rate()
                )
                for k, v in logs.items():
                    message += "{:s}: {:.4e} ".format(k, v)
                    # tensorboard logger
                    if opt["use_tb_logger"] and "debug" not in opt["name"]:
                        tb_logger.add_scalar(k, v, current_step)
                logger.info(message)

            # validation, to produce ker_map_list(fake)
            if current_step % opt["train"]["val_freq"] == 0 :
                avg_psnr = 0.0
                avg_ssim = 0.0
                idx = 0
                for _, val_data in enumerate(val_loader):

                    LQ, GT = val_data["LQ"], val_data["GT"]
                    noisy_state = sde.noise_state(LQ)

                    # valid Predictor
                    model.feed_data(noisy_state, LQ, GT)
                    model.test(sde)
                    visuals = model.get_current_visuals()

                    output = util.tensor2img(visuals["Output"].squeeze())  # uint8
                    gt_img = util.tensor2img(visuals["GT"].squeeze())  # uint8

                    # calculate PSNR
                    avg_psnr += util.calculate_psnr(output, gt_img)
                    avg_ssim += util.calculate_ssim(output, gt_img)
                    idx += 1

                avg_psnr = avg_psnr / idx
                avg_ssim = avg_ssim / idx
                
                if avg_psnr > best_psnr:
                    best_psnr = avg_psnr
                    best_iter = current_step
                if avg_ssim > best_ssim:
                    best_ssim = avg_ssim


                # log
                logger.info("# Validation # PSNR: {:.6f}, Best PSNR: {:.6f}, SSIM: {:.6f}, Best SSIM: {:.6f}| PSNRIter: {}".format(avg_psnr, best_psnr, avg_ssim, best_ssim, best_iter))
                logger_val = logging.getLogger("val")  # validation logger
                logger_val.info(
                    "<epoch:{:3d}, iter:{:8,d}, psnr: {:.6f}".format(
                        epoch, current_step, avg_psnr
                    )
                )
                print("<epoch:{:3d}, iter:{:8,d}, psnr: {:.6f}, ssim: {:.6f}".format(
                        epoch, current_step, avg_psnr, avg_ssim
                    ))
                # tensorboard logger
                if opt["use_tb_logger"] and "debug" not in opt["name"]:
                    tb_logger.add_scalar("psnr", avg_psnr, current_step)

            if error.value:
                sys.exit(0)
                                                                                  
            if current_step  == best_iter :
                logger.info("Saving models and training states.")
                model.save(current_step)
                model.save_training_state(epoch, current_step)
                     
    logger.info("Saving the final model.")
    model.save("latest")
    logger.info("End of Predictor and Corrector training.")
    tb_logger.close()


if __name__ == "__main__":
    main()
