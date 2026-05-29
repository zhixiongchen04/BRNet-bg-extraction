import os
import csv
import random
import logging
import time
import numpy as np
import torch
import skimage.io as skio

from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from src.utils.dataset import gen_train_dataloader, random_transform
from src.utils.util import parse_arguments
from model.SUPPORT import SUPPORT

device = 'cuda:0'


def format_lr_dir_name(lr):
    lr_str = f"{lr:.0e}"
    lr_str = lr_str.replace("e-0", "e-").replace("e+0", "e+")
    return f"lr_{lr_str}"


def initialize_batch_loss_log(csv_path):
    if os.path.exists(csv_path) and os.path.getsize(csv_path) > 0:
        return

    with open(csv_path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "timestamp",
                "epoch",
                "total_epochs",
                "batch",
                "total_batches",
                "global_step",
                "loss",
                "loss_l1",
                "loss_l2",
            ]
        )


def append_batch_loss(csv_path, ts, epoch, total_epochs, batch_idx, total_batches, global_step, loss, loss_l1, loss_l2):
    with open(csv_path, "a", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                ts,
                epoch,
                total_epochs,
                batch_idx,
                total_batches,
                global_step,
                loss,
                loss_l1,
                loss_l2,
            ]
        )


def train(train_dataloader, model, optimizer, scaler, rng, writer, epoch, opt, batch_loss_csv_path):
    """
    Train a model for a single epoch

    Arguments:
        train_dataloader: (Pytorch DataLoader)
        model: (Pytorch nn.Module)
        optimizer: (Pytorch optimzer)
        rng: numpy random number generator
        writer: (Tensorboard writer)
        epoch: epoch of training (int)
        opt: argparse dictionary

    Returns:
        loss_list: list of total loss of each batch ([float])
        loss_list_l1: list of L1 loss of each batch ([float])
        loss_list_l2: list of L2 loss of each batch ([float])
        corr_list: list of correlation of each batch ([float])
    """

    is_rotate = True if model.bs_size[0] == model.bs_size[1] else False
    
    # initialize
    model.train()
    loss_list_l1 = []
    loss_list_l2 = []
    loss_list = []

    L1_pixelwise = torch.nn.L1Loss()
    L2_pixelwise = torch.nn.MSELoss()
    loss_coef = opt.loss_coef

    # training
    for i, data in enumerate(tqdm(train_dataloader)):
        if opt.is_zarr:
            (noisy_image, _, ds_idx, noisy_image_avg, noisy_image_std) = data
            noisy_image_avg = torch.reshape(noisy_image_avg, (-1, 1, 1, 1))
            noisy_image_std = torch.reshape(noisy_image_std, (-1, 1, 1, 1))
        else:
            (noisy_image, _, ds_idx) = data

        B, T, X, Y = noisy_image.shape
        noisy_image = noisy_image.to(device)
        noisy_image, _ = random_transform(noisy_image, None, rng, is_rotate)
        if opt.is_zarr:
            noisy_image_avg = noisy_image_avg.to(device)
            noisy_image_std = noisy_image_std.to(device)
            noisy_image = (noisy_image - noisy_image_avg) / noisy_image_std
        noisy_image_target = torch.unsqueeze(noisy_image[:, int(T/2), :, :], dim=1)

        optimizer.zero_grad()
        # Forward pass wrapped in autocast for AMP
        with torch.cuda.amp.autocast(enabled=opt.use_amp):
            noisy_image_denoised = model(noisy_image)
            loss_l1_pixelwise = L1_pixelwise(noisy_image_denoised, noisy_image_target)
            loss_l2_pixelwise = L2_pixelwise(noisy_image_denoised, noisy_image_target)
            loss_sum = loss_coef[0] * loss_l1_pixelwise + loss_coef[1] * loss_l2_pixelwise
            
        # Backward pass with GradScaler if AMP is enabled
        scaler.scale(loss_sum).backward()
        scaler.step(optimizer)
        scaler.update()

        loss_l1_value = loss_l1_pixelwise.item()
        loss_l2_value = loss_l2_pixelwise.item()
        loss_value = loss_sum.item()
        loss_list_l1.append(loss_l1_value)
        loss_list_l2.append(loss_l2_value)
        loss_list.append(loss_value)

        ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        global_step = epoch * len(train_dataloader) + i
        append_batch_loss(
            batch_loss_csv_path,
            ts,
            epoch,
            opt.n_epochs,
            i + 1,
            len(train_dataloader),
            global_step,
            loss_value,
            loss_l1_value,
            loss_l2_value,
        )

        # print log
        if (epoch % opt.logging_interval == 0) and (i % opt.logging_interval_batch == 0):
            loss_mean = np.mean(np.array(loss_list))
            loss_mean_l1 = np.mean(np.array(loss_list_l1))
            loss_mean_l2 = np.mean(np.array(loss_list_l2))

            writer.add_scalar("Loss_l1/train_batch", loss_mean_l1, global_step)
            writer.add_scalar("Loss_l2/train_batch", loss_mean_l2, global_step)
            writer.add_scalar("Loss/train_batch", loss_mean, global_step)
            
            logging.info(f"[{ts}] Epoch [{epoch}/{opt.n_epochs}] Batch [{i+1}/{len(train_dataloader)}] "+\
                f"loss : {loss_mean:.4f}, loss_l1 : {loss_mean_l1:.4f}, loss_l2 : {loss_mean_l2:.4f}")
            
        # save model, optimizer, and scaler
        if (opt.checkpoint_interval != -1) and (i % opt.checkpoint_interval_batch == 0):
            torch.save(model.state_dict(), os.path.join(opt.checkpoint_dir, "model_%d_batch_%d.pth" % (epoch, i)))
            torch.save(optimizer.state_dict(), os.path.join(opt.checkpoint_dir, "optimizer_%d_batch_%d.pth" % (epoch, i)))
            if opt.use_amp:
                torch.save(scaler.state_dict(), os.path.join(opt.checkpoint_dir, "scaler_%d_batch_%d.pth" % (epoch, i)))

    return loss_list, loss_list_l1, loss_list_l2


if __name__=="__main__":
    random.seed(0)
    torch.manual_seed(0)

    # ----------
    # Initialize: Create sample and checkpoint directories
    # ----------
    opt = parse_arguments()
    cuda = torch.cuda.is_available() and (not opt.use_CPU)
    Tensor = torch.cuda.FloatTensor if cuda else torch.Tensor
    rng = np.random.default_rng(opt.random_seed)

    os.makedirs(opt.results_dir + "/images/{}".format(opt.exp_name), exist_ok=True)
    os.makedirs(opt.results_dir + "/logs".format(opt.exp_name), exist_ok=True)
    opt.checkpoint_dir = os.path.join(opt.results_dir, "saved_models", format_lr_dir_name(opt.lr))
    os.makedirs(opt.checkpoint_dir, exist_ok=True)
    logging.basicConfig(level=logging.INFO, filename=opt.results_dir + "/logs/{}.log".format(opt.exp_name),\
        filemode="a", format="%(name)s - %(levelname)s - %(message)s")
    batch_loss_csv_path = os.path.join(opt.results_dir, "logs", f"{opt.exp_name}_batch_losses.csv")
    initialize_batch_loss_log(batch_loss_csv_path)
    writer = SummaryWriter(opt.results_dir + "/tsboard/{}".format(opt.exp_name))

    #-----------
    # Dataset
    # ----------
    dataloader_train = gen_train_dataloader(opt.patch_size, opt.patch_interval, opt.batch_size, \
        opt.noisy_data, opt, is_zarr=opt.is_zarr)

    # ----------
    # Model, Optimizers, and Loss
    # ----------
    model = SUPPORT(in_channels=opt.input_frames, mid_channels=opt.unet_channels, depth=opt.depth,\
        blind_conv_channels=opt.blind_conv_channels, one_by_one_channels=opt.one_by_one_channels,\
                last_layer_channels=opt.last_layer_channels, bs_size=opt.bs_size, bp=opt.bp)

    optimizer = torch.optim.Adam(model.parameters(), lr=opt.lr)

    # Initialize GradScaler if AMP is enabled
    scaler = torch.cuda.amp.GradScaler(enabled=opt.use_amp)

    if cuda:
        model = model.to(device)
    
    if opt.epoch != 0:
        model.load_state_dict(torch.load(os.path.join(opt.checkpoint_dir, "model_%d.pth" % (opt.epoch-1))))
        optimizer.load_state_dict(torch.load(os.path.join(opt.checkpoint_dir, "optimizer_%d.pth" % (opt.epoch-1))))
        if opt.use_amp:
            scaler.load_state_dict(torch.load(os.path.join(opt.checkpoint_dir, "scaler_%d.pth" % (opt.epoch-1))))
        print('Loaded pre-trained model and optimizer weights of epoch {}'.format(opt.epoch-1))

    # ----------
    # Training & Validation
    # ----------
    print(f"Per-batch losses will be recorded at {batch_loss_csv_path}")
    print(f"Checkpoints will be saved at {opt.checkpoint_dir}")
    for epoch in range(opt.epoch, opt.n_epochs):
        dataloader_train.dataset.precompute_indices()
        loss_list, loss_list_l1, loss_list_l2 =\
            train(dataloader_train, model, optimizer, scaler, rng, writer, epoch, opt, batch_loss_csv_path)

        # logging
        ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())

        if (epoch % opt.logging_interval == 0):
            loss_mean = np.mean(np.array(loss_list))
            loss_mean_l1 = np.mean(np.array(loss_list_l1))
            loss_mean_l2 = np.mean(np.array(loss_list_l2))

            writer.add_scalar("Loss/train", loss_mean, epoch)
            writer.add_scalar("Loss_l1/train", loss_mean_l1, epoch)
            writer.add_scalar("Loss_l2/train", loss_mean_l2, epoch)
            logging.info(f"[{ts}] Epoch [{epoch}/{opt.n_epochs}] "+\
                f"loss : {loss_mean:.4f}, loss_l1 : {loss_mean_l1:.4f}, loss_l2 : {loss_mean_l2:.4f}")
            print(
                f"[{ts}] Epoch [{epoch}/{opt.n_epochs}] "
                f"loss : {loss_mean:.4f}, loss_l1 : {loss_mean_l1:.4f}, loss_l2 : {loss_mean_l2:.4f}"
            )
        
        torch.save(model.state_dict(), os.path.join(opt.checkpoint_dir, "model_%d.pth" % epoch))
        torch.save(optimizer.state_dict(), os.path.join(opt.checkpoint_dir, "optimizer_%d.pth" % epoch))
        if opt.use_amp:
            torch.save(scaler.state_dict(), os.path.join(opt.checkpoint_dir, "scaler_%d.pth" % epoch))

    #     # if (epoch % opt.sample_interval == 0):
    #     #     skio.imsave(opt.results_dir + "/images/%s/denoised_%d.pth" % (opt.exp_name, epoch), )
        
    # ----------
    # Old folder training version
    
    # folder = '/ad/eng/research/eng_research_cisl/Zhixiong/SUPPORT_modified/data/test_22_2'
    # folder_iter = 0
    # iter_all = 0
    
    # for name in os.listdir(folder):
    #     opt.noisy_data = [os.path.join('./data/test_22_2', name)]
    #     dataloader_train = gen_train_dataloader(opt.patch_size, opt.patch_interval, opt.batch_size, \
    #         opt.noisy_data, opt, is_zarr=opt.is_zarr)
    #     print('Training on dataset: {}'.format(opt.noisy_data))
    #     for epoch in range(opt.epoch, opt.n_epochs):
    #         if folder_iter != 0 and epoch == 0:
    #             model.load_state_dict(torch.load(opt.results_dir + "/saved_models_full_baseline_backend/%s/model_%d.pth" % (opt.exp_name, opt.n_epochs*iter_all-1)))
    #             print('Loaded pre-trained model weights of epoch {}'.format(opt.n_epochs*iter_all))
    #             epoch = epoch + 1
    #         dataloader_train.dataset.precompute_indices()
    #         loss_list, loss_list_l1, loss_list_l2 =\
    #             train(dataloader_train, model, optimizer, scaler, rng, writer, folder_iter+epoch, opt)

    #         # logging
    #         ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())

    #         if (epoch % opt.logging_interval == 0):
    #             loss_mean = np.mean(np.array(loss_list))
    #             loss_mean_l1 = np.mean(np.array(loss_list_l1))
    #             loss_mean_l2 = np.mean(np.array(loss_list_l2))

    #             writer.add_scalar("Loss/train", loss_mean, folder_iter)
    #             writer.add_scalar("Loss_l1/train", loss_mean_l1, folder_iter)
    #             writer.add_scalar("Loss_l2/train", loss_mean_l2, folder_iter)
    #             logging.info(f"[{ts}] Epoch [{folder_iter+epoch}/{len(os.listdir(folder))}] "+\
    #                 f"loss : {loss_mean:.4f}, loss_l1 : {loss_mean_l1:.4f}, loss_l2 : {loss_mean_l2:.4f}")
            
    #         torch.save(model.state_dict(), opt.results_dir + "/saved_models_full_baseline_backend/%s/model_%d.pth" % (opt.exp_name, folder_iter+epoch))
    #         torch.save(optimizer.state_dict(), opt.results_dir + "/saved_models_full_baseline_backend/%s/optimizer_%d.pth" % (opt.exp_name, folder_iter+epoch))
    #         if opt.use_amp:
    #             torch.save(scaler.state_dict(), opt.results_dir + "/saved_models_full_baseline_backend/%s/scaler_%d.pth" % (opt.exp_name, folder_iter+epoch))

    #         # if (epoch % opt.sample_interval == 0):
    #         #     skio.imsave(opt.results_dir + "/images/%s/denoised_%d.pth" % (opt.exp_name, epoch), 
            
    #     folder_iter += opt.n_epochs
    #     iter_all += 1
        
        
# folder = '/ad/eng/research/eng_research_cisl/Zhixiong/SUPPORT_modified/data/neuron/22_2_center'
# folder_iter = 0
# iter_all = 0

# # # Get list of files and sort them to ensure deterministic processing order
# file_list = sorted(os.listdir(folder))

# for name in file_list:
#     # 1. Setup Data for this file
#     opt.noisy_data = [os.path.join(folder, name)]
#     dataloader_train = gen_train_dataloader(opt.patch_size, opt.patch_interval, opt.batch_size, \
#         opt.noisy_data, opt, is_zarr=opt.is_zarr)
    
#     print('Training on dataset: {}'.format(opt.noisy_data))

#     # 2. Load Pre-trained Model (Skip for the very first file/iteration)
#     # We load the model saved at the very end of the PREVIOUS dataset's training.
#     if iter_all > 0:
#         # The index of the last saved model is (n_epochs * iter_all) - 1
#         load_index = (opt.n_epochs * iter_all) - 1
#         model_path = opt.results_dir + "/saved_models_center_22_3_aug/%s/model_%d.pth" % (opt.exp_name, load_index)
        
#         if os.path.exists(model_path):
#             model.load_state_dict(torch.load(model_path))
#             print(f'Loaded pre-trained model weights from global epoch {load_index}')
#         else:
#             print(f'Warning: Expected model {model_path} not found. Starting from scratch/current weights.')
#     if iter_all > 0:
#         opt.n_epochs = 2

#     # 3. Training Loop
#     for epoch in range(opt.epoch, opt.n_epochs):
#         dataloader_train.dataset.precompute_indices()
        
#         # Calculate global step for saving/logging
#         global_step = folder_iter + epoch
        
#         loss_list, loss_list_l1, loss_list_l2 = \
#             train(dataloader_train, model, optimizer, scaler, rng, writer, global_step, opt)

#         # Logging
#         ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())

#         if (epoch % opt.logging_interval == 0):
#             loss_mean = np.mean(np.array(loss_list))
#             loss_mean_l1 = np.mean(np.array(loss_list_l1))
#             loss_mean_l2 = np.mean(np.array(loss_list_l2))

#             writer.add_scalar("Loss/train", loss_mean, global_step)
#             writer.add_scalar("Loss_l1/train", loss_mean_l1, global_step)
#             writer.add_scalar("Loss_l2/train", loss_mean_l2, global_step)
            
#             # Corrected log message to show File Progress and Epoch Progress
#             logging.info(f"[{ts}] File [{iter_all+1}/{len(file_list)}] Epoch [{epoch+1}/{opt.n_epochs}] "+\
#                 f"Global Step: {global_step} | Loss: {loss_mean:.4f}")
        
#         # Saving
#         save_path_base = opt.results_dir + "/saved_models_center_22_3_aug/%s" % opt.exp_name
#         torch.save(model.state_dict(), save_path_base + "/model_%d.pth" % global_step)
#         torch.save(optimizer.state_dict(), save_path_base + "/optimizer_%d.pth" % global_step)
#         if opt.use_amp:
#             torch.save(scaler.state_dict(), save_path_base + "/scaler_%d.pth" % global_step)

#     # 4. Update Counters
#     folder_iter += opt.n_epochs
#     iter_all += 1
    
# # nohup python -m src.train --exp_name mytest --noisy_data ./data/neuron/22_3_center.tif --n_epochs 101 --checkpoint_interval 10 > ./results/saved_models_22_3_overlap/output.txt 2>&1 &

# for name in file_list:
#     # 1. Setup Data for this file
#     opt.noisy_data = [os.path.join(folder, name)]
#     dataloader_train = gen_train_dataloader(opt.patch_size, opt.patch_interval, opt.batch_size, \
#         opt.noisy_data, opt, is_zarr=opt.is_zarr)
    
#     print('Training on dataset: {}'.format(opt.noisy_data))
    
#     noisy_data = opt.noisy_data

#     # 2. Training Loop
#     for epoch in range(opt.epoch, opt.n_epochs):
#         dataloader_train.dataset.precompute_indices()
        
#         # Calculate global step for saving/logging
#         global_step = folder_iter + epoch
#         global_step = folder_iter + epoch
#         a = 0
#         loss_list, loss_list_l1, loss_list_l2 = \
#             train(dataloader_train, model, optimizer, scaler, rng, writer, global_step, opt)

#         # Logging
#         ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())

#         if (epoch % opt.logging_interval == 0):
#             loss_mean = np.mean(np.array(loss_list))
#             loss_mean_l1 = np.mean(np.array(loss_list_l1))
#             loss_mean_l2 = np.mean(np.array(loss_list_l2))

#             writer.add_scalar("Loss/train", loss_mean, global_step)
#             writer.add_scalar("Loss_l1/train", loss_mean_l1, global_step)
#             writer.add_scalar("Loss_l2/train", loss_mean_l2, global_step)
            
#             # Corrected log message to show File Progress and Epoch Progress
#             logging.info(f"[{ts}] File [{iter_all+1}/{len(file_list)}] Epoch [{epoch+1}/{opt.n_epochs}] "+\
#                 f"Global Step: {global_step} | Loss: {loss_mean:.4f}")
        
#         # Saving
#         save_path_base = opt.results_dir + "/saved_models_center_22_6/%s" % opt.exp_name
#         if epoch == opt.n_epochs - 1:  # Save only at the end of training on the current dataset
#             torch.save(model.state_dict(), save_path_base + f"/expert_model_{noisy_data[0][-8:-4]}.pth")
#             torch.save(optimizer.state_dict(), save_path_base + "/optimizer_%d.pth" % global_step)
#         else:
#             torch.save(model.state_dict(), save_path_base + "/model_%d.pth" % global_step)
#             torch.save(optimizer.state_dict(), save_path_base + "/optimizer_%d.pth" % global_step)
#         if opt.use_amp:
#             torch.save(scaler.state_dict(), save_path_base + "/scaler_%d.pth" % global_step)

#     # 4. Update Counters
#     folder_iter += opt.n_epochs
#     iter_all += 1


####
# python -m src.train --exp_name 500us_11ep --noisy_data data/comb/test3_comb_dffhiprun5.tif --n_epochs 11 --checkpoint_interval -1 --input_frames 11 --results_dir results/comb/500us/runs5