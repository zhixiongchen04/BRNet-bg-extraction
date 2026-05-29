import argparse
import csv
import logging
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model.rotated_shift_unet import RotatedShiftedUNet
from src.utils.dataset import gen_train_dataloader, random_transform


def parse_args():
    parser = argparse.ArgumentParser(description="Train the four-rotation shifted U-Net blind-spot model.")

    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--epoch", type=int, default=0)
    parser.add_argument("--n-epochs", type=int, default=500)
    parser.add_argument("--exp-name", type=str, default="rotated_shift_unet")
    parser.add_argument("--results-dir", type=Path, default=Path("results/rotated_shift_unet"))

    parser.add_argument("--is-zarr", action="store_true")
    parser.add_argument("--is-folder", action="store_true")
    parser.add_argument("--noisy-data", type=str, nargs="+", required=True)
    parser.add_argument("--patch-size", type=int, nargs=3, default=[1, 128, 128], metavar=("C", "H", "W"))
    parser.add_argument("--patch-interval", type=int, nargs=3, default=[1, 64, 64], metavar=("C", "H", "W"))
    parser.add_argument("--batch-size", type=int, default=16)

    parser.add_argument("--input-channels", type=int, default=None)
    parser.add_argument("--num-output-components", type=int, default=1)
    parser.add_argument("--unet-channels", type=int, nargs="+", default=[96, 128, 192, 256])
    parser.add_argument("--final-shift-rows", type=int, default=1)
    parser.add_argument(
        "--blind-region-offset",
        type=int,
        default=None,
        help="Radius of the square blind region. Overrides --final-shift-rows when set.",
    )

    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--use-amp", action="store_true")
    parser.add_argument("--use-cpu", action="store_true")
    parser.add_argument("--n-cpu", type=int, default=8)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--logging-interval-batch", type=int, default=50)
    parser.add_argument("--logging-interval", type=int, default=1)
    parser.add_argument("--checkpoint-interval", type=int, default=1)
    parser.add_argument("--checkpoint-interval-batch", type=int, default=10000)
    args = parser.parse_args()

    if args.input_channels is None:
        args.input_channels = args.patch_size[0]
    if args.input_channels != args.patch_size[0]:
        raise ValueError("input_channels must match patch_size[0]")
    if args.num_output_components not in (1, args.input_channels):
        raise ValueError("num_output_components must be 1 or equal to input_channels for self-supervised training")
    if args.blind_region_offset is not None and args.blind_region_offset < 0:
        raise ValueError("blind_region_offset must be >= 0")

    if args.is_folder:
        all_files = []
        for folder in args.noisy_data:
            all_files.extend(sorted(str(path) for path in Path(folder).rglob("*") if path.is_file()))
        args.noisy_data = all_files

    print("Noisy files:")
    for path in args.noisy_data:
        print(path)

    if args.n_cpu == 0:
        args.prefetch_factor = None

    return args


def initialize_batch_loss_log(csv_path):
    if csv_path.exists() and csv_path.stat().st_size > 0:
        return
    with csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["timestamp", "epoch", "total_epochs", "batch", "total_batches", "global_step", "loss", "loss_l1", "loss_l2"])


def append_batch_loss(csv_path, row):
    with csv_path.open("a", newline="") as handle:
        csv.writer(handle).writerow(row)


def make_target(noisy_image, num_output_components):
    if num_output_components == noisy_image.shape[1]:
        return noisy_image
    center = noisy_image.shape[1] // 2
    return noisy_image[:, center:center + 1, :, :]


def train_one_epoch(dataloader, model, optimizer, scaler, rng, writer, epoch, args, device, batch_loss_csv_path):
    model.train()
    loss_l1_fn = torch.nn.L1Loss()
    loss_l2_fn = torch.nn.MSELoss()
    loss_values = []
    loss_l1_values = []
    loss_l2_values = []

    for batch_idx, data in enumerate(tqdm(dataloader, desc=f"epoch {epoch}")):
        if args.is_zarr:
            noisy_image, _, _, noisy_image_avg, noisy_image_std = data
            noisy_image_avg = noisy_image_avg.reshape(-1, 1, 1, 1).to(device)
            noisy_image_std = noisy_image_std.reshape(-1, 1, 1, 1).to(device)
        else:
            noisy_image, _, _ = data

        noisy_image = noisy_image.to(device)
        noisy_image, _ = random_transform(noisy_image, None, rng, is_rotate=True)
        if args.is_zarr:
            noisy_image = (noisy_image - noisy_image_avg) / noisy_image_std
        target = make_target(noisy_image, args.num_output_components)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=args.use_amp):
            prediction = model(noisy_image)
            loss_l1 = loss_l1_fn(prediction, target)
            loss_l2 = loss_l2_fn(prediction, target)
            loss = 0.5 * (loss_l1 + loss_l2)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        loss_value = float(loss.item())
        loss_l1_value = float(loss_l1.item())
        loss_l2_value = float(loss_l2.item())
        loss_values.append(loss_value)
        loss_l1_values.append(loss_l1_value)
        loss_l2_values.append(loss_l2_value)

        timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        global_step = epoch * len(dataloader) + batch_idx
        append_batch_loss(
            batch_loss_csv_path,
            [
                timestamp,
                epoch,
                args.n_epochs,
                batch_idx + 1,
                len(dataloader),
                global_step,
                loss_value,
                loss_l1_value,
                loss_l2_value,
            ],
        )

        if epoch % args.logging_interval == 0 and batch_idx % args.logging_interval_batch == 0:
            loss_mean = float(np.mean(loss_values))
            loss_l1_mean = float(np.mean(loss_l1_values))
            loss_l2_mean = float(np.mean(loss_l2_values))
            writer.add_scalar("Loss/train_batch", loss_mean, global_step)
            writer.add_scalar("Loss_l1/train_batch", loss_l1_mean, global_step)
            writer.add_scalar("Loss_l2/train_batch", loss_l2_mean, global_step)
            logging.info(
                f"[{timestamp}] Epoch [{epoch}/{args.n_epochs}] Batch [{batch_idx + 1}/{len(dataloader)}] "
                f"loss : {loss_mean:.4f}, loss_l1 : {loss_l1_mean:.4f}, loss_l2 : {loss_l2_mean:.4f}"
            )

        if args.checkpoint_interval_batch != -1 and batch_idx % args.checkpoint_interval_batch == 0:
            torch.save(model.state_dict(), args.checkpoint_dir / f"model_{epoch}_batch_{batch_idx}.pth")
            torch.save(optimizer.state_dict(), args.checkpoint_dir / f"optimizer_{epoch}_batch_{batch_idx}.pth")
            if args.use_amp:
                torch.save(scaler.state_dict(), args.checkpoint_dir / f"scaler_{epoch}_batch_{batch_idx}.pth")

    return loss_values, loss_l1_values, loss_l2_values


def main():
    args = parse_args()
    random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    rng = np.random.default_rng(args.random_seed)

    device = torch.device("cuda:0" if torch.cuda.is_available() and not args.use_cpu else "cpu")
    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / "logs").mkdir(parents=True, exist_ok=True)
    (args.results_dir / "tsboard").mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir = args.results_dir / args.exp_name
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        filename=args.results_dir / "logs" / f"{args.exp_name}.log",
        filemode="a",
        format="%(name)s - %(levelname)s - %(message)s",
    )
    batch_loss_csv_path = args.results_dir / "logs" / f"{args.exp_name}_batch_losses.csv"
    initialize_batch_loss_log(batch_loss_csv_path)
    writer = SummaryWriter(str(args.results_dir / "tsboard" / args.exp_name))

    dataloader = gen_train_dataloader(
        args.patch_size,
        args.patch_interval,
        args.batch_size,
        args.noisy_data,
        args,
        is_zarr=args.is_zarr,
    )

    model = RotatedShiftedUNet(
        in_channels=args.input_channels,
        num_output_components=args.num_output_components,
        unet_channels=args.unet_channels,
        final_shift_rows=args.final_shift_rows,
        blind_region_offset=args.blind_region_offset,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = torch.cuda.amp.GradScaler(enabled=args.use_amp)

    if args.epoch != 0:
        model.load_state_dict(torch.load(args.checkpoint_dir / f"model_{args.epoch - 1}.pth", map_location=device))
        optimizer.load_state_dict(torch.load(args.checkpoint_dir / f"optimizer_{args.epoch - 1}.pth", map_location=device))
        if args.use_amp:
            scaler.load_state_dict(torch.load(args.checkpoint_dir / f"scaler_{args.epoch - 1}.pth", map_location=device))
        print(f"Loaded pre-trained model and optimizer weights of epoch {args.epoch - 1}")

    print(f"Using device: {device}")
    print(f"Blind region offset: {model.blind_region_offset}")
    print(f"Final shift rows: {model.final_shift_rows}")
    print(f"Blind region size: {model.blind_region_size}")
    print(f"Per-batch losses will be recorded at {batch_loss_csv_path}")
    print(f"Checkpoints will be saved at {args.checkpoint_dir}")

    for epoch in range(args.epoch, args.n_epochs):
        dataloader.dataset.precompute_indices()
        losses, losses_l1, losses_l2 = train_one_epoch(
            dataloader,
            model,
            optimizer,
            scaler,
            rng,
            writer,
            epoch,
            args,
            device,
            batch_loss_csv_path,
        )

        timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        if epoch % args.logging_interval == 0:
            loss_mean = float(np.mean(losses))
            loss_l1_mean = float(np.mean(losses_l1))
            loss_l2_mean = float(np.mean(losses_l2))
            writer.add_scalar("Loss/train", loss_mean, epoch)
            writer.add_scalar("Loss_l1/train", loss_l1_mean, epoch)
            writer.add_scalar("Loss_l2/train", loss_l2_mean, epoch)
            logging.info(
                f"[{timestamp}] Epoch [{epoch}/{args.n_epochs}] "
                f"loss : {loss_mean:.4f}, loss_l1 : {loss_l1_mean:.4f}, loss_l2 : {loss_l2_mean:.4f}"
            )
            print(
                f"[{timestamp}] Epoch [{epoch}/{args.n_epochs}] "
                f"loss : {loss_mean:.4f}, loss_l1 : {loss_l1_mean:.4f}, loss_l2 : {loss_l2_mean:.4f}"
            )

        if args.checkpoint_interval != -1 and epoch % args.checkpoint_interval == 0:
            torch.save(model.state_dict(), args.checkpoint_dir / f"model_{epoch}.pth")
            torch.save(optimizer.state_dict(), args.checkpoint_dir / f"optimizer_{epoch}.pth")
            if args.use_amp:
                torch.save(scaler.state_dict(), args.checkpoint_dir / f"scaler_{epoch}.pth")


if __name__ == "__main__":
    main()
