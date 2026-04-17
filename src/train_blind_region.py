import argparse
import logging
import random
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import skimage.io as skio
import torch

from scipy import ndimage as ndi
from skimage import draw as skdraw
from skimage import filters as skfilters
from skimage import morphology as skmorphology
from tqdm import tqdm
from torch.utils.data import DataLoader

from model.SUPPORT_blind_region import SUPPORTBlindRegion
from src.utils.dataset import DatasetSUPPORT, random_transform

IMAGEJ_BANDPASS_SIGMA_SCALE = 0.49


def parse_args():
    parser = argparse.ArgumentParser(description="Train SUPPORTBlindRegion on the 22_4 center TIFF.")
    parser.add_argument("--train-data", type=Path, nargs="+", default=[Path("data/neuron/22_4_overlap/4_6.tif")])
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--save-subdir", type=str, default="blind_region_depth_10_no_unet")
    parser.add_argument("--exp-name", type=str, default="mytest")
    parser.add_argument("--epoch", type=int, default=0, help="Resume training from this epoch index.")
    parser.add_argument("--n-epochs", type=int, default=101)
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--patch-size", type=int, nargs=3, default=[11, 128, 128], metavar=("T", "H", "W"))
    parser.add_argument("--patch-interval", type=int, nargs=3, default=[1, 64, 64], metavar=("T", "H", "W"))
    parser.add_argument("--depth", type=int, default=10)
    parser.add_argument("--blind-conv-channels", type=int, default=64)
    parser.add_argument("--one-by-one-channels", type=int, nargs="+", default=[32, 16])
    parser.add_argument("--last-layer-channels", type=int, nargs="+", default=[64, 32, 16])
    parser.add_argument("--unet-channels", type=int, nargs="+", default=[64, 128, 256, 512, 1024])
    parser.add_argument("--blind-region-offset", type=int, default=5)
    parser.add_argument("--use-unet-branch", action="store_true", help="Fuse the original SUPPORT U-Net branch back in.")
    parser.add_argument("--bs-size", type=int, nargs="+", default=[3, 3])
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--loss-coef", type=float, nargs=2, default=[0.5, 0.5])
    mask_group = parser.add_mutually_exclusive_group()
    mask_group.add_argument(
        "--use-std-mask-loss",
        dest="use_std_mask_loss",
        action="store_true",
        help="Enable the STD-frame band-pass mask and masked neuron/background losses.",
    )
    mask_group.add_argument(
        "--no-std-mask-loss",
        dest="use_std_mask_loss",
        action="store_false",
        help="Disable the STD-frame mask and use the original full-frame loss.",
    )
    parser.set_defaults(use_std_mask_loss=True)
    parser.add_argument(
        "--bandpass-low",
        type=float,
        default=3.0,
        help="Lower spatial band (pixels) used for the STD-frame band-pass filter.",
    )
    parser.add_argument(
        "--bandpass-high",
        type=float,
        default=10.0,
        help="Upper spatial band (pixels) used for the STD-frame band-pass filter.",
    )
    parser.add_argument(
        "--maxima-prominence",
        type=float,
        default=0.02,
        help="Prominence threshold used for ImageJ-like maxima detection on the band-passed STD frame.",
    )
    parser.add_argument(
        "--mask-roi-radius",
        type=int,
        default=3,
        help="Radius in pixels of circular ROIs drawn around detected maxima.",
    )
    parser.add_argument(
        "--bg-residual-weight",
        type=float,
        default=1.0,
        help="Weight of the background residual-to-zero constraint.",
    )
    parser.add_argument("--use-amp", action="store_true")
    parser.add_argument("--use-cpu", action="store_true")
    parser.add_argument("--n-cpu", type=int, default=4)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--logging-interval-batch", type=int, default=50)
    parser.add_argument("--logging-interval", type=int, default=1)
    parser.add_argument("--checkpoint-interval", type=int, default=10)
    args = parser.parse_args()
    if args.bandpass_low <= 0:
        raise ValueError("bandpass_low must be positive")
    if args.bandpass_high <= args.bandpass_low:
        raise ValueError("bandpass_high must be greater than bandpass_low")
    if args.maxima_prominence <= 0:
        raise ValueError("maxima_prominence must be positive")
    if args.mask_roi_radius < 1:
        raise ValueError("mask_roi_radius must be at least 1")
    if args.bg_residual_weight < 0:
        raise ValueError("bg_residual_weight must be non-negative")
    return args


def masked_mean(values, mask):
    if values.shape != mask.shape:
        raise ValueError(
            f"values and mask must have the same shape, but got {tuple(values.shape)} and {tuple(mask.shape)}"
        )

    masked_sum = (values * mask).sum()
    normalizer = mask.sum()
    if normalizer.item() <= 0:
        return values.new_zeros(())
    return masked_sum / normalizer


def masked_l1_loss(prediction, target, mask):
    return masked_mean(torch.abs(prediction - target), mask)


def masked_l2_loss(prediction, target, mask):
    return masked_mean((prediction - target) ** 2, mask)


def compute_std_frame(noisy_image):
    return torch.std(noisy_image, dim=0).cpu().numpy().astype(np.float32)


def bandpass_std_frame(std_frame, low_band, high_band):
    # Approximate ImageJ's spatial band-pass with a DoG whose sigma scaling is
    # calibrated to be closer to ImageJ's "filter up to N pixels" behavior than
    # the naive size/2 mapping.
    low_sigma = low_band * IMAGEJ_BANDPASS_SIGMA_SCALE
    high_sigma = high_band * IMAGEJ_BANDPASS_SIGMA_SCALE
    return skfilters.gaussian(std_frame, sigma=low_sigma, preserve_range=True) - skfilters.gaussian(
        std_frame,
        sigma=high_sigma,
        preserve_range=True,
    )


def find_imagej_like_maxima(bandpassed_std_frame, prominence):
    shifted_frame = (bandpassed_std_frame - bandpassed_std_frame.min() + 1e-6).astype(np.float32)
    maxima_binary = skmorphology.h_maxima(shifted_frame, prominence)
    labeled_maxima, maxima_count = ndi.label(maxima_binary)

    if maxima_count == 0:
        return np.zeros((0, 2), dtype=np.int64)

    peak_positions = ndi.maximum_position(
        shifted_frame,
        labels=labeled_maxima,
        index=list(range(1, maxima_count + 1)),
    )
    return np.asarray(peak_positions, dtype=np.int64)


def build_neuron_mask(image_shape, maxima_coords, roi_radius):
    neuron_mask = np.zeros(image_shape, dtype=np.uint8)
    for row, col in maxima_coords:
        rr, cc = skdraw.disk((row, col), roi_radius, shape=image_shape)
        neuron_mask[rr, cc] = 1
    return neuron_mask


def save_mask_debug_outputs(debug_dir, data_path, std_frame, bandpassed_std_frame, maxima_coords, neuron_mask):
    debug_dir.mkdir(parents=True, exist_ok=True)
    base_name = data_path.stem

    maxima_frame = np.zeros_like(neuron_mask, dtype=np.uint8)
    if len(maxima_coords) > 0:
        maxima_frame[maxima_coords[:, 0], maxima_coords[:, 1]] = 1

    skio.imsave(debug_dir / f"{base_name}_std_frame.tif", std_frame.astype(np.float32), check_contrast=False)
    skio.imsave(
        debug_dir / f"{base_name}_std_bandpass.tif",
        bandpassed_std_frame.astype(np.float32),
        check_contrast=False,
    )
    skio.imsave(debug_dir / f"{base_name}_maxima.tif", maxima_frame.astype(np.uint8), check_contrast=False)
    skio.imsave(
        debug_dir / f"{base_name}_neuron_mask.tif",
        (neuron_mask.astype(np.uint8) * 255),
        check_contrast=False,
    )
    np.save(debug_dir / f"{base_name}_maxima_coords.npy", maxima_coords.astype(np.int64))


def generate_training_masks(noisy_images, data_paths, args, debug_dir):
    neuron_masks = []

    for noisy_image, data_path in zip(noisy_images, data_paths):
        std_frame = compute_std_frame(noisy_image)
        bandpassed_std_frame = bandpass_std_frame(std_frame, args.bandpass_low, args.bandpass_high).astype(np.float32)
        maxima_coords = find_imagej_like_maxima(bandpassed_std_frame, args.maxima_prominence)
        neuron_mask = build_neuron_mask(std_frame.shape, maxima_coords, args.mask_roi_radius)

        save_mask_debug_outputs(debug_dir, data_path, std_frame, bandpassed_std_frame, maxima_coords, neuron_mask)
        neuron_masks.append(torch.from_numpy(neuron_mask.astype(np.float32)))

        print(
            f"Mask for {data_path.name}: "
            f"{len(maxima_coords)} maxima, "
            f"{int(neuron_mask.sum())} neuron pixels"
        )

    return neuron_masks


def load_training_stacks(data_paths):
    noisy_images = []
    for data_path in data_paths:
        noisy_image = torch.from_numpy(skio.imread(data_path).astype(np.float32)).float()
        if noisy_image.ndim == 2:
            noisy_image = noisy_image.unsqueeze(0)
        elif noisy_image.ndim != 3:
            raise ValueError(f"Expected a 2D or 3D image, but got shape {tuple(noisy_image.shape)} for {data_path}")
        print(f"Loaded {data_path} with shape {tuple(noisy_image.shape)}")
        noisy_images.append(noisy_image)
    return noisy_images


def build_dataloader(args, save_dir):
    noisy_images = load_training_stacks(args.train_data)
    neuron_masks = None
    if args.use_std_mask_loss:
        neuron_masks = generate_training_masks(
            noisy_images,
            args.train_data,
            args,
            save_dir / "mask_debug",
        )

    dataset = DatasetSUPPORT(
        noisy_images,
        patch_size=args.patch_size,
        patch_interval=args.patch_interval,
        transform=None,
        random_patch=True,
        random_patch_seed=args.random_seed,
        load_to_memory=True,
    )
    dataset.neuron_masks = neuron_masks

    dataloader_kwargs = {
        "batch_size": args.batch_size,
        "shuffle": True,
        "num_workers": args.n_cpu,
        "pin_memory": not args.use_cpu,
    }
    if args.n_cpu > 0:
        dataloader_kwargs["prefetch_factor"] = args.prefetch_factor

    return DataLoader(dataset, **dataloader_kwargs)


def configure_temporal_window(args):
    if not args.use_unet_branch:
        if args.patch_size[0] != 1:
            print(
                f"Branch-only mode: overriding patch_size[0] from {args.patch_size[0]} to 1 "
                "so training uses a true single-frame input."
            )
            args.patch_size[0] = 1
        if args.patch_interval[0] != 1:
            print(
                f"Branch-only mode: overriding patch_interval[0] from {args.patch_interval[0]} to 1 "
                "so every frame can be sampled."
            )
            args.patch_interval[0] = 1
    elif args.patch_size[0] <= 1:
        raise ValueError("use_unet_branch=True requires patch_size[0] > 1")

    return args


def build_model(args, device):
    return SUPPORTBlindRegion(
        in_channels=args.patch_size[0],
        mid_channels=args.unet_channels,
        depth=args.depth,
        blind_conv_channels=args.blind_conv_channels,
        one_by_one_channels=args.one_by_one_channels,
        last_layer_channels=args.last_layer_channels,
        bs_size=args.bs_size,
        blind_region_offset=args.blind_region_offset,
        use_unet_branch=args.use_unet_branch,
        bp=False,
    ).to(device)


def gather_mask_patches(neuron_masks, patch_ranges, ds_indices):
    if neuron_masks is None:
        return None

    mask_patches = []
    for batch_index in range(ds_indices.shape[0]):
        ds_idx = int(ds_indices[batch_index].item())
        y_start = int(patch_ranges[batch_index, 1, 0].item())
        y_end = int(patch_ranges[batch_index, 1, 1].item())
        x_start = int(patch_ranges[batch_index, 2, 0].item())
        x_end = int(patch_ranges[batch_index, 2, 1].item())
        mask_patches.append(neuron_masks[ds_idx][y_start:y_end, x_start:x_end])

    return torch.stack(mask_patches, dim=0).unsqueeze(1)


def train_one_epoch(train_dataloader, model, optimizer, scaler, rng, epoch, args, device):
    model.train()
    l1_pixelwise = torch.nn.L1Loss()
    l2_pixelwise = torch.nn.MSELoss()

    loss_list = []
    loss_list_l1 = []
    loss_list_l2 = []
    loss_list_bg = []

    neuron_masks = getattr(train_dataloader.dataset, "neuron_masks", None)

    for batch_index, (noisy_image, patch_ranges, ds_idx) in enumerate(tqdm(train_dataloader, desc=f"train epoch {epoch}")):
        noisy_image = noisy_image.to(device, non_blocking=not args.use_cpu)
        neuron_mask = gather_mask_patches(neuron_masks, patch_ranges, ds_idx) if neuron_masks is not None else None
        if neuron_mask is not None:
            neuron_mask = neuron_mask.to(device, non_blocking=not args.use_cpu)
        noisy_image, neuron_mask = random_transform(noisy_image, neuron_mask, rng, is_rotate=True)
        target = noisy_image[:, noisy_image.size(1) // 2, :, :].unsqueeze(1)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=args.use_amp and device.type == "cuda"):
            denoised = model(noisy_image)
            if args.use_std_mask_loss and neuron_mask is not None:
                bg_mask = 1.0 - neuron_mask
                loss_l1 = masked_l1_loss(denoised, target, neuron_mask)
                loss_l2 = masked_l2_loss(denoised, target, neuron_mask)
                bg_loss = masked_l2_loss(denoised - target, torch.zeros_like(target), bg_mask)
            else:
                loss_l1 = l1_pixelwise(denoised, target)
                loss_l2 = l2_pixelwise(denoised, target)
                bg_loss = denoised.new_zeros(())
            loss = (
                args.loss_coef[0] * loss_l1
                + args.loss_coef[1] * loss_l2
                + args.bg_residual_weight * bg_loss
            )

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        loss_list.append(loss.item())
        loss_list_l1.append(loss_l1.item())
        loss_list_l2.append(loss_l2.item())
        loss_list_bg.append(bg_loss.item())

        if batch_index % args.logging_interval_batch == 0:
            logging.info(
                "Epoch %d Batch %d/%d | loss %.6f | l1 %.6f | l2 %.6f | bg %.6f",
                epoch,
                batch_index + 1,
                len(train_dataloader),
                np.mean(loss_list),
                np.mean(loss_list_l1),
                np.mean(loss_list_l2),
                np.mean(loss_list_bg),
            )

    return (
        float(np.mean(loss_list)),
        float(np.mean(loss_list_l1)),
        float(np.mean(loss_list_l2)),
        float(np.mean(loss_list_bg)),
    )


def main():
    args = parse_args()
    args = configure_temporal_window(args)
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)

    device = torch.device("cpu" if args.use_cpu or not torch.cuda.is_available() else "cuda:1")
    rng = np.random.default_rng(args.random_seed)

    save_dir = args.results_dir / args.save_subdir / args.exp_name
    log_dir = args.results_dir / "logs"
    save_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        filename=log_dir / f"{args.exp_name}_blind_region.log",
        filemode="a",
        format="%(asctime)s %(levelname)s %(message)s",
    )

    train_dataloader = build_dataloader(args, save_dir)
    model = build_model(args, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = torch.cuda.amp.GradScaler(enabled=args.use_amp and device.type == "cuda")

    if args.epoch > 0:
        prev_epoch = args.epoch - 1
        model_path = save_dir / f"model_{prev_epoch}.pth"
        optimizer_path = save_dir / f"optimizer_{prev_epoch}.pth"
        scaler_path = save_dir / f"scaler_{prev_epoch}.pth"

        model.load_state_dict(torch.load(model_path, map_location=device))
        optimizer.load_state_dict(torch.load(optimizer_path, map_location=device))
        if scaler_path.exists():
            scaler.load_state_dict(torch.load(scaler_path, map_location=device))
        print(f"Resumed from epoch {prev_epoch}")

    print(f"Training on {args.train_data}")
    print(f"Saving checkpoints to {save_dir}")
    print(f"Using device: {device}")
    print(f"Blind region size: {model.blind_region_size}")
    print(f"Using U-Net branch: {model.use_unet_branch}")
    print(
        "STD mask loss: "
        f"{'enabled' if args.use_std_mask_loss else 'disabled'}"
        + (
            f" (band={args.bandpass_low:g}-{args.bandpass_high:g}px, "
            f"prominence>{args.maxima_prominence:g}, roi_radius={args.mask_roi_radius}, "
            f"bg_weight={args.bg_residual_weight:g})"
            if args.use_std_mask_loss
            else ""
        )
    )

    for epoch in range(args.epoch, args.n_epochs):
        train_dataloader.dataset.precompute_indices()
        loss_mean, loss_mean_l1, loss_mean_l2, loss_mean_bg = train_one_epoch(
            train_dataloader,
            model,
            optimizer,
            scaler,
            rng,
            epoch,
            args,
            device,
        )

        if epoch % args.logging_interval == 0:
            logging.info(
                "Epoch %d/%d | loss %.6f | l1 %.6f | l2 %.6f | bg %.6f",
                epoch,
                args.n_epochs - 1,
                loss_mean,
                loss_mean_l1,
                loss_mean_l2,
                loss_mean_bg,
            )
            print(
                f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
                f"Epoch {epoch}/{args.n_epochs - 1} | "
                f"loss {loss_mean:.6f} | l1 {loss_mean_l1:.6f} | "
                f"l2 {loss_mean_l2:.6f} | bg {loss_mean_bg:.6f}"
            )

        if args.checkpoint_interval != -1 and epoch % args.checkpoint_interval == 0:
            torch.save(model.state_dict(), save_dir / f"model_{epoch}.pth")
            torch.save(optimizer.state_dict(), save_dir / f"optimizer_{epoch}.pth")
            if args.use_amp and device.type == "cuda":
                torch.save(scaler.state_dict(), save_dir / f"scaler_{epoch}.pth")


if __name__ == "__main__":
    main()
