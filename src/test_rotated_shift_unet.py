import argparse
import re
import sys
from pathlib import Path

import numpy as np
import skimage.io as skio
import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model.rotated_shift_unet import RotatedShiftedUNet
from src.utils.dataset import DatasetSUPPORT_test_stitch


def parse_args():
    parser = argparse.ArgumentParser(description="Run inference with the four-rotation shifted U-Net model.")
    parser.add_argument("--model-file", type=Path, required=True)
    parser.add_argument("--test-dir", type=Path, required=True, help="A .tif file or a directory containing .tif files.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/rotated_shift_unet"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--patch-size", type=int, nargs=3, default=[1, 128, 128], metavar=("C", "H", "W"))
    parser.add_argument("--patch-interval", type=int, nargs=3, default=[1, 64, 64], metavar=("C", "H", "W"))
    parser.add_argument("--num-output-components", type=int, default=1)
    parser.add_argument("--unet-channels", type=int, nargs="+", default=None)
    parser.add_argument("--final-shift-rows", type=int, default=1)
    parser.add_argument(
        "--blind-region-offset",
        type=int,
        default=None,
        help="Radius of the square blind region. Overrides --final-shift-rows when set.",
    )
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def load_state_dict_safely(model_file, map_location):
    load_kwargs = {"map_location": map_location}
    try:
        checkpoint = torch.load(model_file, weights_only=True, **load_kwargs)
    except TypeError:
        checkpoint = torch.load(model_file, **load_kwargs)

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]

    if isinstance(checkpoint, dict) and checkpoint:
        first_key = next(iter(checkpoint))
        if isinstance(first_key, str) and first_key.startswith("module."):
            checkpoint = {key[len("module."):]: value for key, value in checkpoint.items()}

    return checkpoint


def sorted_weight_keys(state_dict, pattern):
    regex = re.compile(pattern)
    indexed = []
    for key in state_dict:
        match = regex.match(key)
        if match:
            indexed.append((int(match.group(1)), key))
    indexed.sort(key=lambda item: item[0])
    return [key for _, key in indexed]


def infer_model_args(args, state_dict):
    stem_weight = state_dict.get("shared_unet.stem.layers.0.conv.weight")
    if stem_weight is not None:
        input_channels = int(stem_weight.shape[1])
        if args.patch_size[0] != input_channels:
            print(f"Overriding patch_size[0] from {args.patch_size[0]} to {input_channels} to match checkpoint.")
            args.patch_size[0] = input_channels

    final_weight = state_dict.get("fusion.4.weight")
    if final_weight is None:
        final_weight = state_dict.get("fusion.2.weight")
    if final_weight is not None:
        args.num_output_components = int(final_weight.shape[0])

    if args.unet_channels is None:
        channels = []
        stem_weight = state_dict.get("shared_unet.stem.layers.0.conv.weight")
        if stem_weight is not None:
            channels.append(int(stem_weight.shape[0]))
        down_keys = sorted_weight_keys(state_dict, r"^shared_unet\.down_blocks\.(\d+)\.layers\.0\.conv\.weight$")
        channels.extend(int(state_dict[key].shape[0]) for key in down_keys)
        args.unet_channels = channels or [96, 128, 192, 256]

    return args


def load_demo_tif(data_file):
    demo_tif = torch.from_numpy(skio.imread(data_file).astype(np.float32)).float()
    if demo_tif.ndim == 2:
        demo_tif = demo_tif.unsqueeze(0)
    elif demo_tif.ndim != 3:
        raise ValueError(f"Expected a 2D or 3D image, but got shape {tuple(demo_tif.shape)}")
    return demo_tif


def collect_test_files(test_path):
    if test_path.is_file():
        if test_path.suffix.lower() not in (".tif", ".tiff"):
            raise ValueError(f"Expected a TIFF file, got {test_path}")
        return [test_path]
    if test_path.is_dir():
        files = sorted(path for path in test_path.iterdir() if path.is_file() and path.suffix.lower() in (".tif", ".tiff"))
        if not files:
            raise FileNotFoundError(f"No TIFF files found in {test_path}")
        return files
    raise FileNotFoundError(f"Test path not found: {test_path}")


def output_stack_from_denoised(denoised_stack, input_channels, output_channels):
    if output_channels == input_channels:
        return denoised_stack
    if input_channels == 1:
        return denoised_stack
    margin = (input_channels - 1) // 2
    return denoised_stack[margin:-margin, :, :]


def validate(test_dataloader, model, device):
    with torch.no_grad():
        model.eval()
        output_channels = model.num_output_components
        output_shape = (test_dataloader.dataset.noisy_image.shape[0], output_channels) + tuple(
            test_dataloader.dataset.noisy_image.shape[1:]
        )
        denoised_stack = np.zeros(output_shape, dtype=np.float32)

        for noisy_image, _, single_coordinate in tqdm(test_dataloader, desc="validate"):
            noisy_image = noisy_image.to(device)
            prediction = model(noisy_image)
            c_size = noisy_image.size(1)

            for batch_index in range(noisy_image.size(0)):
                stack_start_w = int(single_coordinate["stack_start_w"][batch_index])
                stack_end_w = int(single_coordinate["stack_end_w"][batch_index])
                patch_start_w = int(single_coordinate["patch_start_w"][batch_index])
                patch_end_w = int(single_coordinate["patch_end_w"][batch_index])

                stack_start_h = int(single_coordinate["stack_start_h"][batch_index])
                stack_end_h = int(single_coordinate["stack_end_h"][batch_index])
                patch_start_h = int(single_coordinate["patch_start_h"][batch_index])
                patch_end_h = int(single_coordinate["patch_end_h"][batch_index])

                stack_start_s = int(single_coordinate["init_s"][batch_index])
                output_s = stack_start_s + (c_size // 2)
                patch_prediction = prediction[
                    batch_index,
                    :,
                    patch_start_h:patch_end_h,
                    patch_start_w:patch_end_w,
                ].detach().cpu().numpy()
                denoised_stack[
                    output_s,
                    :,
                    stack_start_h:stack_end_h,
                    stack_start_w:stack_end_w,
                ] = patch_prediction

        mean = test_dataloader.dataset.mean_image.numpy()
        std = test_dataloader.dataset.std_image.numpy()
        denoised_stack = denoised_stack * std + mean
        return denoised_stack


def main():
    args = parse_args()
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    state_dict = load_state_dict_safely(args.model_file, device)
    args = infer_model_args(args, state_dict)

    model = RotatedShiftedUNet(
        in_channels=args.patch_size[0],
        num_output_components=args.num_output_components,
        unet_channels=args.unet_channels,
        final_shift_rows=args.final_shift_rows,
        blind_region_offset=args.blind_region_offset,
    ).to(device)
    model.load_state_dict(state_dict)

    print(f"Loaded model: {args.model_file}")
    print(f"Using device: {device}")
    print(f"U-Net channels: {args.unet_channels}")
    print(f"Blind region offset: {model.blind_region_offset}")
    print(f"Final shift rows: {model.final_shift_rows}")
    print(f"Blind region size: {model.blind_region_size}")

    for data_file in collect_test_files(args.test_dir):
        print(f"\nProcessing {data_file}")
        demo_tif = load_demo_tif(data_file)
        testset = DatasetSUPPORT_test_stitch(
            demo_tif,
            patch_size=args.patch_size,
            patch_interval=args.patch_interval,
        )
        testloader = torch.utils.data.DataLoader(testset, batch_size=args.batch_size)
        denoised_stack = validate(testloader, model, device)
        output_stack = output_stack_from_denoised(
            denoised_stack,
            input_channels=model.in_channels,
            output_channels=model.num_output_components,
        )

        if output_stack.shape[1] == 1:
            save_stack = output_stack[:, 0, :, :].astype(np.float32)
            axes = "TYX"
        else:
            save_stack = output_stack.astype(np.float32)
            axes = "TCYX"

        output_file = args.output_dir / f"post_denoised_{data_file.name}"
        skio.imsave(output_file, save_stack, metadata={"axes": axes})
        print(f"Saved {output_file}")


if __name__ == "__main__":
    main()
