import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import skimage.io as skio
import torch

from tqdm import tqdm

from model.SUPPORT_blind_region import SUPPORTBlindRegion
from src.utils.dataset import DatasetSUPPORT_test_stitch


def parse_args():
    parser = argparse.ArgumentParser(description="Run blind-region SUPPORT inference on one TIFF or a folder of TIFFs.")
    parser.add_argument(
        "--model-file",
        type=Path,
        default=Path("results/no_unet_tv/mytest/model_10.pth"),
    )
    parser.add_argument(
        "--test-dir",
        type=Path,
        default=Path("results/stack_fov_overlap/22_4/4_6.tif"),
        help="Path to a single .tif file or to a directory containing .tif files.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results/no_unet_tv"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--patch-size", type=int, nargs=3, default=[1, 128, 128], metavar=("T", "H", "W"))
    parser.add_argument("--patch-interval", type=int, nargs=3, default=[1, 64, 64], metavar=("T", "H", "W"))
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--blind-conv-channels", type=int, default=64)
    parser.add_argument("--one-by-one-channels", type=int, nargs="+", default=[32, 16])
    parser.add_argument("--last-layer-channels", type=int, nargs="+", default=[64, 32, 16])
    parser.add_argument("--unet-channels", type=int, nargs="+", default=[64, 128, 256, 512, 1024])
    parser.add_argument("--blind-region-offset", type=int, default=1)
    parser.add_argument("--use-unet-branch", action="store_true", help="Fuse the original SUPPORT U-Net branch back in.")
    parser.add_argument("--bs-size", type=int, nargs="+", default=[3, 3])
    parser.add_argument("--device", type=str, default="cuda:1" if torch.cuda.is_available() else "cpu")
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


def sorted_weight_keys(state_dict, prefix):
    pattern = re.compile(rf"^{re.escape(prefix)}\.(\d+)\.weight$")
    indexed_keys = []
    for key in state_dict:
        match = pattern.match(key)
        if match:
            indexed_keys.append((int(match.group(1)), key))
    indexed_keys.sort(key=lambda item: item[0])
    return [key for _, key in indexed_keys]


def infer_model_args_from_state_dict(args, state_dict):
    inferred = {
        "use_unet_branch": any(key.startswith("enc_layers.") for key in state_dict),
        "depth": len(
            [
                key
                for key in state_dict
                if key.startswith("blind_region_branch.features.") and key.endswith(".conv.weight")
            ]
        ),
    }

    fusion_0_weight = state_dict.get("blind_region_fusion.0.weight")
    if fusion_0_weight is not None:
        inferred["blind_conv_channels"] = int(fusion_0_weight.shape[0])

    fusion_2_weight = state_dict.get("blind_region_fusion.2.weight")
    if fusion_2_weight is not None:
        inferred["one_by_one_channels"] = [int(fusion_2_weight.shape[0])]

    last_layer_weight_keys = sorted_weight_keys(state_dict, "last_layers")
    if len(last_layer_weight_keys) >= 2:
        inferred["last_layer_channels"] = [
            int(state_dict[key].shape[0]) for key in last_layer_weight_keys[:-1]
        ]

    enc_weight_keys = sorted_weight_keys(state_dict, "enc_layers")
    if enc_weight_keys:
        inferred["unet_channels"] = [int(state_dict[key].shape[0]) for key in enc_weight_keys]

    unet_1_conv_keys = sorted_weight_keys(state_dict, "unet_1_convs")
    if unet_1_conv_keys:
        inferred["one_by_one_channels"] = [int(state_dict[key].shape[0]) for key in unet_1_conv_keys]

    if enc_weight_keys:
        inferred_input_frames = int(state_dict[enc_weight_keys[0]].shape[1]) + 1
        if args.patch_size[0] != inferred_input_frames:
            print(
                f"Overriding patch_size[0] from {args.patch_size[0]} to {inferred_input_frames} "
                f"to match the checkpoint input frames."
            )
            args.patch_size[0] = inferred_input_frames

    if inferred["depth"] <= 0:
        raise ValueError("Could not infer blind-region depth from the checkpoint.")

    args.depth = inferred["depth"]
    args.use_unet_branch = inferred["use_unet_branch"]

    if "blind_conv_channels" in inferred:
        args.blind_conv_channels = inferred["blind_conv_channels"]
    if "one_by_one_channels" in inferred:
        args.one_by_one_channels = inferred["one_by_one_channels"]
    if "last_layer_channels" in inferred:
        args.last_layer_channels = inferred["last_layer_channels"]
    if "unet_channels" in inferred:
        args.unet_channels = inferred["unet_channels"]

    print(
        "Auto-configured model from checkpoint: "
        f"depth={args.depth}, use_unet_branch={args.use_unet_branch}, "
        f"blind_conv_channels={args.blind_conv_channels}, "
        f"one_by_one_channels={args.one_by_one_channels}, "
        f"last_layer_channels={args.last_layer_channels}"
    )

    if args.use_unet_branch:
        print(f"Auto-configured U-Net channels: {args.unet_channels}")
    else:
        print(
            "Checkpoint is branch-only. blind_region_offset is not stored in the state_dict, "
            "so make sure your --blind-region-offset matches training."
        )

    return args


def configure_temporal_window(args):
    if not args.use_unet_branch:
        if args.patch_size[0] != 1:
            print(
                f"Branch-only mode: overriding patch_size[0] from {args.patch_size[0]} to 1 "
                "so inference runs on every frame directly."
            )
            args.patch_size[0] = 1
        if args.patch_interval[0] != 1:
            print(
                f"Branch-only mode: overriding patch_interval[0] from {args.patch_interval[0]} to 1 "
                "so no temporal boundary frames are dropped."
            )
            args.patch_interval[0] = 1
    elif args.patch_size[0] <= 1:
        raise ValueError("use_unet_branch=True requires patch_size[0] > 1")

    return args


def load_demo_tif(data_file):
    demo_tif = torch.from_numpy(skio.imread(data_file).astype(np.float32)).float()

    if demo_tif.ndim == 2:
        demo_tif = demo_tif.unsqueeze(0)
    elif demo_tif.ndim != 3:
        raise ValueError(f"Expected a 2D or 3D image, but got shape {tuple(demo_tif.shape)}")

    return demo_tif


def get_output_stack(denoised_stack, in_channels):
    if in_channels == 1:
        return denoised_stack

    frame_margin = (in_channels - 1) // 2
    return denoised_stack[frame_margin:-frame_margin, :, :]


def validate(test_dataloader, model, device):
    with torch.no_grad():
        model.eval()
        denoised_stack = np.zeros(test_dataloader.dataset.noisy_image.shape, dtype=np.float32)

        for noisy_image, _, single_coordinate in tqdm(test_dataloader, desc="validate"):
            noisy_image = noisy_image.to(device)
            noisy_image_denoised = model(noisy_image)
            t_size = noisy_image.size(1)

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

                denoised_stack[
                    stack_start_s + (t_size // 2),
                    stack_start_h:stack_end_h,
                    stack_start_w:stack_end_w,
                ] = noisy_image_denoised[batch_index].squeeze()[patch_start_h:patch_end_h, patch_start_w:patch_end_w].cpu()

        denoised_stack = (
            denoised_stack * test_dataloader.dataset.std_image.numpy()
            + test_dataloader.dataset.mean_image.numpy()
        )
        return denoised_stack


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


def collect_test_files(test_path):
    if test_path.is_file():
        if test_path.suffix.lower() != ".tif":
            raise ValueError(f"Expected a .tif file, but got: {test_path}")
        return [test_path]

    if test_path.is_dir():
        data_files = sorted(path for path in test_path.iterdir() if path.is_file() and path.suffix.lower() == ".tif")
        if not data_files:
            raise FileNotFoundError(f"No TIFF files found in {test_path}")
        return data_files

    raise FileNotFoundError(f"Test path not found: {test_path}")


def main():
    args = parse_args()
    device = torch.device(args.device)

    if len(args.bs_size) == 1:
        args.bs_size = [args.bs_size[0], args.bs_size[0]]
    elif len(args.bs_size) != 2:
        raise ValueError("bs_size must have length 1 or 2")

    if not args.model_file.exists():
        raise FileNotFoundError(f"Model file not found: {args.model_file}")
    if not args.test_dir.exists():
        raise FileNotFoundError(f"Test path not found: {args.test_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    state_dict = load_state_dict_safely(args.model_file, device)
    args = infer_model_args_from_state_dict(args, state_dict)
    args = configure_temporal_window(args)
    model = build_model(args, device)
    model.load_state_dict(state_dict)

    print(f"Loaded model: {args.model_file}")
    print(f"Using device: {device}")
    print(f"Blind region size: {model.blind_region_size}")
    print(f"Using U-Net branch: {model.use_unet_branch}")
    print(f"Saving outputs to: {args.output_dir}")

    data_files = collect_test_files(args.test_dir)

    for data_file in data_files:
        print(f"\nProcessing {data_file}")
        demo_tif = load_demo_tif(data_file)
        testset = DatasetSUPPORT_test_stitch(
            demo_tif,
            patch_size=args.patch_size,
            patch_interval=args.patch_interval,
        )
        testloader = torch.utils.data.DataLoader(testset, batch_size=args.batch_size)
        denoised_stack = validate(testloader, model, device)
        output_stack = get_output_stack(denoised_stack, model.in_channels).astype(np.float32)

        output_file = args.output_dir / f"post_denoised_{data_file.name}"
        skio.imsave(output_file, output_stack, metadata={"axes": "TYX"})
        print(f"Saved {output_file}")


if __name__ == "__main__":
    main()
