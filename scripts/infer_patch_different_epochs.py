import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import skimage.io as skio
import torch
from tqdm import tqdm

from model.SUPPORT import SUPPORT
from src.utils.dataset import DatasetSUPPORT_test_stitch


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run one patch through multiple saved SUPPORT checkpoints and save one "
            "output TIFF per epoch."
        )
    )
    parser.add_argument(
        "--patch-file",
        type=Path,
        default=Path("data/neuron/22_4_overlap/4_6.tif"),
        help="Path to the patch TIFF to denoise.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("results/saved_models_22_4_overlap/mytest"),
        help="Directory containing model_<epoch>.pth checkpoints.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/different_epochs"),
        help="Directory to write denoised TIFF outputs.",
    )
    parser.add_argument(
        "--epoch-start",
        type=int,
        default=0,
        help="First epoch to evaluate.",
    )
    parser.add_argument(
        "--epoch-end",
        type=int,
        default=100,
        help="Last epoch to evaluate, inclusive.",
    )
    parser.add_argument(
        "--epoch-step",
        type=int,
        default=10,
        help="Stride between evaluated epochs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Inference batch size for patch stitching.",
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        nargs=3,
        default=[11, 128, 128],
        metavar=("T", "H", "W"),
        help="Temporal and spatial patch size used for tiled inference.",
    )
    parser.add_argument(
        "--patch-interval",
        type=int,
        nargs=3,
        default=[1, 64, 64],
        metavar=("T", "H", "W"),
        help="Temporal and spatial stitch interval used for tiled inference.",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=5,
        help="SUPPORT blind-spot branch depth.",
    )
    parser.add_argument(
        "--blind-conv-channels",
        type=int,
        default=64,
        help="Channel count of blind convolutions.",
    )
    parser.add_argument(
        "--one-by-one-channels",
        type=int,
        nargs="+",
        default=[32, 16],
        help="Channel sizes for the intermediate 1x1 conv stack.",
    )
    parser.add_argument(
        "--last-layer-channels",
        type=int,
        nargs="+",
        default=[64, 32, 16],
        help="Channel sizes for the final 1x1 conv stack.",
    )
    parser.add_argument(
        "--bs-size",
        type=int,
        nargs="+",
        default=[3, 3],
        help="Blind-spot size used during training.",
    )
    parser.add_argument(
        "--unet-channels",
        type=int,
        nargs="+",
        default=[64, 128, 256, 512, 1024],
        help="UNet encoder-decoder channel sizes.",
    )
    parser.add_argument(
        "--bp",
        action="store_true",
        help="Enable blind-plane mode if the checkpoint was trained with it.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help='Torch device, for example "cuda:0" or "cpu".',
    )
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


def infer_expected_input_frames(state_dict):
    enc_weight = state_dict.get("enc_layers.0.weight")
    if enc_weight is not None:
        return int(enc_weight.shape[1]) + 1

    # Two-dimensional SUPPORT skips the UNet branch, so there is no
    # enc_layers. In that case the checkpoint corresponds to a single-frame model.
    return 1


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
    return SUPPORT(
        in_channels=args.patch_size[0],
        mid_channels=args.unet_channels,
        depth=args.depth,
        blind_conv_channels=args.blind_conv_channels,
        one_by_one_channels=args.one_by_one_channels,
        last_layer_channels=args.last_layer_channels,
        bs_size=args.bs_size,
        bp=args.bp,
    ).to(device)


def get_epoch_list(epoch_start, epoch_end, epoch_step):
    if epoch_step <= 0:
        raise ValueError("epoch_step must be positive")
    if epoch_end < epoch_start:
        raise ValueError("epoch_end must be greater than or equal to epoch_start")
    return list(range(epoch_start, epoch_end + 1, epoch_step))


def main():
    args = parse_args()
    device = torch.device(args.device)

    if len(args.bs_size) == 1:
        args.bs_size = [args.bs_size[0], args.bs_size[0]]
    elif len(args.bs_size) != 2:
        raise ValueError("bs_size must have length 1 or 2")

    if args.patch_size[0] < 1:
        raise ValueError("patch_size[0] must be positive")
    if not args.patch_file.exists():
        raise FileNotFoundError(f"Patch file not found: {args.patch_file}")
    if not args.checkpoint_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {args.checkpoint_dir}")

    epochs = get_epoch_list(args.epoch_start, args.epoch_end, args.epoch_step)
    missing_checkpoints = [
        args.checkpoint_dir / f"model_{epoch}.pth"
        for epoch in epochs
        if not (args.checkpoint_dir / f"model_{epoch}.pth").exists()
    ]
    if missing_checkpoints:
        missing_text = "\n".join(str(path) for path in missing_checkpoints)
        raise FileNotFoundError(f"Missing checkpoint files:\n{missing_text}")

    reference_state_dict = load_state_dict_safely(args.checkpoint_dir / f"model_{epochs[0]}.pth", "cpu")
    expected_input_frames = infer_expected_input_frames(reference_state_dict)
    if args.patch_size[0] != expected_input_frames:
        raise ValueError(
            "Checkpoint/model mismatch: the saved model expects "
            f"{expected_input_frames} input frames, but --patch-size starts with "
            f"{args.patch_size[0]}. For this checkpoint set, use "
            f"--patch-size {expected_input_frames} {args.patch_size[1]} {args.patch_size[2]}."
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading patch: {args.patch_file}")
    print(f"Using checkpoints from: {args.checkpoint_dir}")
    print(f"Writing outputs to: {args.output_dir}")
    print(f"Epochs: {epochs}")
    print(f"Device: {device}")

    demo_tif = load_demo_tif(args.patch_file)
    print(f"Patch tensor shape: {tuple(demo_tif.shape)}")
    if demo_tif.shape[0] < args.patch_size[0]:
        raise ValueError(
            f"Patch {args.patch_file} has only {demo_tif.shape[0]} frames, but the model "
            f"expects {args.patch_size[0]} input frames."
        )

    testset = DatasetSUPPORT_test_stitch(
        demo_tif,
        patch_size=args.patch_size,
        patch_interval=args.patch_interval,
    )
    testloader = torch.utils.data.DataLoader(testset, batch_size=args.batch_size)

    model = build_model(args, device)
    patch_stem = args.patch_file.stem

    for epoch in epochs:
        model_file = args.checkpoint_dir / f"model_{epoch}.pth"
        output_file = args.output_dir / f"{patch_stem}_epoch_{epoch}.tif"

        print(f"\nRunning epoch {epoch}: {model_file}")
        state_dict = reference_state_dict if epoch == epochs[0] else load_state_dict_safely(model_file, device)
        model.load_state_dict(state_dict)

        denoised_stack = validate(testloader, model, device)
        output_stack = get_output_stack(denoised_stack, model.in_channels).astype(np.float32)
        skio.imsave(output_file, output_stack, metadata={"axes": "TYX"})
        print(f"Saved {output_file}")


if __name__ == "__main__":
    main()
