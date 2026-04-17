import json
import textwrap
from pathlib import Path


def src(text: str):
    text = textwrap.dedent(text).strip("\n") + "\n"
    return text.splitlines(keepends=True)


def md_cell(text: str):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": src(text),
    }


def code_cell(text: str):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src(text),
    }


def build_notebook():
    cells = [
        md_cell(
            '''
            # NVLabs-style blind-spot receptive field demo

            This notebook builds a compact PyTorch model that follows the core idea from
            [NVLabs/selfsupervised-denoising](https://github.com/NVlabs/selfsupervised-denoising):

            1. rotate the input into four orientations,
            2. process every rotation with one shared directional branch,
            3. apply one straight and one diagonal shifted readout per rotation to create
               an eight-direction blind spot, and
            4. counter-rotate and fuse the aligned branches with `1x1` convolutions.

            The implementation here is intentionally compact so it is easy to reason about
            in receptive-field experiments. The main knob is `blindspot_offset`:

            - `blindspot_offset = 0` gives the classic single-pixel blind spot.
            - `blindspot_offset = 1` gives a `3x3` blind region.
            - `blindspot_offset = 2` gives a `5x5` blind region.

            The visualization helpers mirror the structure used in
            `bsnet_receptive_field_demo.ipynb`: full log-response map, centered crop, and
            an offset sweep for quick comparison.
            '''
        ),
        code_cell(
            '''
            from pathlib import Path
            import sys

            import matplotlib.pyplot as plt
            from matplotlib.patches import Rectangle
            import numpy as np
            import torch
            import torch.nn as nn
            import torch.nn.functional as F

            REPO_ROOT = Path.cwd()
            if str(REPO_ROOT) not in sys.path:
                sys.path.insert(0, str(REPO_ROOT))

            DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            MODEL_CONFIG = {
                "in_channels": 1,
                "branch_channels": 16,
                "branch_depth": 6,
                "blindspot_offset": 0,
                "head_channels": 32,
            }

            SPATIAL_SIZE = 256
            IMPULSE_AMPLITUDE = 100.0
            CROP_RADIUS = 32

            print(f"Using device: {DEVICE}")
            '''
        ),
        code_cell(
            '''
            def weights_init_normalized(module):
                if isinstance(module, nn.Conv2d):
                    torch.nn.init.constant_(module.weight, 1.0 / module.weight.numel())
                    if module.bias is not None:
                        torch.nn.init.zeros_(module.bias)


            def build_model(model_config):
                model = RotationalBlindSpotNet(**model_config).to(DEVICE)
                model.apply(weights_init_normalized)
                model.eval()
                return model


            def make_impulse_input(model, spatial_size, amplitude):
                inp = torch.zeros((1, model.in_channels, spatial_size, spatial_size), dtype=torch.float32, device=DEVICE)
                center = spatial_size // 2
                inp[0, model.in_channels // 2, center, center] = amplitude
                return inp, center


            def to_log_response_map(output_2d):
                rf = np.abs(output_2d)
                rf = np.ma.log(rf)
                rf = rf.filled(rf.min())
                rf = rf - rf.min()
                max_value = rf.max()
                if max_value > 0:
                    rf = rf / max_value
                return rf


            def center_crop(array, center, radius):
                y0, y1 = center - radius, center + radius
                x0, x1 = center - radius, center + radius
                return array[y0:y1, x0:x1]


            def add_blind_region_overlay(ax, crop_radius, blindspot_offset, color="cyan"):
                blind_size = 2 * blindspot_offset + 1
                start = crop_radius - blindspot_offset - 0.5
                ax.add_patch(
                    Rectangle(
                        (start, start),
                        blind_size,
                        blind_size,
                        fill=False,
                        edgecolor=color,
                        linewidth=1.5,
                        linestyle="--",
                    )
                )


            def plot_receptive_field(rf_map, center, crop_radius, blindspot_offset=None, title_prefix=""):
                crop = center_crop(rf_map, center, crop_radius)

                fig, axes = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)

                im0 = axes[0].imshow(rf_map, cmap="inferno", vmin=0, vmax=1, interpolation="nearest")
                axes[0].add_patch(
                    Rectangle(
                        (center - crop_radius, center - crop_radius),
                        2 * crop_radius,
                        2 * crop_radius,
                        fill=False,
                        edgecolor="white",
                        linewidth=1.5,
                    )
                )
                axes[0].set_title(f"{title_prefix}Full log response".strip())
                axes[0].axis("off")
                fig.colorbar(im0, ax=axes[0], fraction=0.046)

                im1 = axes[1].imshow(crop, cmap="inferno", vmin=0, vmax=1, interpolation="nearest")
                if blindspot_offset is not None:
                    add_blind_region_overlay(axes[1], crop_radius, blindspot_offset)
                axes[1].set_title(f"{title_prefix}Centered crop".strip())
                axes[1].axis("off")
                fig.colorbar(im1, ax=axes[1], fraction=0.046)

                plt.show()


            def plot_offset_gallery(rf_maps, center, crop_radius):
                offsets = list(rf_maps.keys())
                fig, axes = plt.subplots(1, len(offsets), figsize=(4 * len(offsets), 4), constrained_layout=True)
                if len(offsets) == 1:
                    axes = [axes]

                for ax, offset in zip(axes, offsets):
                    crop = center_crop(rf_maps[offset], center, crop_radius)
                    im = ax.imshow(crop, cmap="inferno", vmin=0, vmax=1, interpolation="nearest")
                    add_blind_region_overlay(ax, crop_radius, offset)
                    ax.set_title(f"offset={offset}\\nblind={2 * offset + 1}x{2 * offset + 1}")
                    ax.axis("off")
                    fig.colorbar(im, ax=ax, fraction=0.046)

                plt.show()


            def measure_receptive_field(model, spatial_size, amplitude):
                impulse_input, center = make_impulse_input(model, spatial_size, amplitude)
                with torch.no_grad():
                    output = model(impulse_input)[0, 0].detach().cpu().numpy()
                rf_map = to_log_response_map(output)
                return output, rf_map, center
            '''
        ),
        code_cell(
            '''
            class Shift2d(nn.Module):
                def __init__(self, dy, dx):
                    super().__init__()
                    self.dy = int(dy)
                    self.dx = int(dx)

                def forward(self, x):
                    if self.dy == 0 and self.dx == 0:
                        return x

                    height, width = x.shape[-2:]
                    if abs(self.dy) >= height or abs(self.dx) >= width:
                        return torch.zeros_like(x)

                    y0 = max(-self.dy, 0)
                    y1 = height - max(self.dy, 0)
                    x0 = max(-self.dx, 0)
                    x1 = width - max(self.dx, 0)

                    shifted = x[:, :, y0:y1, x0:x1]
                    pad = (
                        max(self.dx, 0),
                        max(-self.dx, 0),
                        max(self.dy, 0),
                        max(-self.dy, 0),
                    )
                    return F.pad(shifted, pad)


            class CausalConv2d(nn.Module):
                """A 3x3 conv that only sees the current row and rows above it."""

                def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, bias=True):
                    super().__init__()
                    if kernel_size % 2 == 0:
                        raise ValueError("kernel_size must be odd")
                    self.kernel_size = int(kernel_size)
                    self.dilation = int(dilation)
                    radius = (self.kernel_size // 2) * self.dilation
                    self.pad = (radius, radius, (self.kernel_size - 1) * self.dilation, 0)
                    self.conv = nn.Conv2d(
                        in_channels,
                        out_channels,
                        kernel_size=self.kernel_size,
                        stride=1,
                        padding=0,
                        dilation=self.dilation,
                        bias=bias,
                    )

                def forward(self, x):
                    return self.conv(F.pad(x, self.pad))


            class DirectionalBlindBranch(nn.Module):
                def __init__(self, in_channels=1, hidden_channels=16, depth=6, shift_offsets=((1, 0),)):
                    super().__init__()
                    if depth < 1:
                        raise ValueError("depth must be at least 1")
                    if len(shift_offsets) < 1:
                        raise ValueError("shift_offsets must contain at least one offset")

                    layers = []
                    c_in = in_channels
                    for _ in range(depth):
                        layers.append(CausalConv2d(c_in, hidden_channels, kernel_size=3, bias=True))
                        layers.append(nn.ReLU())
                        c_in = hidden_channels
                    self.features = nn.Sequential(*layers)
                    self.shift_offsets = [tuple(int(v) for v in offset) for offset in shift_offsets]
                    self.shifts = nn.ModuleList([Shift2d(dy, dx) for dy, dx in self.shift_offsets])
                    self.readout = nn.Sequential(
                        nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1, padding=0, bias=True),
                        nn.ReLU(),
                    )

                def forward(self, x):
                    x = self.features(x)
                    return [self.readout(shift(x)) for shift in self.shifts]


            class RotationalBlindSpotNet(nn.Module):
                """Compact eight-direction blind-spot model with a tunable offset.

                The shared directional branch is evaluated on four input rotations. For
                each rotation, one straight shifted readout and one diagonal shifted
                readout are produced, then counter-rotated and fused. That yields eight
                aligned directional branches in total.
                """

                def __init__(self, in_channels=1, branch_channels=16, branch_depth=6, blindspot_offset=0, head_channels=32):
                    super().__init__()
                    if blindspot_offset < 0:
                        raise ValueError("blindspot_offset must be non-negative")
                    self.in_channels = int(in_channels)
                    self.blindspot_offset = int(blindspot_offset)
                    self.expected_blind_region = [2 * self.blindspot_offset + 1, 2 * self.blindspot_offset + 1]
                    step = self.blindspot_offset + 1
                    self.canonical_shift_offsets = [(step, 0), (step, step)]
                    self.total_directions = 4 * len(self.canonical_shift_offsets)
                    self.branch = DirectionalBlindBranch(
                        in_channels=self.in_channels,
                        hidden_channels=int(branch_channels),
                        depth=int(branch_depth),
                        shift_offsets=self.canonical_shift_offsets,
                    )
                    self.fusion = nn.Sequential(
                        nn.Conv2d(int(branch_channels) * self.total_directions, int(head_channels), kernel_size=1, padding=0, bias=True),
                        nn.ReLU(),
                        nn.Conv2d(int(head_channels), 1, kernel_size=1, padding=0, bias=True),
                    )

                @staticmethod
                def _stack_rotations(x):
                    return torch.cat([torch.rot90(x, k, dims=(-2, -1)) for k in range(4)], dim=0)

                @staticmethod
                def _unstack_rotations(x):
                    rotated_batches = torch.chunk(x, 4, dim=0)
                    return torch.cat(
                        [torch.rot90(batch, -k, dims=(-2, -1)) for k, batch in enumerate(rotated_batches)],
                        dim=1,
                    )

                def forward(self, x):
                    rotated = self._stack_rotations(x)
                    branch_feature_groups = self.branch(rotated)
                    aligned = torch.cat(
                        [self._unstack_rotations(branch_features) for branch_features in branch_feature_groups],
                        dim=1,
                    )
                    return self.fusion(aligned)
            '''
        ),
        code_cell(
            '''
            model = build_model(MODEL_CONFIG)
            output, rf_map, center = measure_receptive_field(model, SPATIAL_SIZE, IMPULSE_AMPLITUDE)

            print(f"Model config: {MODEL_CONFIG}")
            print(f"Expected blind region: {model.expected_blind_region}")
            print(f"Canonical shift offsets: {model.canonical_shift_offsets}")
            print(f"Total directional branches: {model.total_directions}")
            print(f"Output shape: {output.shape}")
            print(f"Center pixel response: {output[center, center]}")
            print(f"Max response: {output.max()}")

            plot_receptive_field(
                rf_map,
                center,
                CROP_RADIUS,
                blindspot_offset=model.blindspot_offset,
                title_prefix=f"offset={model.blindspot_offset} | ",
            )
            '''
        ),
        code_cell(
            '''
            OFFSET_SWEEP = [0, 1, 2, 3]

            offset_rf_maps = {}
            offset_summaries = []

            for offset in OFFSET_SWEEP:
                model_config = dict(MODEL_CONFIG)
                model_config["blindspot_offset"] = offset
                model = build_model(model_config)
                output, rf_map, center = measure_receptive_field(model, SPATIAL_SIZE, IMPULSE_AMPLITUDE)
                offset_rf_maps[offset] = rf_map

                summary = {
                    "offset": offset,
                    "blind_region": tuple(model.expected_blind_region),
                    "canonical_shift_offsets": tuple(model.canonical_shift_offsets),
                    "total_directions": int(model.total_directions),
                    "center_response": float(output[center, center]),
                    "max_response": float(output.max()),
                }
                offset_summaries.append(summary)
                print(summary)

            plot_offset_gallery(offset_rf_maps, center, CROP_RADIUS)
            offset_summaries
            '''
        ),
    ]

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "env",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.11.13",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main():
    notebook = build_notebook()
    output_path = Path("nvlabs_shift_blindspot_receptive_field_demo.ipynb")
    output_path.write_text(json.dumps(notebook, indent=2))
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
