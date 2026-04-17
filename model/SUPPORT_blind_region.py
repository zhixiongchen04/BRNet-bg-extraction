import torch
import torch.nn as nn
import torch.nn.functional as F

from model.SUPPORT import SUPPORT


class ShiftDown2d(nn.Module):
    def __init__(self, pixels):
        super().__init__()
        self.pixels = int(pixels)
        if self.pixels < 0:
            raise ValueError("pixels must be non-negative")

    def forward(self, x):
        if self.pixels == 0:
            return x
        if self.pixels >= x.shape[-2]:
            return torch.zeros_like(x)
        return F.pad(x[:, :, :-self.pixels, :], (0, 0, self.pixels, 0))


class CausalConv2d(nn.Module):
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


class DirectionalBlindRegionBranch(nn.Module):
    def __init__(self, in_channels=1, hidden_channels=64, depth=5, blind_region_offset=1):
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be at least 1")
        if blind_region_offset < 0:
            raise ValueError("blind_region_offset must be non-negative")

        layers = []
        current_channels = in_channels
        for _ in range(depth):
            layers.append(CausalConv2d(current_channels, hidden_channels, kernel_size=3, bias=True))
            layers.append(nn.ReLU())
            current_channels = hidden_channels

        self.features = nn.Sequential(*layers)
        self.shift = ShiftDown2d(blind_region_offset + 1)

    def forward(self, x):
        x = self.features(x)
        x = self.shift(x)
        return x


class SUPPORTBlindRegion(SUPPORT):
    """
    SUPPORT variant that replaces the center-frame blind-spot stack with a
    rotation-based blind-region branch.

    By default the surrounding-frame U-Net branch is disabled so the model is a
    true branch-only ablation. Set ``use_unet_branch=True`` to restore the
    original SUPPORT fusion path.
    """

    def __init__(self, *args, blind_region_offset=1, use_unet_branch=False, **kwargs):
        self.blind_region_offset = int(blind_region_offset)
        if self.blind_region_offset < 0:
            raise ValueError("blind_region_offset must be non-negative")
        self.blind_region_size = [2 * self.blind_region_offset + 1, 2 * self.blind_region_offset + 1]
        self.use_unet_branch = bool(use_unet_branch)
        super().__init__(*args, **kwargs)
        if not self.use_unet_branch:
            self._remove_unet_branch()
            self._rebuild_last_layers_for_branch_only()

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

    def _gen_bsnet(self):
        self.depth3x3 = self.depth
        self.depth5x5 = max(self.depth - 2, 0)
        self.scalars_3x3 = nn.ParameterList()
        self.scalars_5x5 = nn.ParameterList()

        self.blind_region_branch = DirectionalBlindRegionBranch(
            in_channels=1,
            hidden_channels=self.blind_conv_channels,
            depth=self.depth,
            blind_region_offset=self.blind_region_offset,
        )
        self.blind_region_fusion = nn.Sequential(
            nn.Conv2d(self.blind_conv_channels * 4, self.blind_conv_channels, kernel_size=1, padding=0, bias=True),
            nn.ReLU(),
            nn.Conv2d(self.blind_conv_channels, self.one_by_one_channels[-1], kernel_size=1, padding=0, bias=True),
            nn.ReLU(),
        )

    def forward_bsnet(self, x, unet_out):
        del unet_out

        rotated = self._stack_rotations(x)
        branch_features = self.blind_region_branch(rotated)
        aligned = self._unstack_rotations(branch_features)
        return self.blind_region_fusion(aligned)

    def _remove_unet_branch(self):
        for module_name in ("enc_layers", "dec_layers", "unet_1_convs"):
            if hasattr(self, module_name):
                delattr(self, module_name)

    def _rebuild_last_layers_for_branch_only(self):
        last_layers = []
        for idx, channels in enumerate(self.last_layer_channels):
            if idx == 0:
                in_channels = self.one_by_one_channels[-1]
            else:
                in_channels = self.last_layer_channels[idx - 1]
            last_layers.append(nn.Conv2d(in_channels, channels, kernel_size=1, padding=0))
        last_layers.append(nn.Conv2d(self.last_layer_channels[-1], self.out_channels, kernel_size=1, padding=0))
        self.last_layers = nn.ModuleList(last_layers)

    def forward(self, x):
        if self.use_unet_branch:
            return super().forward(x)

        bsnet_in = torch.unsqueeze(x[:, self.in_channels // 2, :, :], dim=1)
        x = self.forward_bsnet(bsnet_in, None)

        for idx, layer in enumerate(self.last_layers):
            if idx != len(self.last_layers) - 1:
                x = self.relu(layer(x))
            else:
                x = layer(x)

        return x
