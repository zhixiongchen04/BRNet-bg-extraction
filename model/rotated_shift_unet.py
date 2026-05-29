import torch
import torch.nn as nn
import torch.nn.functional as F


def shift_down(x, rows):
    rows = int(rows)
    if rows <= 0:
        return x
    if rows >= x.shape[-2]:
        return torch.zeros_like(x)
    return F.pad(x[:, :, :-rows, :], (0, 0, rows, 0))


class ShiftedConv2d(nn.Module):
    """Convolution whose vertical padding keeps the directional branch causal."""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, bias=True):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd")
        self.kernel_size = int(kernel_size)
        self.horizontal_padding = self.kernel_size // 2
        self.vertical_padding = self.kernel_size - 1
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=self.kernel_size,
            stride=stride,
            padding=0,
            bias=bias,
        )

    def forward(self, x):
        x = F.pad(
            x,
            (
                self.horizontal_padding,
                self.horizontal_padding,
                self.vertical_padding,
                0,
            ),
        )
        return self.conv(x)


class ShiftedConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layers = nn.Sequential(
            ShiftedConv2d(in_channels, out_channels, kernel_size=3),
            nn.ReLU(inplace=True),
            ShiftedConv2d(out_channels, out_channels, kernel_size=3),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.layers(x)


class ShiftedDownsample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layers = nn.Sequential(
            ShiftedConv2d(in_channels, out_channels, kernel_size=3, stride=2),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.layers(x)


class SharedShiftedUNet(nn.Module):
    def __init__(self, in_channels=1, channels=(96, 128, 192, 256), out_channels=96):
        super().__init__()
        if len(channels) < 2:
            raise ValueError("channels must contain at least two entries")

        self.stem = ShiftedConvBlock(in_channels, channels[0])

        self.down_blocks = nn.ModuleList()
        for idx in range(1, len(channels)):
            self.down_blocks.append(ShiftedDownsample(channels[idx - 1], channels[idx]))

        self.up_blocks = nn.ModuleList()
        for idx in range(len(channels) - 1, 0, -1):
            self.up_blocks.append(ShiftedConvBlock(channels[idx] + channels[idx - 1], channels[idx - 1]))

        self.out = nn.Sequential(
            nn.Conv2d(channels[0], out_channels, kernel_size=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        skips = []
        x = self.stem(x)
        skips.append(x)

        for down in self.down_blocks:
            x = down(x)
            skips.append(x)

        for idx, up in enumerate(self.up_blocks):
            skip = skips[-idx - 2]
            x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
            x = torch.cat([x, skip], dim=1)
            x = up(x)

        return self.out(x)


class RotatedShiftedUNet(nn.Module):
    """
    Four-rotation shifted U-Net blind-spot model.

    The shared U-Net is directional: each shifted convolution only uses the
    current row and rows above it in that rotation. The final downward shift
    makes row `y` consume features from row `y - final_shift_rows`, hiding the
    current row and a tunable number of adjacent rows before counter-rotation.
    After four-direction fusion, this produces a square blind region of
    `2 * blind_region_offset + 1` pixels around each output location, where
    `final_shift_rows = blind_region_offset + 1`.
    """

    def __init__(
        self,
        in_channels=1,
        num_output_components=1,
        unet_channels=(96, 128, 192, 256),
        branch_feature_channels=96,
        final_shift_rows=1,
        blind_region_offset=None,
        fusion_channels=(384, 96),
    ):
        super().__init__()
        if blind_region_offset is not None:
            if blind_region_offset < 0:
                raise ValueError("blind_region_offset must be >= 0")
            final_shift_rows = int(blind_region_offset) + 1
        if branch_feature_channels * 4 != 384:
            raise ValueError("branch_feature_channels must be 96 so concatenated features are [N, 384, H, W]")
        if final_shift_rows < 1:
            raise ValueError("final_shift_rows must be >= 1 to keep the current pixel row invisible")

        self.in_channels = int(in_channels)
        self.num_output_components = int(num_output_components)
        self.branch_feature_channels = int(branch_feature_channels)
        self.final_shift_rows = int(final_shift_rows)

        self.shared_unet = SharedShiftedUNet(
            in_channels=self.in_channels,
            channels=tuple(unet_channels),
            out_channels=self.branch_feature_channels,
        )

        fusion_layers = []
        current_channels = 4 * self.branch_feature_channels
        for channels in fusion_channels:
            fusion_layers.append(nn.Conv2d(current_channels, int(channels), kernel_size=1))
            fusion_layers.append(nn.ReLU(inplace=True))
            current_channels = int(channels)
        fusion_layers.append(nn.Conv2d(current_channels, self.num_output_components, kernel_size=1))
        self.fusion = nn.Sequential(*fusion_layers)

    @property
    def blind_region_size(self):
        return 2 * self.blind_region_offset + 1

    @property
    def blind_region_offset(self):
        return self.final_shift_rows - 1

    @staticmethod
    def _rotations(x):
        return [torch.rot90(x, k=k, dims=(-2, -1)) for k in range(4)]

    @staticmethod
    def _counter_rotate(features):
        return [torch.rot90(feature, k=-k, dims=(-2, -1)) for k, feature in enumerate(features)]

    @staticmethod
    def _pad_to_square(x):
        height, width = x.shape[-2:]
        side = max(height, width)
        if height == side and width == side:
            return x, height, width
        return F.pad(x, (0, side - width, 0, side - height)), height, width

    def extract_directional_features(self, x):
        x, height, width = self._pad_to_square(x)
        rotated = self._rotations(x)
        rotated_batch = torch.cat(rotated, dim=0)
        features = self.shared_unet(rotated_batch)
        features = shift_down(features, self.final_shift_rows)
        feature_groups = torch.chunk(features, chunks=4, dim=0)
        aligned = self._counter_rotate(feature_groups)
        features = torch.cat(aligned, dim=1)
        return features[:, :, :height, :width]

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError(f"Expected input shape [N, C, H, W], got {tuple(x.shape)}")
        features = self.extract_directional_features(x)
        return self.fusion(features)


if __name__ == "__main__":
    model = RotatedShiftedUNet(in_channels=1, num_output_components=1)
    inp = torch.randn(2, 1, 64, 64)
    out = model(inp)
    print(out.shape)
