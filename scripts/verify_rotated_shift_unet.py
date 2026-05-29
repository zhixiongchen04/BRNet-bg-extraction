import sys
from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model.rotated_shift_unet import RotatedShiftedUNet


def init_positive_average(module):
    if isinstance(module, nn.Conv2d):
        nn.init.constant_(module.weight, 1.0 / module.weight.numel())
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def check_shape_contract():
    cases = [
        ((2, 1, 64, 64), 1),
        ((2, 3, 65, 67), 1),
        ((1, 3, 31, 29), 3),
    ]

    for shape, out_channels in cases:
        x = torch.randn(*shape)
        model = RotatedShiftedUNet(
            in_channels=shape[1],
            num_output_components=out_channels,
            unet_channels=(96, 96),
            final_shift_rows=2,
        )
        features = model.extract_directional_features(x)
        output = model(x)

        expected_features = (shape[0], 384, shape[2], shape[3])
        expected_output = (shape[0], out_channels, shape[2], shape[3])
        assert features.shape == expected_features, (features.shape, expected_features)
        assert output.shape == expected_output, (output.shape, expected_output)

    print("shape contract: pass")


def response_at(model, dy, dx, size=33):
    cy = cx = size // 2
    x = torch.zeros(1, 1, size, size)
    x[0, 0, cy + dy, cx + dx] = 100.0
    with torch.no_grad():
        return model(x)[0, 0, cy, cx].item()


def check_blind_region_contract():
    for offset in (0, 1, 2):
        model = RotatedShiftedUNet(
            in_channels=1,
            num_output_components=1,
            unet_channels=(96, 96),
            blind_region_offset=offset,
        )
        model.apply(init_positive_average)
        model.eval()

        shift = offset + 1
        expected_size = 2 * offset + 1
        assert model.blind_region_offset == offset
        assert model.final_shift_rows == shift
        assert model.blind_region_size == expected_size

        radius = shift + 2
        responses = {}
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                responses[(dy, dx)] = response_at(model, dy, dx)

        max_response = max(responses.values())
        threshold = max_response * 1e-8
        hidden = {coord for coord, value in responses.items() if value <= threshold}
        expected_hidden = {
            (dy, dx)
            for dy in range(-(shift - 1), shift)
            for dx in range(-(shift - 1), shift)
        }
        assert expected_hidden.issubset(hidden), expected_hidden - hidden

        visible_probes = [(0, shift), (shift, 0), (0, -shift), (-shift, 0)]
        for probe in visible_probes:
            assert responses[probe] > threshold, (offset, probe, responses[probe], threshold)

        print(f"blind region offset={offset}: pass ({expected_size}x{expected_size})")


def main():
    check_shape_contract()
    check_blind_region_contract()


if __name__ == "__main__":
    main()
