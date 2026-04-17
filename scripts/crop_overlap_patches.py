#!/usr/bin/env python3

from __future__ import annotations

import re
import shutil
from pathlib import Path

import numpy as np
from tifffile import imwrite, memmap


OUTPUT_ROOT = Path("SUPPORT_modified/data/neuron")
SOURCE_FILES = [
    OUTPUT_ROOT / "z22.2mm_e0.1s_g23dB_i150mA.tif",
    OUTPUT_ROOT / "z22.3mm_e0.1s_g23dB_i150mA.tif",
    OUTPUT_ROOT / "z22.4mm_e0.1s_g23dB_i150mA.tif",
    OUTPUT_ROOT / "z22.5mm_e0.1s_g23dB_i150mA.tif",
    OUTPUT_ROOT / "z22.6mm_e0.1s_g23dB_i150mA.tif",
]

PATCH_SHAPE = (1798, 512, 512)
OVERLAP = 12


def compute_starts(size: int, patch_size: int, overlap: int) -> list[int]:
    if patch_size > size:
        raise ValueError(f"Patch size {patch_size} exceeds dimension {size}")
    if overlap >= patch_size:
        raise ValueError(f"Overlap {overlap} must be smaller than patch size {patch_size}")

    stride = patch_size - overlap
    starts = list(range(0, size - patch_size + 1, stride))
    last_start = size - patch_size
    if not starts or starts[-1] != last_start:
        starts.append(last_start)
    return starts


def output_dir_for(source_path: Path) -> Path:
    match = re.search(r"z22\.(\d)mm", source_path.name)
    if match is None:
        raise ValueError(f"Could not infer output folder name from {source_path.name}")
    return OUTPUT_ROOT / f"22_{match.group(1)}_overlap"


def recreate_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def save_patches(source_path: Path) -> int:
    volume = memmap(source_path)
    if volume.ndim != 3:
        raise ValueError(f"Expected a 3D TIFF for {source_path}, got shape {volume.shape}")

    depth, height, width = map(int, volume.shape)
    patch_depth, patch_height, patch_width = PATCH_SHAPE
    if depth != patch_depth:
        raise ValueError(
            f"Expected depth {patch_depth} for {source_path.name}, got {depth}"
        )

    row_starts = compute_starts(height, patch_height, OVERLAP)
    col_starts = compute_starts(width, patch_width, OVERLAP)

    output_dir = output_dir_for(source_path)
    recreate_dir(output_dir)

    patch_count = 0
    print(
        f"{source_path.name}: writing {len(row_starts)} x {len(col_starts)} grid "
        f"to {output_dir}"
    )

    for row_idx, row_start in enumerate(row_starts):
        row_stop = row_start + patch_height
        for col_idx, col_start in enumerate(col_starts):
            col_stop = col_start + patch_width
            patch = np.ascontiguousarray(volume[:, row_start:row_stop, col_start:col_stop])
            output_path = output_dir / f"{row_idx}_{col_idx}.tif"
            imwrite(output_path, patch)
            patch_count += 1
        print(
            f"{source_path.name}: finished row {row_idx} "
            f"(rows {row_start}:{row_stop})"
        )

    print(f"{source_path.name}: wrote {patch_count} patches to {output_dir}")
    return patch_count


def main() -> None:
    total = 0
    for source_path in SOURCE_FILES:
        if not source_path.exists():
            raise FileNotFoundError(source_path)
        total += save_patches(source_path)
    print(f"Completed writing {total} patches across {len(SOURCE_FILES)} stacks.")


if __name__ == "__main__":
    main()
