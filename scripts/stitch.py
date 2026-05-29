#!/usr/bin/env python3

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "results" / "stack_fov_overlap" / "22_4_official"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "results" / "stack_fov_overlap" / "22_4_stitched_official.tif"

DEFAULT_OVERLAP = 12
DEFAULT_TILE_SIZE = 512
DEFAULT_FINAL_WIDTH = 4000
DEFAULT_FINAL_HEIGHT = 3000
DEFAULT_EXPECTED_DEPTH = 1788

TILE_NAME_PATTERN = re.compile(r"(?P<row>\d+)_(?P<col>\d+)\.tif$", re.IGNORECASE)


@dataclass(frozen=True)
class TileSpec:
    row: int
    col: int
    path: Path
    start_y: int
    start_x: int
    volume: np.ndarray
    weight: np.ndarray


def compute_starts(size: int, patch_size: int, overlap: int) -> list[int]:
    if patch_size > size:
        raise ValueError(f"Patch size {patch_size} exceeds dimension {size}")
    if overlap >= patch_size:
        raise ValueError(f"Overlap {overlap} must be smaller than patch size {patch_size}")

    # Match crop_overlap_patches.py: keep the nominal overlap for the regular grid,
    # then append the final start so the stitched canvas reaches the exact boundary.
    stride = patch_size - overlap
    starts = list(range(0, size - patch_size + 1, stride))
    last_start = size - patch_size
    if not starts or starts[-1] != last_start:
        starts.append(last_start)
    return starts


def parse_tile_paths(input_dir: Path) -> dict[tuple[int, int], Path]:
    if not input_dir.exists():
        raise FileNotFoundError(input_dir)

    tile_paths: dict[tuple[int, int], Path] = {}
    for path in sorted(input_dir.iterdir()):
        if not path.is_file():
            continue
        match = TILE_NAME_PATTERN.fullmatch(path.name)
        if match is None:
            continue

        tile_index = (int(match.group("row")), int(match.group("col")))
        if tile_index in tile_paths:
            raise ValueError(f"Duplicate tile index {tile_index} in {input_dir}")
        tile_paths[tile_index] = path

    if not tile_paths:
        raise ValueError(f"No tiles named <row>_<col>.tif found in {input_dir}")
    return tile_paths


def overlap_with_previous(starts: list[int], tile_size: int, index: int) -> int:
    if index == 0:
        return 0
    overlap = starts[index - 1] + tile_size - starts[index]
    return max(0, overlap)


def overlap_with_next(starts: list[int], tile_size: int, index: int) -> int:
    if index == len(starts) - 1:
        return 0
    overlap = starts[index] + tile_size - starts[index + 1]
    return max(0, overlap)


def build_blend_vector(length: int, overlap_before: int, overlap_after: int) -> np.ndarray:
    weights = np.ones(length, dtype=np.float32)

    if overlap_before:
        weights[:overlap_before] = np.linspace(
            0.0,
            1.0,
            num=overlap_before,
            endpoint=True,
            dtype=np.float32,
        )
    if overlap_after:
        fade_out = np.linspace(
            1.0,
            0.0,
            num=overlap_after,
            endpoint=True,
            dtype=np.float32,
        )
        weights[-overlap_after:] = np.minimum(weights[-overlap_after:], fade_out)

    return weights


def build_tile_weight(
    row: int,
    col: int,
    row_starts: list[int],
    col_starts: list[int],
    tile_height: int,
    tile_width: int,
) -> np.ndarray:
    y_weight = build_blend_vector(
        tile_height,
        overlap_with_previous(row_starts, tile_height, row),
        overlap_with_next(row_starts, tile_height, row),
    )
    x_weight = build_blend_vector(
        tile_width,
        overlap_with_previous(col_starts, tile_width, col),
        overlap_with_next(col_starts, tile_width, col),
    )
    return y_weight[:, None] * x_weight[None, :]


def load_tiles(
    input_dir: Path,
    final_height: int,
    final_width: int,
    overlap: int,
    expected_depth: int | None,
) -> tuple[list[TileSpec], int, int, int, np.dtype]:
    tile_paths = parse_tile_paths(input_dir)
    first_path = next(iter(sorted(tile_paths.values())))
    first_volume = tifffile.memmap(first_path)
    if first_volume.ndim != 3:
        raise ValueError(f"Expected 3D TIFF tiles, got shape {first_volume.shape} from {first_path}")

    depth, tile_height, tile_width = map(int, first_volume.shape)
    if tile_height != DEFAULT_TILE_SIZE or tile_width != DEFAULT_TILE_SIZE:
        raise ValueError(
            f"Expected tile size ({DEFAULT_TILE_SIZE}, {DEFAULT_TILE_SIZE}), "
            f"got ({tile_height}, {tile_width})"
        )
    if expected_depth is not None and depth != expected_depth:
        raise ValueError(f"Expected depth {expected_depth}, got {depth}")

    row_starts = compute_starts(final_height, tile_height, overlap)
    col_starts = compute_starts(final_width, tile_width, overlap)

    expected_grid = {(row, col) for row in range(len(row_starts)) for col in range(len(col_starts))}
    actual_grid = set(tile_paths)
    missing_tiles = sorted(expected_grid - actual_grid)
    extra_tiles = sorted(actual_grid - expected_grid)
    if missing_tiles or extra_tiles:
        problems: list[str] = []
        if missing_tiles:
            problems.append(f"missing tiles: {missing_tiles}")
        if extra_tiles:
            problems.append(f"unexpected tiles: {extra_tiles}")
        raise ValueError("; ".join(problems))

    tiles: list[TileSpec] = []
    for row, start_y in enumerate(row_starts):
        for col, start_x in enumerate(col_starts):
            path = tile_paths[(row, col)]
            volume = tifffile.memmap(path)
            if volume.shape != first_volume.shape:
                raise ValueError(
                    f"Tile {path.name} has shape {volume.shape}, expected {first_volume.shape}"
                )

            weight = build_tile_weight(row, col, row_starts, col_starts, tile_height, tile_width)
            tiles.append(
                TileSpec(
                    row=row,
                    col=col,
                    path=path,
                    start_y=start_y,
                    start_x=start_x,
                    volume=volume,
                    weight=weight,
                )
            )

    return tiles, depth, tile_height, tile_width, first_volume.dtype


def build_weight_sum(
    tiles: list[TileSpec],
    final_height: int,
    final_width: int,
    tile_height: int,
    tile_width: int,
) -> np.ndarray:
    weight_sum = np.zeros((final_height, final_width), dtype=np.float32)
    for tile in tiles:
        weight_sum[
            tile.start_y : tile.start_y + tile_height,
            tile.start_x : tile.start_x + tile_width,
        ] += tile.weight

    if np.any(weight_sum <= 0):
        raise RuntimeError("Some pixels were not covered by any tile.")
    return weight_sum


def create_output_volume(
    output_path: Path,
    depth: int,
    final_height: int,
    final_width: int,
    dtype: np.dtype,
    overwrite: bool,
) -> np.ndarray:
    if output_path.exists():
        if not overwrite:
            raise FileExistsError(
                f"{output_path} already exists. Pass --overwrite to replace it."
            )
        output_path.unlink()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    return tifffile.memmap(
        output_path,
        shape=(depth, final_height, final_width),
        dtype=dtype,
        bigtiff=True,
        metadata={"axes": "TYX"},
    )


def stitch_tiles(
    tiles: list[TileSpec],
    output_path: Path,
    depth: int,
    final_height: int,
    final_width: int,
    tile_height: int,
    tile_width: int,
    output_dtype: np.dtype,
    overwrite: bool,
) -> None:
    weight_sum = build_weight_sum(tiles, final_height, final_width, tile_height, tile_width)
    output_volume = create_output_volume(
        output_path,
        depth,
        final_height,
        final_width,
        output_dtype,
        overwrite=overwrite,
    )

    print(
        f"Stitching {len(tiles)} tiles into {output_path} "
        f"with canvas (depth={depth}, height={final_height}, width={final_width})"
    )

    for frame_index in range(depth):
        numerator = np.zeros((final_height, final_width), dtype=np.float32)
        for tile in tiles:
            tile_frame = np.asarray(tile.volume[frame_index], dtype=np.float32)
            numerator[
                tile.start_y : tile.start_y + tile_height,
                tile.start_x : tile.start_x + tile_width,
            ] += tile_frame * tile.weight

        blended_frame = numerator / weight_sum
        if np.issubdtype(output_dtype, np.integer):
            blended_frame = np.rint(blended_frame)
        output_volume[frame_index] = blended_frame.astype(output_dtype, copy=False)

        if (frame_index + 1) % 50 == 0 or frame_index == 0 or frame_index == depth - 1:
            print(f"Finished frame {frame_index + 1}/{depth}")

    output_volume.flush()
    print(f"Saved stitched stack to {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stitch a grid of overlapping TIFF tiles with alpha blending. "
            "The output TIFF is stored in TYX order, so the requested spatial "
            "extent 4000 x 3000 (width x height) becomes shape (T, 3000, 4000)."
        )
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    parser.add_argument("--width", type=int, default=DEFAULT_FINAL_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_FINAL_HEIGHT)
    parser.add_argument("--expected-depth", type=int, default=DEFAULT_EXPECTED_DEPTH)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tiles, depth, tile_height, tile_width, output_dtype = load_tiles(
        input_dir=args.input_dir,
        final_height=args.height,
        final_width=args.width,
        overlap=args.overlap,
        expected_depth=args.expected_depth,
    )
    stitch_tiles(
        tiles=tiles,
        output_path=args.output_path,
        depth=depth,
        final_height=args.height,
        final_width=args.width,
        tile_height=tile_height,
        tile_width=tile_width,
        output_dtype=output_dtype,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
