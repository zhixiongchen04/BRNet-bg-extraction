# Self-Supervised Denoising + Background Extraction

`BRNet-bg-extraction` is a research-oriented fork of the original SUPPORT codebase for self-supervised denoising and background-estimation experiments on neural imaging data. It keeps the original SUPPORT baseline, but the current blind-region path has moved to a four-rotation shifted U-Net implementation inspired by Laine et al., *High-Quality Self-Supervised Deep Image Denoising*.

For neuron imaging applications, the intended workflow is to first use SUPPORT to denoise the raw captured video, then use the denoised video as input for BRNet background extraction. Neuron-only video can be obtained by subtracting the extracted background from the denoised video.

If you use the original SUPPORT baseline, cite the SUPPORT paper. If you use the rotated-shift blind-region model, cite both SUPPORT and the NVIDIA blind-spot denoising paper.

## Scientific Lineage

### Original SUPPORT

- Original repository: <https://github.com/NICALab/SUPPORT>
- Original paper: <https://www.nature.com/articles/s41592-023-02005-8>

The baseline SUPPORT workflow remains in this repository:

- model: `model/SUPPORT.py`
- training: `src/train.py`
- inference: `src/test.py`

### NVIDIA Blind-Spot Denoising

- Paper: *High-Quality Self-Supervised Deep Image Denoising*
- Research page: <https://research.nvidia.com/publication/2019-12_high-quality-self-supervised-deep-image-denoising>
- Official repository: <https://github.com/NVlabs/selfsupervised-denoising>

The current BRNet-style workflow uses the same broad idea of rotation-based directional processing and shifted receptive fields so each output pixel is predicted from surrounding context instead of the center pixel itself.

## Current Components

### Original SUPPORT Baseline

- `model/SUPPORT.py`
- `src/train.py`
- `src/test.py`
- `scripts/infer_patch_different_epochs.py`

The baseline training defaults were adjusted for recent experiments:

- patch size: `[7, 128, 128]`
- patch interval: `[1, 32, 32]`
- blind-spot size: `[1, 1]`
- U-Net channels: `[96, 192, 384, 768, 1536]`
- checkpoints are written under `results/saved_models/lr_<learning-rate>/`

### Rotated-Shift Blind-Region U-Net

- model: `model/rotated_shift_unet.py`
- training: `src/train_rotated_shift_unet.py`
- inference: `src/test_rotated_shift_unet.py`
- contract checks: `scripts/verify_rotated_shift_unet.py`
- convenience launcher: `scripts/train_rotated_shift_unet_10_epochs.sh`
- cluster launcher: `train_rotated_shift_unet_10_epochs.qsub`
- receptive-field notebook: `rotated_shift_unet_receptive_field.ipynb`

The older `model/SUPPORT_blind_region.py` and `src/train_blind_region.py` implementation has been removed. Use the rotated-shift U-Net path for current blind-region experiments. `src/test_blind_region_overlap.py` belongs to the removed path and is retained only as historical context, not as a maintained inference entrypoint.

### Utilities

- multi-checkpoint inference: `scripts/infer_patch_different_epochs.py`
- training-log plotting: `scripts/plot_training_losses.py`
- trace viewer generation: `scripts/generate_trace_viewer.py`
- patch stitching: `scripts/stitch.py`
- receptive-field notebook generation: `scripts/generate_nvlabs_blindspot_notebook.py`
- receptive-field notebooks: `nvlabs_shift_blindspot_receptive_field_demo.ipynb`, `rotated_shift_unet_receptive_field.ipynb`

## Environment

Use a Python environment with the scientific and PyTorch dependencies required by the scripts:

- `torch`
- `numpy`
- `scipy`
- `scikit-image`
- `tifffile`
- `tqdm`
- `zarr`
- `tensorboard`
- `matplotlib`

Example:

```bash
conda create -n brnet python=3.11
conda activate brnet
pip install torch numpy scipy scikit-image tifffile tqdm zarr tensorboard matplotlib
```

Install the PyTorch build that matches your CUDA driver if you plan to train on GPU.
The optional original SUPPORT GUI also needs `PyQt5` and `Pillow`.

## Original SUPPORT Workflow

Train:

```bash
python -m src.train \
  --exp_name mytest \
  --noisy_data ./data/sample_data.tif \
  --n_epochs 11 \
  --checkpoint_interval -1 \
  --input_frames 7 \
  --results_dir results
```

Outputs:

- checkpoints: `results/saved_models/lr_5e-4/model_<epoch>.pth`
- optimizer states: `results/saved_models/lr_5e-4/optimizer_<epoch>.pth`
- per-batch loss CSV: `results/logs/<exp_name>_batch_losses.csv`
- TensorBoard logs under the configured results directory

Run baseline inference:

```bash
python -m src.test
```

`src/test.py` still uses internal path variables near the bottom of the file, so edit those paths before running custom inference.

## Rotated-Shift U-Net Workflow

### Model Behavior

`RotatedShiftedUNet` applies a shared shifted U-Net to four rotations of the input, shifts each directional feature map, counter-rotates the features, concatenates all four directions, and fuses them with 1x1 convolutions.

Blind-region size is controlled by:

```text
blind_region_size = 2 * blind_region_offset + 1
final_shift_rows = blind_region_offset + 1
```

Examples:

- `--blind-region-offset 0` gives a `1 x 1` blind region
- `--blind-region-offset 1` gives a `3 x 3` blind region
- `--blind-region-offset 5` gives an `11 x 11` blind region

Training uses a full-frame self-supervised reconstruction objective:

- L1 reconstruction loss
- L2 reconstruction loss
- final loss: `0.5 * (L1 + L2)`

### Verify the Model Contract

```bash
python scripts/verify_rotated_shift_unet.py
```

This checks output shapes, feature shapes, and the hidden blind-region response for several offsets.

### Train

```bash
python -m src.train_rotated_shift_unet \
  --noisy-data results/stack_fov_overlap/22_4/4_6.tif \
  --results-dir results/rotated_shift_unet_10ep \
  --exp-name offset1_3x3 \
  --n-epochs 10 \
  --patch-size 1 128 128 \
  --patch-interval 1 64 64 \
  --batch-size 16 \
  --unet-channels 96 128 192 256 \
  --blind-region-offset 1 \
  --lr 5e-4 \
  --checkpoint-interval 1 \
  --checkpoint-interval-batch -1
```

Outputs:

- checkpoints: `results/rotated_shift_unet_10ep/offset1_3x3/model_<epoch>.pth`
- optimizer states: `results/rotated_shift_unet_10ep/offset1_3x3/optimizer_<epoch>.pth`
- per-batch loss CSV: `results/rotated_shift_unet_10ep/logs/offset1_3x3_batch_losses.csv`
- TensorBoard logs: `results/rotated_shift_unet_10ep/tsboard/offset1_3x3/`

The helper script runs the same 10-epoch configuration:

```bash
./scripts/train_rotated_shift_unet_10_epochs.sh
```

The helper script can be configured with environment variables: `TRAIN_DATA`, `RESULTS_DIR`, `EXP_NAME`, `BLIND_REGION_OFFSET`, `N_CPU`, and `DEVICE_CPU_FLAG`.
The documented command disables per-batch checkpoints with `--checkpoint-interval-batch -1`; leaving the default value saves batch checkpoints every 10000 batches, including batch 0.

The qsub launcher mirrors this setup for the cluster:

```bash
qsub train_rotated_shift_unet_10_epochs.qsub
```

### Inference

```bash
python -m src.test_rotated_shift_unet \
  --model-file results/rotated_shift_unet_10ep/offset1_3x3/model_9.pth \
  --test-dir results/stack_fov_overlap/22_4/4_6.tif \
  --output-dir results/rotated_shift_unet_10ep/inference \
  --patch-size 1 128 128 \
  --patch-interval 1 64 64 \
  --blind-region-offset 1 \
  --device cuda:0
```

The inference script accepts either one TIFF file or a directory of TIFF files. It infers input channels, output channels, and U-Net channel sizes from the checkpoint when possible, but the blind-region offset is not stored in the checkpoint, so pass the same `--blind-region-offset` used during training.

Example output:

```text
results/rotated_shift_unet_10ep/inference/post_denoised_4_6.tif
```

## Trace Viewer

Generate an interactive HTML trace viewer:

```bash
python scripts/generate_trace_viewer.py --input traces.xlsx
```

By default this writes `traces_viewer.html`. The viewer renders each trace with its own y-axis range and synchronized hover markers across panels.

## Patch Stitching

`scripts/stitch.py` stitches overlap-cropped FOV tiles. Its current defaults read tiles from `results/stack_fov_overlap/22_4_official/` and write `results/stack_fov_overlap/22_4_stitched_official.tif`.

## Data and Outputs

Large local datasets, TIFF stacks, checkpoints, and experiment outputs are intentionally ignored by Git. Keep them under paths such as `data/`, `results/`, and `result/`, and commit only source code, documentation, notebooks, and small reproducible assets.

## Acknowledgment and Citation

This repository owes its baseline denoising workflow and engineering structure to the original SUPPORT project. The current rotated-shift blind-region path is scientifically indebted to the blind-spot denoising framework introduced by Laine et al.

### Cite the Original SUPPORT Paper

```bibtex
@article{eom2023statistically,
  title={Statistically unbiased prediction enables accurate denoising of voltage imaging data},
  author={Eom, Minho and Han, Seungjae and Park, Pojeong and Kim, Gyuri and Cho, Eun-Seo and Sim, Jueun and Lee, Kang-Han and Kim, Seonghoon and Tian, He and B{\"o}hm, Urs L and others},
  journal={Nature Methods},
  pages={1--12},
  year={2023},
  publisher={Nature Publishing Group US New York}
}
```

### Cite High-Quality Self-Supervised Deep Image Denoising

```bibtex
@inproceedings{laine2019high,
  title={High-Quality Self-Supervised Deep Image Denoising},
  author={Laine, Samuli and Karras, Tero and Lehtinen, Jaakko and Aila, Timo},
  booktitle={Advances in Neural Information Processing Systems},
  volume={32},
  year={2019}
}
```
