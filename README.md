#   Self-supervised denoising + background extraction framework

`BRNet-bg-extraction` is a research-oriented repository for self-supervised denoising and background-estimation experiments on neural imaging data. This codebase started from the original [SUPPORT](https://github.com/NICALab/SUPPORT) repository, but the current blind-region branch-only model in this repo is much more directly inspired by NVIDIA's blind-spot denoising work, especially *High-Quality Self-Supervised Deep Image Denoising*.

In other words:

- the original SUPPORT repository remains the code and workflow starting point
- the current blind-region network (BRNet) path in this repository is scientifically closer to the blind-spot / shifted receptive-field design of Laine et al.

For neuron imaging applications, the workflow will be first using SUPPORT to denoise the raw captured video, then use the denoised video as input for the BRNet to perform background extraction. Neuron-only video can be obtained by subtracting the extracted background from the denoised video.

If you use the current blind-region training and inference code in this repository, please cite both works, and give particular attention to the NVIDIA blind-spot denoising paper for the BRNet-related parts.

## Scientific Lineage

### Original SUPPORT

This repository was originally built from the SUPPORT codebase developed by the NICA Lab team.

- Original repository: <https://github.com/NICALab/SUPPORT>
- Original paper: <https://www.nature.com/articles/s41592-023-02005-8>

The original SUPPORT method focuses on statistically unbiased self-supervised denoising for voltage imaging and related time-lapse / volumetric imaging data.

The original SUPPORT training and inference scripts are still preserved in this repository as the baseline workflow:

- `src/train.py`
- `src/test.py`
- `model/SUPPORT.py`

### High-Quality Self-Supervised Deep Image Denoising

The current blind-region network in this repository is more directly motivated by the blind-spot design introduced in:

- Paper: *High-Quality Self-Supervised Deep Image Denoising*  
  NVIDIA Research page: <https://research.nvidia.com/publication/2019-12_high-quality-self-supervised-deep-image-denoising>
- Official repository: <https://github.com/NVlabs/selfsupervised-denoising>

That line of work is the main conceptual basis for the rotation-based multi-branch receptive-field design used here. In particular, our current blind-region code path adopts the same overall idea of:

- rotation-based directional processing
- shifted receptive fields that exclude a central region
- self-supervised prediction from context rather than direct access to the center

### What We Changed in This Repository

Relative to the original SUPPORT code, this modified repository adds a substantially different blind-region branch-only workflow:

- a four-branch rotation-based blind-region model
- default no-U-Net / branch-only training and inference
- tunable blind-region size through a controllable offset
- true single-frame processing in no-U-Net mode
- an optional mask-constrained loss for neuron/background separation
- utilities for receptive-field visualization, multi-checkpoint inference, training-log plotting, and interactive trace viewing

So while the repository still contains original SUPPORT code, the current BRNet path should be understood as a hybrid project:

- codebase origin and baseline workflow from SUPPORT
- blind-region model design primarily inspired by Laine et al.
- additional neuron/background constraints and utilities implemented in this repository

## Main Components

### Original SUPPORT baseline

- Model: `model/SUPPORT.py`
- Training: `src/train.py`
- Inference: `src/test.py`

### Blind-region / BRNet workflow

- Model: `model/SUPPORT_blind_region.py`
- Training: `src/train_blind_region.py`
- Inference: `src/test_blind_region_overlap.py`

### Added utilities

- Multi-checkpoint inference for original SUPPORT:
  `scripts/infer_patch_different_epochs.py`
- Training-log plotting:
  `scripts/plot_training_losses.py`
- Trace viewer generation:
  `scripts/generate_trace_viewer.py`
- Receptive-field notebook generation:
  `scripts/generate_nvlabs_blindspot_notebook.py`
- Receptive-field notebooks:
  `bsnet_receptive_field_demo.ipynb`
  `nvlabs_shift_blindspot_receptive_field_demo.ipynb`

## Environment

All commands below assume you are using a Python environment that includes the dependencies required by this repository, such as:

- `torch`
- `numpy`
- `scipy`
- `scikit-image`
- `tqdm`
- `zarr`

Example:

```bash
conda activate env
```

GPU is strongly recommended for training and full-stack inference. In this modified codebase, the blind-region workflow typically uses `cuda:1` when CUDA is available.

## Getting Started (code)

### 1. Train the original SUPPORT baseline

```bash
python -m src.train \
  --exp_name mytest \
  --noisy_data ./data/sample_data.tif \
  --n_epochs 11 \
  --checkpoint_interval 10 \
  --input_frames 11
```

Outputs:

- checkpoints: `results/saved_models/<exp_name>/model_X.pth`
- per-batch loss CSV: `results/logs/<exp_name>_batch_losses.csv`

For all options:

```bash
python -m src.train --help
```

### 2. Run inference with the original SUPPORT baseline

```bash
python -m src.test
```

`src/test.py` is less parameterized than the newer blind-region inference script, so for custom runs you may want to edit its internal paths directly.

### 3. Train the no-U-Net four-branch blind-region network

The current BRNet workflow uses:

- four-direction rotation-based blind-region processing
- no U-Net branch by default
- true single-frame temporal windows in branch-only mode

Blind-region size is controlled by:

```text
blind_region_size = 2 * blind_region_offset + 1
```

For example:

- `blind_region_offset=5` gives an `11 x 11` blind region

### 4. Train BRNet with the current default mask-constrained loss

The current default blind-region loss is designed to separate neuron and background behavior:

- neuron-region loss: reconstruction loss on neuron pixels
- background-region loss: residual penalty encouraging `(output - input) = 0` in background pixels

The neuron/background mask is generated automatically from each training stack using:

1. stack standard-deviation frame
2. spatial band-pass filtering
3. ImageJ-like `Find Maxima`-style detection
4. circular ROIs around detected maxima
5. a binary neuron/background mask

Recommended command:

```bash
python src/train_blind_region.py \
  --train-data results/stack_fov_overlap/22_4/4_6.tif \
  --save-subdir masked_bg_constraint \
  --exp-name mytest \
  --n-epochs 11 \
  --depth 5 \
  --blind-region-offset 5 \
  --checkpoint-interval 1 \
  --bandpass-low 3 \
  --bandpass-high 10 \
  --maxima-prominence 0.02 \
  --mask-roi-radius 3 \
  --bg-residual-weight 1
```

Outputs:

- checkpoints:
  `results/masked_bg_constraint/mytest/model_X.pth`
- optimizer states:
  `results/masked_bg_constraint/mytest/optimizer_X.pth`
- mask debug files:
  `results/masked_bg_constraint/mytest/mask_debug/`

Mask debug outputs include:

- `*_std_frame.tif`
- `*_std_bandpass.tif`
- `*_maxima.tif`
- `*_maxima_coords.npy`
- `*_neuron_mask.tif`

### 5. Train BRNet without the mask-constrained loss

If you want to disable the mask-constrained loss and go back to the plain full-frame reconstruction objective:

```bash
python src/train_blind_region.py \
  --train-data results/stack_fov_overlap/22_4/4_6.tif \
  --save-subdir no_mask_constraint \
  --exp-name mytest \
  --n-epochs 11 \
  --depth 5 \
  --blind-region-offset 5 \
  --checkpoint-interval 1 \
  --no-std-mask-loss
```

When `--no-std-mask-loss` is used:

- neuron/background masks are not used in the loss
- background residual loss is disabled
- band-pass / maxima / ROI parameters become irrelevant for that run

### 6. Run inference with BRNet

The blind-region inference script:

```bash
python src/test_blind_region_overlap.py \
  --model-file results/masked_bg_constraint/mytest/model_10.pth \
  --test-dir results/stack_fov_overlap/22_4/4_6.tif \
  --output-dir results/masked_bg_constraint \
  --blind-region-offset 5 \
  --device cuda:1
```

Features of this inference path:

- accepts either a single TIFF file or a folder of TIFF files
- auto-infers most architecture settings from the checkpoint
- keeps branch-only no-U-Net inference in true single-frame mode

Example output:

```text
results/masked_bg_constraint/post_denoised_4_6.tif
```

Important note:

- `blind_region_offset` is not stored inside the checkpoint, so the same offset used in training must be passed again at inference time.

### 7. Run inference for every blind-region checkpoint in one folder

Example shell loop:

```bash
for epoch in $(seq 0 10); do
  python src/test_blind_region_overlap.py \
    --model-file results/masked_bg_constraint/mytest/model_${epoch}.pth \
    --test-dir results/stack_fov_overlap/22_4/4_6.tif \
    --output-dir results/masked_bg_constraint \
    --blind-region-offset 5 \
    --device cuda:1
  mv results/masked_bg_constraint/post_denoised_4_6.tif \
     results/masked_bg_constraint/post_denoised_4_6_epoch_${epoch}.tif
done
```

### 8. Run inference across multiple original SUPPORT checkpoints

Helper script:

```bash
python scripts/infer_patch_different_epochs.py \
  --patch-file data/neuron/22_4_overlap/4_6.tif \
  --checkpoint-dir results/saved_models_22_4_overlap/mytest \
  --output-dir results/different_epochs \
  --epoch-start 0 \
  --epoch-end 100 \
  --epoch-step 10
```

### 9. Receptive-field visualization

This repository includes notebooks and helpers for inspecting receptive fields and blind-region size:

- `bsnet_receptive_field_demo.ipynb`
- `nvlabs_shift_blindspot_receptive_field_demo.ipynb`
- `scripts/generate_nvlabs_blindspot_notebook.py`

These were added to make the blind-spot / blind-region behavior easier to verify visually.

### 10. Training-log plotting

Helper script:

- `scripts/plot_training_losses.py`

This script can parse training logs and save separate loss figures.

### 11. Interactive trace viewers

This repository also includes an HTML trace-viewer workflow:

- generator: `scripts/generate_trace_viewer.py`
- viewers:
  `traces_viewer.html`
  `traces_and_bg_viewer.html`

Features:

- vertically stacked trace plots
- linked hover cursor across traces
- synchronized frame-number display
- separate neuron-trace and background-trace panels

## Notes on the Current BRNet Workflow

- The current default BRNet path is no-U-Net / branch-only.
- In branch-only mode, training and inference operate in true single-frame temporal mode.
- The current `src/train_blind_region.py` no longer uses TV regularization.
- The current default BRNet workflow emphasizes neuron/background separation through the mask-constrained loss.
- The current mask-generation logic is inspired by an ImageJ-style workflow, but it is implemented in Python inside this repository.

## Acknowledgment and Citation

This repository owes its codebase origin, baseline denoising workflow, and part of its engineering structure to the original SUPPORT project. We thank the original SUPPORT authors for making that work available.

At the same time, the current blind-region branch-only model in this repository is much more directly indebted to the blind-spot denoising framework introduced by Laine et al. We especially acknowledge *High-Quality Self-Supervised Deep Image Denoising* as the main scientific reference for the present BRNet design direction.

If you use this repository, we recommend citing both papers. For the current blind-region / BRNet code path, the NVIDIA blind-spot denoising paper should be cited prominently alongside the original SUPPORT paper.

### Cite the original SUPPORT paper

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
