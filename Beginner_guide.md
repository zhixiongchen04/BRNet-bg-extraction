# Beginner Guide

This fork keeps the original SUPPORT GUI, but the current command-line research workflow centers on the rotated-shift blind-region U-Net. The steps below create a clean Python environment and run the current scripts.

## 1. Install Anaconda

Download and install Anaconda or Miniconda:

<https://conda.io/projects/conda/en/latest/user-guide/install/>

Open an Anaconda Prompt or terminal after installation.

## 2. Clone This Repository

```bash
git clone https://github.com/zhixiongchen04/BRNet-bg-extraction.git
cd BRNet-bg-extraction
```

## 3. Create an Environment

```bash
conda create -n brnet python=3.11
conda activate brnet
```

Install PyTorch using the command recommended for your machine from:

<https://pytorch.org/get-started/locally/>

Then install the common Python dependencies:

```bash
pip install numpy scipy scikit-image tifffile tqdm zarr tensorboard matplotlib
```

## 4. Check the Current Model

```bash
python scripts/verify_rotated_shift_unet.py
```

You should see shape-contract and blind-region checks pass.

## 5. Train the Current Rotated-Shift Model

Place your TIFF stack somewhere local, then run:

```bash
python -m src.train_rotated_shift_unet \
  --noisy-data path/to/your_stack.tif \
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

Checkpoints and logs will be written under `results/rotated_shift_unet_10ep/`. A 10-epoch run saves checkpoints from `model_0.pth` through `model_9.pth`.

You can run the same default 10-epoch setup with:

```bash
./scripts/train_rotated_shift_unet_10_epochs.sh
```

## 6. Run Inference

```bash
python -m src.test_rotated_shift_unet \
  --model-file results/rotated_shift_unet_10ep/offset1_3x3/model_9.pth \
  --test-dir path/to/your_stack.tif \
  --output-dir results/rotated_shift_unet_10ep/inference \
  --patch-size 1 128 128 \
  --patch-interval 1 64 64 \
  --blind-region-offset 1
```

The denoised TIFF will be saved as `post_denoised_<input-name>.tif` in the output directory.

## Troubleshooting

If CUDA is unavailable, add `--use-cpu` when training or pass `--device cpu` during inference.

If PyTorch reports that it was not compiled with CUDA support, reinstall PyTorch with the CUDA version that matches your system from the official PyTorch install page.
