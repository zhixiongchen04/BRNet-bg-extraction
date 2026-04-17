<h2><a href="https://github.com/NICALab/SUPPORT/blob/main/Beginner_guide.md"> 𝐅𝐨𝐫 𝐭𝐡𝐨𝐬𝐞 𝐰𝐡𝐨 𝐚𝐫𝐞 𝐧𝐞𝐰 𝐭𝐨 𝐏𝐲𝐭𝐡𝐨𝐧, 𝐩𝐥𝐞𝐚𝐬𝐞 𝐜𝐡𝐞𝐜𝐤 𝐭𝐡𝐞 𝐬𝐭𝐞𝐩-𝐛𝐲-𝐬𝐭𝐞𝐩 𝐢𝐧𝐬𝐭𝐫𝐮𝐜𝐭𝐢𝐨𝐧𝐬. 𝐂𝐥𝐢𝐜𝐤 𝐡𝐞𝐫𝐞.</a></h2>

#### We welcome discussions and collaborations! Try SUPPORT on your data, or contact us if you encounter any problems!
#### Not just voltage imaging data, SUPPORT can be used in any functional, volumetric, and timelapse data!
#### No additional data required, only noisy data itself is just used!

---

<p align="center">
<img src="https://github.com/NICALab/SUPPORT/blob/main/logo-1.png" width="120" alt="SUPPORT Logo">
</p>

<h3 align="center">SUPPORT, a self-supervised denoising method for voltage imaging data.</h3>

<p align="center">
<img alt="GitHub" src="https://img.shields.io/github/license/NICALab/SUPPORT">
<img alt="GitHub repo size" src="https://img.shields.io/github/repo-size/NICALab/SUPPORT">
<img alt="GitHub issues" src="https://img.shields.io/github/issues/NICALab/SUPPORT">
<img alt="GitHub Repo stars" src="https://img.shields.io/github/stars/NICALab/SUPPORT?style=social">
</p>

<p align="center">
<a href="https://www.nature.com/articles/s41592-023-02005-8" target="_blank"><b>Paper</b></a> | 
<a href="https://doi.org/10.5281/zenodo.8176722" target="_blank"><b>Data</b></a>
</p>


<p align="center">
<img src="thumbnail.png" width="80%"/>
</p>

## News
- [11/16/2023] Presented **SUPPORT** at **_SfN Neuroscience 2023_**. Thanks for your intersest, and glad to hear that you are using SUPPORT well!
- [09/18/2023] Now **SUPPORT** has been published in **_Nature Methods_**! :smile:


## About SUPPORT

Here, we present SUPPORT (**S**tatistically **U**nbiased **P**rediction utilizing s**P**ati**O**tempo**R**al information in imaging da**T**a), **a self-supervised denoising method** for **voltage imaging data**. SUPPORT is based on the insight that a pixel value in voltage imaging data is highly dependent on its spatially neighboring pixels in the same time frame, even when its temporally adjacent frames do not provide useful information for statistical prediction. Such spatiotemporal dependency is captured and utilized to accurately denoise voltage imaging data in which the existence of the action potential in a time frame cannot be inferred by the information in other frames. We show, through simulations and experiments, that SUPPORT enables precise denoising of voltage imaging data while preserving the underlying dynamics in the scene.

We also demonstrate that SUPPORT can be used for denoising **time-lapse fluorescence microscopy images** of Caenorhabditis elegans (C. elegans), in which the imaging speed is not faster than the locomotion of the worm, as well as **static volumetric images** of Penicillium and mouse embryos. SUPPORT is exceptionally compelling for denoising voltage imaging and time-lapse imaging data and is even effective for denoising **calcium imaging data**.

For more details, please see the accompanying research publication titled "[Statistically Unbiased Prediction Enables Accurate Denoising of Voltage Imaging Data](https://www.nature.com/articles/s41592-023-02005-8)".

:raised_hands: If you encounter any trouble running the code or have any questions, do not hesitate to create an issue.

:revolving_hearts: We are ready to help you and look forward to making this tool widely used! Also, check the FAQ below to see if it answers your question!


## System Requirements

### Hardware Requirements

`test_GUI` is designed to run on a standard computer without requiring a large amount of RAM. If a GPU is available, the denoising process can be accelerated.

However, starting with the (Code) or running `train_GUI` requires a GPU with sufficient VRAM.

### Software Requirements

This is not requirements, but details of where we have tested on:

- Ubuntu 18.04
- Python 3.9
- Pytorch 1.13.0
- CUDA 11.7

## Installation

The installation time could vary depending on your network speed, but in general, it takes less than 20 minutes.

#### 1. Clone the repository
```
git clone https://github.com/NICALab/SUPPORT.git
```

#### 2. Navigate into the cloned folder
```
cd ./SUPPORT
```

#### 3. Create the conda environment
```
conda env create -f env.yml
```

(tip) If the conda stuck at `Solving environment: |`, try removing 

```
channels:
  - conda-forge
 ```
 
from env.yml and type `conda config --remove channels conda-forge`, and do this step.

#### 4. Activate the conda environment
```
conda activate SUPPORT
```

#### 5. Install Pytorch with **the version compatible with your OS and platform** from https://pytorch.org/get-started/locally/
```
conda install pytorch torchvision torchaudio pytorch-cuda=11.7 -c pytorch -c nvidia
```

## Getting Started (GUI)
**1. Denoise the data with pretrained networks**
```
python -m src.GUI.test_GUI
```
As the network is trained on different dataset of denoising,
for optimal performance, one might have to train the network.

For denoising data with a size of (128, 128, 1200), it took about 30 seconds with one RTX 2080 Ti GPU.

**2. Train the network**
```
python -m src.GUI.train_GUI
```
Choose the folder that contains training data, and then select the blind spot size. After training is done, you can browse the newly trained model and use it in train_GUI.

Representative frame is visualized and updated as training progresses.

Only supports training on GPU, and currently it requires more than 6.5GB of GPU memory.

## Getting Started (code)
This repository now contains both the original SUPPORT workflow and several additional utilities developed in this fork:

- the original SUPPORT training / inference pipeline
- a rotation-based four-branch blind-region model in `model/SUPPORT_blind_region.py`
- a default no-U-Net / branch-only training mode for the blind-region model
- optional STD-mask-constrained training loss based on `STD frame -> spatial band-pass -> find maxima -> circular ROI mask`
- blind-region inference on either a single TIFF file or a folder of TIFFs
- utilities for running inference across multiple saved checkpoints
- utilities for receptive-field visualization, training-log plotting, and trace-viewer generation

### 1. Train the original SUPPORT model

```
python -m src.train --exp_name mytest --noisy_data ./data/sample_data.tif --n_epochs 11 --checkpoint_interval 10 --input_frames 11
```

This trains the original spatiotemporal SUPPORT model. Trained checkpoints are saved under:

```
results/saved_models/<exp_name>/
```

For example:

```
results/saved_models/mytest/model_10.pth
```

Batch-wise loss logging is also written to:

```
results/logs/<exp_name>_batch_losses.csv
```

For all available options:

```
python -m src.train --help
```

### 2. Run inference with the original SUPPORT model

```
python -m src.test
```

Edit `src/test.py` to change the model path, data path, and output path for your own use case.

### 3. Train the blind-region SUPPORT variant

The blind-region model is implemented in:

```
model/SUPPORT_blind_region.py
```

Main properties of this variant:

- it uses a four-direction rotation-based blind-region branch
- `blind_region_offset` controls the blind-region size
- blind-region size is `2 * offset + 1`
- by default, the surrounding-frame U-Net branch is disabled, so the model runs as a true single-frame / branch-only model

Training entry point:

```
src/train_blind_region.py
```

### 4. Train the no-U-Net four-branch blind-region model with the current default mask-constrained loss

The current default training loss in `src/train_blind_region.py` is:

- neuron-region reconstruction loss: same L1 / L2 objective as before
- background-region residual constraint: the residual `(output - input)` is driven to zero in background pixels

The neuron/background mask is generated automatically from each training stack by:

1. computing the stack standard-deviation frame
2. applying a spatial band-pass filter
3. running an ImageJ-like `Find Maxima` step
4. drawing circular ROIs around detected maxima

Default command:

```
/home/zhixiong/miniconda3/envs/env/bin/python src/train_blind_region.py \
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

Outputs are saved to:

```
results/<save_subdir>/<exp_name>/
```

For the above command:

```
results/masked_bg_constraint/mytest/
```

The generated mask debugging files are also saved there:

```
results/masked_bg_constraint/mytest/mask_debug/
```

### 5. Train the same blind-region model without the mask-constrained loss

If you want to disable the mask-based loss and go back to the plain full-frame reconstruction loss, use:

```
/home/zhixiong/miniconda3/envs/env/bin/python src/train_blind_region.py \
  --train-data results/stack_fov_overlap/22_4/4_6.tif \
  --save-subdir no_mask_constraint \
  --exp-name mytest \
  --n-epochs 11 \
  --depth 5 \
  --blind-region-offset 5 \
  --checkpoint-interval 1 \
  --no-std-mask-loss
```

### 6. Run inference with the blind-region model

Inference entry point:

```
src/test_blind_region_overlap.py
```

This script supports:

- a single TIFF file
- a directory of TIFF files
- automatic checkpoint architecture inference from the saved `state_dict`

Example: run inference with the final masked-loss checkpoint on the same stack used for training:

```
/home/zhixiong/miniconda3/envs/env/bin/python src/test_blind_region_overlap.py \
  --model-file results/masked_bg_constraint/mytest/model_10.pth \
  --test-dir results/stack_fov_overlap/22_4/4_6.tif \
  --output-dir results/masked_bg_constraint \
  --blind-region-offset 5 \
  --device cuda:1
```

This will write:

```
results/masked_bg_constraint/post_denoised_4_6.tif
```

### 7. Run inference for multiple blind-region checkpoints

If you want to run all saved blind-region checkpoints in a folder, you may loop through them as follows:

```
for epoch in $(seq 0 10); do
  /home/zhixiong/miniconda3/envs/env/bin/python src/test_blind_region_overlap.py \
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

For the original SUPPORT model, the helper script below runs one patch / stack through checkpoints from multiple epochs and saves one output per epoch:

```
scripts/infer_patch_different_epochs.py
```

Example:

```
/home/zhixiong/miniconda3/envs/env/bin/python scripts/infer_patch_different_epochs.py \
  --patch-file data/neuron/22_4_overlap/4_6.tif \
  --checkpoint-dir results/saved_models_22_4_overlap/mytest \
  --output-dir results/different_epochs \
  --epoch-start 0 \
  --epoch-end 100 \
  --epoch-step 10
```

### 9. Additional utilities added in this fork

**Receptive-field visualization**

- `nvlabs_shift_blindspot_receptive_field_demo.ipynb`
- `scripts/generate_nvlabs_blindspot_notebook.py`

These files visualize a rotation-based blind-region / blind-spot receptive field with tunable offset.

**Training-log plotting**

- `scripts/plot_training_losses.py`

This script parses training logs and saves separate loss figures.

**Interactive trace viewer**

- `scripts/generate_trace_viewer.py`
- `traces_viewer.html`
- `traces_and_bg_viewer.html`

These files generate linked HTML trace viewers for neuron and background traces stored in Excel files.

### 10. Notes

- The blind-region branch-only model uses true single-frame training / inference when `--use-unet-branch` is not provided.
- `blind_region_offset=5` corresponds to an `11 x 11` blind region.
- `src/test_blind_region_overlap.py` requires the correct `--blind-region-offset` because that value is not stored in the checkpoint.
- If CUDA is available, the blind-region scripts default to `cuda:1`.






## Data availability
Dataset for Voltage imaging of paQuasAr6a, Voltron2, zArchon, SomArchon, volumetric structured imaging of mouse embryo and *penicillium*, and calcium imaging of larval zebrafish can be downloaded from [Zenodo](https://zenodo.org/record/8176722).

## Contributors
We are happy to help with any questions or requests.
Please contact to following authors to get in touch!
* Minho Eom (djaalsgh159@kaist.ac.kr)
* Seungjae Han (jay0118@kaist.ac.kr)

## Citation
Eom, M. et al. [Statistically unbiased prediction enables accurate denoising of voltage imaging data.](https://www.nature.com/articles/s41592-023-02005-8) *Nature Methods* (2023).
```
@article{eom2023statistically,
  title={Statistically unbiased prediction enables accurate denoising of voltage imaging data},
  author={Eom, Minho and Han, Seungjae and Park, Pojeong and Kim, Gyuri and Cho, Eun-Seo and Sim, Jueun and Lee, Kang-Han and Kim, Seonghoon and Tian, He and B{\"o}hm, Urs L and others},
  journal={Nature Methods},
  pages={1--12},
  year={2023},
  publisher={Nature Publishing Group US New York}
}
```

## FAQ
**- General**

**Q:** Which format your program/code accept?

**A:** Currently we accept tiff formats.

**- Running with code**

**Q:** Do I need to normalize the data for training and/or testing?

**A:** No you don't have to. Our code will do normalization automatically.

**Q:** Do I need to pad the data?

**A:** You don't have to. The output will have the same dimension as the input data in x and y dimensions. However, as we are using past and future *N* frames to obtain the denoised current frame, the first and final *N* frames of the final output are not obtained and discarded.

**Q:** Is it okay to train one model for several tiff stacks, and how can I do it?

**A:** Rather than training different models for "similar" recordings, we may train one SUPPORT model to process them once. There is a `is_folder` option to read all tiff stacks in the directory. For example, you may change like this. 
```
python -m src.train --exp_name mytest --noisy_data ./data/sample_data.tif
--> python -m src.train --exp_name mytest --noisy_data ./data/sample_dataset --is_folder
```

**Q:** SUPPORT does not denoise my data effectively. Could you offer any suggestions or help?

**A:** To provide you with the best suggestions tailored to your data, we would appreciate it if you coud provide the following information in your email (It will make us faster to understand the situation and think solutions).

```
Imaging modality
Name of (calcium/voltage) indicator
Frame rate
GPU&Training time (if you already trained on your own.)

Demo data so that we can take a look (if Possible)
```

**- About GUI**

**Q:** I have a suggestion of UI/function/etc. for train/test GUI. or I found bugs/exceptions/errors. What should I do?

**A:** Make an issue so that we can handle it. If you are familiar with Pytorch and PyQt, a pull request would be fine!

## Star History

If you find our method useful or interesting, please give us star! 🌟

[![Star History Chart](https://api.star-history.com/svg?repos=NICALab/SUPPORT&type=Date)](https://star-history.com/#NICALab/SUPPORT&Date)
