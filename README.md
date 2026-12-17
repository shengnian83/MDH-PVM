<div align="center">

# MDH-PVM

### When Visual-Temporal Priors Meet Spectral Adaptation:<br>Multi-Domain Hyperspectral Object Tracking

[Overview](#overview) · [Installation](#installation) · [Dataset](#dataset) · [Tracking](#tracking) · [Training](#training) · [Visualizations](#visualizations)

</div>

![MDH-PVM architecture (Figure 2)](docs/architecture.png)

## Overview

MDH-PVM combines SAM2's visual-temporal priors with target-aware spectral prompts for hyperspectral object tracking. A single model is jointly trained on VIS, NIR and Red-NIR for each annual benchmark and used across all three domains.

| Component | Role |
|---|---|
| **H-PVM** | First, Hyperspectral Prompted Video Memory (H-PVM) integrates Spectral Prompt Safe Fusion (SPSF) and Robust Mask-to-Box (RMB) blocks to couple spectral prompts with target-state information and convert predicted masks into tracking boxes. |
| **RMSA** | Second, ROI Multi-Domain Spectral Adaptation (RMSA) jointly models shared and domain-specific spectral patterns. It uses regions of interest (ROIs) to generate target-discriminative spectral prompts for VIS, NIR, and Red-NIR inputs without modality-specific retraining. |
| **TBA** | Third, the TBA objective enables efficient training of the added modules with limited tracking-box annotations by jointly optimizing target-region fusion, box localization, and adaptive spectral enhancement. |

## Installation

Python 3.10+ · PyTorch 2.5.1 · CUDA GPU

Follow the [official SAM2 installation guide](https://github.com/facebookresearch/sam2#installation) to set up the environment and download the **SAM2.1 Hiera-L** checkpoint. Then install this project:

```bash
git clone https://github.com/shengnian83/MDH-PVM.git MDH-PVM
cd MDH-PVM
pip install --no-build-isolation -r requirements.txt
```

## Dataset

We use [HOT2023](https://www.hsitracking.com/hot2023/), [HOT2024](https://www.hsitracking.com/hot2024/) and [HOT2025](https://www.hsitracking.com/hot2025/) from the [Hyperspectral Object Tracking Challenge](https://www.hsitracking.com/contest/).

## Tracking

Run the same MDH-PVM checkpoint across the three domains:

```bash
python run_tracking.py \
  --data-root /path/to/validation \
  --sam2-checkpoint /path/to/sam2.1_hiera_large.pt \
  --checkpoint /path/to/mdhpvm.pth \
  --output results/mdhpvm
```

Tracking starts from the first-frame box and saves one `x,y,w,h` box per frame in original-image coordinates. Use `--domain HSI-NIR` to run one domain or `--seq <sequence>` to select a sequence.

### Official evaluation

Evaluate the saved tracking results with the official evaluation toolkit provided by the [HOT challenge organizers](https://www.hsitracking.com/contest/).

## Training

```bash
python run_training.py \
  --train-root /path/to/training \
  --sam2-checkpoint /path/to/sam2.1_hiera_large.pt \
  --output runs/mdhpvm
```

Set data paths and training arguments for your experiment. SAM2 uses the [official Hiera-L configuration](configs/sam2.1/sam2.1_hiera_l.yaml); `--sam2-config` selects an official configuration matching the pretrained backbone. Logs and checkpoints are saved under `--output`. Use `--init <checkpoint>` to load existing spectral weights, or `--resume <checkpoint>` to continue an interrupted run.

## Visualizations

Selected frames from the HOT2025 tracking comparisons in the paper. Green: ground truth; red: MDH-PVM. Other trackers: MCITrack (blue), ViPT (magenta), SSTtrack (purple), DaSSP-Net (yellow), and SAM2-FC (cyan).

### VIS · rubik

![Tracking on rubik, frames 611, 775 and 854](docs/visualizations/rubik_vis.png)

### NIR · real_pear

![Tracking on real_pear, frames 419, 699 and 857](docs/visualizations/real_pear_nir.png)

### Red-NIR · football5

![Tracking on football5, frames 125, 181 and 245](docs/visualizations/football5_rednir.png)

## Acknowledgements

We thank the [SAM2 authors](https://github.com/facebookresearch/sam2) for their video segmentation framework and pretrained models, and the [HOT challenge organizers](https://www.hsitracking.com/) for the datasets and evaluation resources.
