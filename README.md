# Beyond Classification: Task-Dependent Learnability under Privacy-Motivated Image Transformations

[![arXiv](https://img.shields.io/badge/arXiv-2608.27066-b31b1b.svg?logo=arxiv)](https://arxiv.org/abs/2608.27066)
[![code](https://img.shields.io/badge/Github-Code-keygen.svg?logo=github)](https://github.com/LeonRanke/Task-Dependent-Learnability.git)
[![poster](https://img.shields.io/badge/Poster-PDF-red.svg?logo=adobeacrobatreader)](140x100_PFATCV_ECCV_2026_Poster_Ranke.pdf)

Official repository for Beyond Classification: Task-Dependent Learnability under Privacy-Motivated Image Transformations.\
*Accepted at ECCV 2026 PFATCV Workshop (Privacy, Fairness, Accountability and Transparency in Computer Vision)*


## Abstract

Privacy-Enhancing Technologies (PETs) in computer vision often rely on noise or image perturbations to protect visual data while securely processing it, creating a trade-off between task performance and protection. This trade-off is commonly evaluated using image classification, which primarily captures semantic separability and remains robust despite significant geometric, spatial layout or local boundary alterations. As a result, it is too simplistic as a proxy for generic vision tasks. Exhaustive downstream-task evaluation, however, is computationally expensive because models must often be trained for each PET transformation and parameter setting.We therefore propose a compute-aware multi-task protocol for evaluating PETs in model training. It combines lightweight proxy tasks that target complementary aspects of visual structure while remaining simple and fast to compute. Across irreversible privacy transformations, key-based block primitives, and learnable image encryption schemes, we demonstrate that PETs with similar classification accuracy can differ substantially on other tasks. The outcomes highlight the need for PET evaluation protocols that move beyond classification-only reporting.


## Setup

### 1. Clone Repository
```bash
    git clone https://github.com/LeonRanke/Task-Dependent-Learnability.git
    cd Task-Dependent-Learnability
```

### 2. Create a virtual Environment
Create a Python virtual environment (venv), then install the required dependencies:

```bash
    python3 -m venv [venv_name]
    source [venv_name]/bin/activate
    pip install --upgrade pip
    pip install -r requirements.txt
```

### 3. Initial Setup

Run the setup script once to verify your PyTorch/CUDA installation and to create, required `Data/`, `Keys/`, and `Runs/` folders, and to download the Animals Species Classification Dataset (https://www.kaggle.com/datasets/utkarshsaxenadn/animal-image-classification-dataset).

```bash
    python3 scripts/0_Setup.py
```


## Running Experiments

Each stage is driven by a YAML config passed via `--config <name>` (without the `.yaml` extension), resolved relative to the corresponding subfolder in `Configs/`. Every run creates a timestamped folder under `Runs/<Stage>/` containing the resolved config, logs, qualitative plots, per-epoch metrics (`metrics.jsonl`), a `summary.json`, and the best checkpoint.

### 1. Transform the Dataset

Applies a privacy-motivated transformation to the plain dataset and caches the result under `Data/processed/`. The transformation key is generated once and stored under `Keys/` so it can be reused consistently across tasks.
Each downstream task expects its own transformed dataset: `_CLS` configs use the classification resolution (416×416), `_ANG` configs additionally rotate images before transformation (for angle prediction), and `_JPS` configs use 384×384 so that transformation blocks align with the jigsaw puzzle grid.

```bash
    python scripts/1_Transform_Dataset.py --config BlockShuffle_CLS
    python scripts/1_Transform_Dataset.py --config BlockShuffle_ANG
    python scripts/1_Transform_Dataset.py --config BlockShuffle_JPS
```

### 2. Classification

Trains an image classifier from scratch on the transformed dataset produced by a `_CLS` transform config.

```bash
    python scripts/2_Classification.py --config BlockShuffle_ResNet34
```

### 3. Angle Prediction

Trains the relative-angle-prediction proxy task on the rotated and transformed dataset produced by an `_ANG` transform config.

```bash
    python scripts/3_Angle_Prediction.py --config BlockShuffle_AngleNet
```

### 4. Jigsaw Puzzle Solving

Trains the jigsaw puzzle solver (JPDVT) on the transformed dataset produced by a `_JPS` transform config.

```bash
    python scripts/4_Jigsaw_Puzzle_Solving.py --config BlockShuffle_JPDVT
```

## Citation

```
@article{ranke2026BeyondCLS,
    title={Beyond Classification: Task-Dependent Learnability under Privacy-Motivated Image Transformations}, 
    author={Leon Ranke and Wolfgang Hübner and Ronny Hug and Michael Arens and Jürgen Beyerer},
    journal={arXiv preprint arXiv:2608.27066},
    year={2026},
}
```


## Credits

This repository builds on code from the following projects, thanks to all contributors:

| Component | Source |
|---|---|
| ResNet | [matin-ghorbani/ResNet-from-Scratch](https://github.com/matin-ghorbani/ResNet-from-Scratch) |
| JPDVT (jigsaw puzzle solver) | [JinyangMarkLiu/JPDVT](https://github.com/JinyangMarkLiu/JPDVT) |
| Learnable image encryption (Tanaka / E-Tanaka) | [MADONOKOUKI/Block-wise-Scrambled-Image-Recognition](https://github.com/MADONOKOUKI/Block-wise-Scrambled-Image-Recognition) (adapted) |

