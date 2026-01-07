# MSEGA: Multi-Scale Embedding with Guided Attention

Official PyTorch implementation of **"Multi-scale Embedding with Guided Attention for Medical Image Analysis"**

Published in: *Engineering Applications of Artificial Intelligence* 162 (2025) 112319

---

## Overview

MSEGA is a deep learning framework for medical image classification that combines:

- **Multi-scale Feature Extraction Block (MSFEB)**: Captures features at multiple scales using parallel 1x1, 3x3, 5x5 convolutions
- **Channel Attention (CA)**: Adaptively weights features across channels
- **Depthwise Separable Convolution Block (DSCB)**: Efficient feature processing
- **Spatial Attention (SA)**: Focuses on tumor regions with mask guidance
- **Interpretable Embedding Learning Loss (IELL)**: Combines triplet loss, mask-guided attention, and regularization

### Key Results

- **Binary Classification**: 98.60% accuracy on brain tumor MRI
- **Multi-class Classification**: 88.07% accuracy on 4-class tumor classification

---

## Project Structure

```
MSEGA/
├── data/                          # Dataset directory
│   └── Binary/
│       ├── train/
│       ├── valid/
│       └── test/
├── models/
│   ├── __init__.py
│   └── msega.py                   # MSEGA model architecture
├── losses/
│   ├── __init__.py
│   └── iell.py                    # Interpretable Embedding Learning Loss
├── config.py                      # Configuration and hyperparameters
├── dataset.py                     # Dataset loader with triplet sampling
├── train.py                       # End-to-End training script
├── train_primal.py                # Two-stage training (Paper version)
├── evaluate.py                    # Evaluation for E2E model
├── evaluate_primal.py             # Evaluation for two-stage model
├── requirements.txt               # Python dependencies
└── README.md
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Data

**Download the dataset from Kaggle:**

https://www.kaggle.com/datasets/pkdarabi/brain-tumor-image-dataset-semantic-segmentation

**Method 1: Download via Website**
1. Click the link above
2. Click "Download" button on Kaggle
3. Extract the zip file

**Method 2: Download via Kaggle CLI**
```bash
pip install kaggle
kaggle datasets download -d pkdarabi/brain-tumor-image-dataset-semantic-segmentation
unzip brain-tumor-image-dataset-semantic-segmentation.zip
```

**Organize the data:**

After downloading, move the `Binary` folder to `data/`:

```
MSEGA/
└── data/
    └── Binary/
        ├── train/
        │   ├── _annotations.coco.json
        │   └── *.jpg (1502 images)
        ├── valid/
        │   ├── _annotations.coco.json
        │   └── *.jpg (429 images)
        └── test/
            ├── _annotations.coco.json
            └── *.jpg (215 images)
```

> The dataset is provided by [pkdarabi](https://www.kaggle.com/pkdarabi) on Kaggle under CC BY 4.0 license.

### 3. Train the Model

**Option A: End-to-End Training (Recommended)**

```bash
python train.py
```

**Option B: Two-Stage Training (Paper Version)**

```bash
python train_primal.py
```

### 4. Evaluate the Model

**For E2E model:**

```bash
python evaluate.py --checkpoint checkpoints/best_model.pth --split test
```

**For Two-Stage model:**

```bash
python evaluate_primal.py --checkpoint checkpoints/best_model_primal.pth --split test
```

---

## Configuration

Edit `config.py` to adjust hyperparameters:

```python
# Model hyperparameters
FEATURE_DIM = 1024        # Embedding dimension
MARGIN = 1.0              # Triplet loss margin
CHANNEL_DIM = 512         # MLP hidden dimension

# Training parameters
BATCH_SIZE = 4            # Triplet batch size
ACCUMULATION_STEPS = 4    # Gradient accumulation
NUM_EPOCHS = 50
LEARNING_RATE = 0.001
IMG_SIZE = 448

# Loss weights
LAMBDA_EMB = 1.0          # Embedding loss weight
LAMBDA_REG = 300000.0     # Attention regulation normalization
```

---

## Model Architecture

```
Input Image (448x448x3)
    │
    ▼
Multi-scale Feature Extraction Block (MSFEB)
    ├── Conv 1x1 ──┐
    ├── Conv 3x3 ──┼── Concat ── BatchNorm ── ReLU
    └── Conv 5x5 ──┘
    │
    ▼
Channel Attention (CA)
    ├── Global Avg Pool ──┐
    └── Global Max Pool ──┴── MLP ── Sigmoid ── Scale
    │
    ▼
Depthwise Separable Convolution (DSCB)
    ├── Depthwise Conv
    └── Pointwise Conv
    │
    ▼
Spatial Attention (SA)
    ├── Max Pool (channel) ──┐
    └── Avg Pool (channel) ──┴── Conv ── Sigmoid ── Attention Map
    │
    ▼
Global Average Pooling
    │
    ▼
Feature Embedding (1024-dim)
```

---

## Loss Function (IELL)

**L_IELL = L_emb + L_int + L_reg** (Equation 13)

1. **Embedding Learning Loss (L_emb)** - Equation 10

   ```
   L_emb = max(0, d²(anchor, positive) - d²(anchor, negative) + margin)
   ```
2. **Interpretable Focus Loss (L_int)** - Equation 11

   ```
   L_int = 1 - (2 × att · mask) / (||att + mask||₁ + s)
   ```
3. **Attention Regulation Loss (L_reg)** - Equation 12

   ```
   L_reg = (1/λ) × ||attention||₁
   ```

---

## Training Methods

| Method            | Script              | Classifier     | Checkpoint                |
| ----------------- | ------------------- | -------------- | ------------------------- |
| End-to-End        | `train.py`        | Neural Network | `best_model.pth`        |
| Two-Stage (Paper) | `train_primal.py` | Random Forest  | `best_model_primal.pth` |

---

## Expected Performance

| Metric    | Result |
| --------- | ------ |
| Accuracy  | 98.60% |
| Precision | 98.55% |
| Recall    | 98.64% |
| F1 Score  | 98.59% |
| AUC       | 99.23% |


## Citation

If you use this code in your research, please cite our paper:

```bibtex
@article{li2025multi,
  title={Multi-scale embedding with guided attention for medical image analysis},
  author={Li, Zeyan and Peng, Yifei and Lin, Yizun},
  journal={Engineering Applications of Artificial Intelligence},
  volume={162},
  pages={112319},
  year={2025},
  publisher={Elsevier}
}
```

---

## License

This project is released for academic research purposes. Please refer to the original paper for methodology details.

If you have questions, please open an issue on GitHub.
