# J-MambaNet for Chromosome Classification (24 Classes)

Adapted from **J-MambaNet** (Bidirectional State Space Models) for **chromosome image classification** with 24 classes.

## Overview

This project adapts the J-MambaNet architecture — originally designed for multimodal skin lesion classification — to classify individual chromosome images into 24 classes (chromosomes 1–22, X, Y). The metadata-related components have been removed while preserving the core model architecture:

- **DenseNet-121 Stem** for multi-scale feature extraction
- **Bidirectional Mamba Blocks** for global context modeling with O(N) complexity  
- **Adaptive FiLM Modulation** (preserved as architecture, uses learnable dummy vector)
- **V-JEPA Regularization** with Semantic Block Masking to prevent overfitting

## Project Structure

```
J-manbanet-chromosome/
├── scripts/
│   ├── train.py                # Training (single split / K-fold CV)
│   └── run_ensemble_TTA.py     # Inference with ensemble + TTA
├── src/
│   ├── config.py               # All hyperparameters
│   ├── dataset.py              # Chromosome dataset (grayscale, 24 classes)
│   ├── augmentations.py        # Data augmentation pipelines
│   ├── model.py                # J-MambaNet architecture (unchanged)
│   ├── engine.py               # Training & validation loops
│   └── utils.py                # FocalLoss, metrics, seeding
├── data/                       # (User provides)
│   ├── train.csv
│   ├── valid.csv
│   └── test.csv
├── checkpoints/                # Saved model weights
├── requirements.txt
└── README.md
```

## Data Format

CSV files must contain at least 2 columns:

| Column | Description |
|--------|-------------|
| `image_dir` (or `image_path`) | Path to chromosome image file |
| `label` | Integer label 0–23 |

Example `train.csv`:
```csv
,image_dir,label
0,/path/to/chromosome_001.jpg,5
1,/path/to/chromosome_002.jpg,12
```

Images should be grayscale chromosome images on a dark background. The pipeline automatically crops the foreground and resizes to 224×224.

## Local Setup

```bash
# 1. Clone
git clone https://github.com/TriLe1016/J-manbanet.git
cd J-manbanet

# 2. Environment
conda create -n jmamba python=3.9 -y
conda activate jmamba

# 3. PyTorch (match your CUDA version)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 4. Mamba SSM
pip install mamba-ssm==1.1.0

# 5. Other requirements
pip install -r requirements.txt
```

## Usage

### Training (Single Split)
```bash
python scripts/train.py --mode single
```

### Training (K-Fold Cross-Validation)
```bash
python scripts/train.py --mode kfold
```

### Inference (Single Model)
```bash
python scripts/run_ensemble_TTA.py --mode single --ckpt checkpoints/best_model.pth --test_csv data/test.csv
```

### Inference (K-Fold Ensemble)
```bash
python scripts/run_ensemble_TTA.py --mode ensemble --test_csv data/test.csv
```

## Configuration

Edit `src/config.py` to customize:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `NUM_CLASSES` | 24 | Number of chromosome types |
| `IN_CHANNELS` | 1 | 1 for grayscale, 3 for RGB |
| `IMG_SIZE` | 224 | Input image size |
| `BATCH_SIZE` | 32 | Batch size |
| `EPOCHS` | 200 | Max training epochs |
| `PATIENCE` | 30 | Early stopping patience |
| `LR_HEAD` | 2e-4 | Learning rate for head layers |
| `LR_BACKBONE` | 2e-5 | Learning rate for backbone |
| `USE_FOCAL_LOSS` | True | Use Focal Loss (good for imbalanced data) |
| `NUM_MAMBA_LAYERS` | 6 | Number of Bi-Mamba blocks |

---

## 🚀 Running on Google Colab

### Step 1: Setup Environment

```python
# Cell 1: Check GPU
!nvidia-smi

# Cell 2: Clone repository
!git clone https://github.com/TriLe1016/J-manbanet.git
%cd J-manbanet

# Cell 3: Install dependencies
!pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
!pip install mamba-ssm==1.1.0 causal-conv1d>=1.1.0
!pip install -r requirements.txt
```

### Step 2: Upload Data

**Option A: Google Drive**
```python
from google.colab import drive
drive.mount('/content/drive')

# Giả sử data nằm trong Drive
!cp -r "/content/drive/MyDrive/chromosome_data/train.csv" data/
!cp -r "/content/drive/MyDrive/chromosome_data/valid.csv" data/
!cp -r "/content/drive/MyDrive/chromosome_data/test.csv" data/
```

**Option B: Upload trực tiếp**
```python
from google.colab import files
uploaded = files.upload()  # Upload train.csv, valid.csv, test.csv
!mkdir -p data
!mv *.csv data/
```

### Step 3: Update Config Paths

```python
# Cell: Sửa config cho Colab
import importlib

# Sửa paths trong config
config_content = """
import os
import torch

class Config:
    # DATA PATHS (Colab)
    CSV_TRAIN = "data/train.csv"
    CSV_VALID = "data/valid.csv"
    CSV_TEST  = "data/test.csv"
    IMG_ROOT = ""  # Để trống nếu CSV chứa absolute path
    OUTPUT_DIR = "checkpoints"
    RESUME_CHECKPOINT = None
    
    DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    SEED = 42
    N_SPLITS = 5
    
    # MODEL
    NUM_CLASSES = 24
    IN_CHANNELS = 1
    IMG_SIZE = 224
    META_DIM = 256
    D_MODEL = 512
    NUM_MAMBA_LAYERS = 6
    DUMMY_CAT_DIMS = [2]
    DUMMY_NUM_CONTINUOUS = 1
    USE_CROSS_SCALE = False
    
    # REGULARIZATION
    META_DROPOUT = 0.15
    FUSION_DROPOUT = 0.15
    META_FEATURE_DROPOUT_RATE = 0.1
    MODALITY_DROPOUT_RATE = 0.15
    STOCHASTIC_DEPTH_RATE = 0.05
    
    # TRAINING
    BATCH_SIZE = 32        # Giảm nếu OOM trên Colab
    EPOCHS = 100           # Giảm cho Colab
    PATIENCE = 20
    FOLDS_TO_RUN = [0]     # Chỉ chạy 1 fold trên Colab cho nhanh
    
    # LOSS
    USE_HYBRID_LOSS = False
    LABEL_SMOOTHING = 0.05
    USE_FOCAL_LOSS = True
    FOCAL_LOSS_GAMMA = 2.0
    
    # OPTIMIZER
    LR_HEAD = 2e-4
    LR_BACKBONE = 2e-5
    WEIGHT_DECAY = 1e-4
    GRAD_CLIP = 1.0
    WARMUP_EPOCHS = 5
    
    # AMP & TTA
    USE_AMP = True
    USE_TTA = True

cfg = Config()
os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
"""

with open("src/config.py", "w") as f:
    f.write(config_content)

print("✅ Config updated for Colab!")
```

### Step 4: Train

```python
# Train (single split)
!python scripts/train.py --mode single
```

Hoặc K-Fold:
```python
# Train (1 fold để test nhanh)
!python scripts/train.py --mode kfold
```

### Step 5: Evaluate

```python
# Đánh giá trên test set
!python scripts/run_ensemble_TTA.py --mode single \
    --ckpt checkpoints/best_model.pth \
    --test_csv data/test.csv
```

### Step 6: Download Results

```python
from google.colab import files

# Download best model
files.download('checkpoints/best_model.pth')

# Download confusion matrix
files.download('checkpoints/confusion_matrix.png')
```

### Troubleshooting Colab

| Problem | Solution |
|---------|----------|
| CUDA OOM | Giảm `BATCH_SIZE` xuống 16 hoặc 8 |
| `mamba-ssm` install lỗi | Thử: `!pip install mamba-ssm --no-build-isolation` |
| `causal-conv1d` lỗi | `!pip install causal-conv1d>=1.1.0 --no-build-isolation` |
| Colab disconnect | Dùng `cfg.RESUME_CHECKPOINT` để resume training |
| Import error | Chạy `%cd J-manbanet` trước |

### Full Colab Notebook (Copy-Paste)

```python
# ============================================================
# CELL 1: SETUP
# ============================================================
!nvidia-smi
!git clone https://github.com/TriLe1016/J-manbanet.git
%cd J-manbanet

!pip install -q torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
!pip install -q mamba-ssm==1.1.0 causal-conv1d>=1.1.0
!pip install -q -r requirements.txt

# ============================================================
# CELL 2: UPLOAD DATA
# ============================================================
from google.colab import drive
drive.mount('/content/drive')

# Sửa đường dẫn cho phù hợp
!mkdir -p data
!cp "/content/drive/MyDrive/YOUR_FOLDER/train.csv" data/
!cp "/content/drive/MyDrive/YOUR_FOLDER/valid.csv" data/
!cp "/content/drive/MyDrive/YOUR_FOLDER/test.csv" data/

# ============================================================
# CELL 3: TRAIN
# ============================================================
!python scripts/train.py --mode single

# ============================================================
# CELL 4: EVALUATE
# ============================================================
!python scripts/run_ensemble_TTA.py --mode single \
    --ckpt checkpoints/best_model.pth \
    --test_csv data/test.csv

# ============================================================
# CELL 5: DOWNLOAD RESULTS
# ============================================================
from google.colab import files
files.download('checkpoints/best_model.pth')
files.download('checkpoints/confusion_matrix.png')
```

## Changes from Original J-MambaNet

| Component | Original (Skin Lesion) | Modified (Chromosome) |
|-----------|----------------------|----------------------|
| Input | RGB images + metadata (age, sex, location) | Grayscale chromosome images |
| Classes | 7 (skin lesion types) | 24 (chromosome types) |
| Metadata | Real clinical metadata → MetaEncoder → FiLM | Dummy zeros → MetaEncoder → FiLM (identity-like) |
| Dataset | HAM10000 with multimodal loading | Simple image + label CSV |
| Architecture | **Unchanged** | **Unchanged** |

The model architecture (DenseNet Stem → Bi-Mamba Tower → Classifier) is **100% preserved**. Only the data pipeline and metadata handling changed.

## Citation

```bibtex
@article{jmambanet2026,
  title={J-MambaNet: Integrating Bidirectional State Space Models with Adaptive Fusion for Skin Lesion Classification},
  author={Le Minh Tri},
  journal={Biomedical Signal Processing and Control (BSPC)},
  year={2026}
}
```
