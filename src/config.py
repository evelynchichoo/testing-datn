# ===============================================================
# CONFIG - J-MambaNet adapted for Chromosome Classification (24 classes)
# ===============================================================
import os
import torch

class Config:
    # ============ DATA & PATHS (CHROMOSOME) ===========
    # Đường dẫn đến file CSV chứa cột: image_dir, label (0-23)
    CSV_TRAIN = "data/train.csv"
    CSV_VALID = "data/valid.csv"
    CSV_TEST  = "data/test.csv"
    
    # Thư mục gốc chứa ảnh (nếu image_dir trong CSV là relative path)
    IMG_ROOT = ""  # Để trống nếu CSV chứa absolute path
    
    OUTPUT_DIR = "checkpoints"
    
    RESUME_CHECKPOINT = None  # Đặt path nếu muốn resume training
    
    DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    SEED = 42
    N_SPLITS = 5  # Số folds cho cross-validation
    
    # ============ MODEL ARCHITECTURE ===========
    NUM_CLASSES = 24          # 24 loại chromosome
    IN_CHANNELS = 1           # Ảnh grayscale chromosome
    IMG_SIZE = 224            # Resize về 224x224
    META_DIM = 256            # Giữ nguyên kiến trúc gốc
    D_MODEL = 512             # Dimension của Mamba blocks
    NUM_MAMBA_LAYERS = 6      # Số Bidirectional Mamba blocks
    
    # Dummy metadata dims (giữ nguyên kiến trúc, truyền zeros)
    DUMMY_CAT_DIMS = [2]      # 1 categorical feature giả với 2 classes
    DUMMY_NUM_CONTINUOUS = 1  # 1 numerical feature giả
    
    # Các tham số kiến trúc giữ nguyên từ J-MambaNet gốc
    USE_CROSS_SCALE = False
    
    # ============ REGULARIZATION ===========
    META_DROPOUT = 0.15
    FUSION_DROPOUT = 0.15
    META_FEATURE_DROPOUT_RATE = 0.1
    MODALITY_DROPOUT_RATE = 0.15
    STOCHASTIC_DEPTH_RATE = 0.05
    
    # ============ TRAINING ===========
    BATCH_SIZE = 32
    EPOCHS = 200
    PATIENCE = 30             # Early stopping patience
    FOLDS_TO_RUN = [0, 1, 2, 3, 4]
    
    # ============ LOSS & STRATEGY ===========
    USE_HYBRID_LOSS = False
    LABEL_SMOOTHING = 0.05
    USE_FOCAL_LOSS = True
    FOCAL_LOSS_GAMMA = 2.0
    
    # ============ OPTIMIZER ===========
    LR_HEAD = 2e-4
    LR_BACKBONE = 2e-5
    WEIGHT_DECAY = 1e-4
    GRAD_CLIP = 1.0
    
    # ============ SCHEDULER ===========
    WARMUP_EPOCHS = 5
    
    # ============ AMP (Mixed Precision) ===========
    USE_AMP = True
    
    # ============ TTA (Test-Time Augmentation) ===========
    USE_TTA = True

cfg = Config()

# Tạo thư mục output nếu chưa có
os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

print(f"✅ Config (Chromosome 24-class) Ready:")
print(f"   Device: {cfg.DEVICE}")
print(f"   Classes: {cfg.NUM_CLASSES} | Input Channels: {cfg.IN_CHANNELS}")
print(f"   Image Size: {cfg.IMG_SIZE} | Batch Size: {cfg.BATCH_SIZE}")
