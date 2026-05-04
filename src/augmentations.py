# ===============================================================
# AUGMENTATIONS - Chromosome Classification
# ===============================================================
import albumentations as A
from albumentations.pytorch import ToTensorV2
from src.config import cfg

print("=" * 70)
print("AUGMENTATIONS: Chromosome (Grayscale-friendly)")
print("=" * 70)

if cfg.IN_CHANNELS == 1:
    # Grayscale: không dùng HueSaturationValue, normalize cho 1 channel
    train_tf = A.Compose([
        A.Resize(height=cfg.IMG_SIZE, width=cfg.IMG_SIZE, p=1.0),
        A.RandomResizedCrop(
            size=(cfg.IMG_SIZE, cfg.IMG_SIZE), scale=(0.85, 1.0), p=0.5
        ),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Rotate(limit=45, p=0.7),
        A.GridDistortion(num_steps=5, distort_limit=0.3, p=0.2),
        A.RandomBrightnessContrast(
            brightness_limit=0.2, contrast_limit=0.2, p=0.5
        ),
        A.GaussNoise(p=0.2),
        A.Normalize(mean=[0.5], std=[0.5]),
        ToTensorV2(),
    ])

    valid_tf = A.Compose([
        A.Resize(height=cfg.IMG_SIZE, width=cfg.IMG_SIZE),
        A.Normalize(mean=[0.5], std=[0.5]),
        ToTensorV2(),
    ])
else:
    # RGB (3-channel): chromosome grayscale duplicated to 3 channels
    train_tf = A.Compose([
        A.Resize(height=cfg.IMG_SIZE, width=cfg.IMG_SIZE, p=1.0),
        A.RandomResizedCrop(
            size=(cfg.IMG_SIZE, cfg.IMG_SIZE), scale=(0.85, 1.0), p=0.5
        ),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Rotate(limit=45, p=0.7),
        A.GridDistortion(num_steps=5, distort_limit=0.3, p=0.2),
        A.RandomBrightnessContrast(
            brightness_limit=0.2, contrast_limit=0.2, p=0.5
        ),
        A.GaussNoise(p=0.2),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

    valid_tf = A.Compose([
        A.Resize(height=cfg.IMG_SIZE, width=cfg.IMG_SIZE),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

print("✅ train_tf & valid_tf created")
print("=" * 70 + "\n")
