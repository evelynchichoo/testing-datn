# ===============================================================
# DATASET - Chromosome Image Classification (24 classes)
# ===============================================================
import os
import numpy as np
import pandas as pd
import cv2
import torch
from torch.utils.data import Dataset
from PIL import Image
from src.config import cfg

print("=" * 70)
print("DATASET: Chromosome Classification (24 classes, Grayscale)")
print("=" * 70)


class ChromosomeDataset(Dataset):
    """
    Dataset cho ảnh chromosome.
    
    Hỗ trợ 2 định dạng CSV:
      1. Có cột 'image_dir' và 'label' (từ project chromosome gốc)
      2. Có cột 'image_path' và 'label'
    
    Ảnh chromosome là grayscale, được crop foreground rồi resize về IMG_SIZE.
    """

    def __init__(self, csv_path, img_root="", transform=None, resize_mode="scale_up"):
        """
        Args:
            csv_path: đường dẫn đến file CSV
            img_root: thư mục gốc chứa ảnh (nếu path trong CSV là relative)
            transform: albumentations transform
            resize_mode: 'scale_up' | 'adapt' | 'padding'
        """
        self.img_root = img_root
        self.transform = transform
        self.resize_mode = resize_mode

        # Đọc CSV
        df = pd.read_csv(csv_path)
        
        # Xác định tên cột ảnh
        if "image_dir" in df.columns:
            self.img_col = "image_dir"
        elif "image_path" in df.columns:
            self.img_col = "image_path"
        elif "filepath" in df.columns:
            self.img_col = "filepath"
        else:
            # Mặc định lấy cột thứ 2 (index 1)
            self.img_col = df.columns[1]

        self.data = df
        self.labels = df["label"].values.astype(np.int64)
        
        print(f"  [Dataset] Loaded {len(self.data)} samples from {csv_path}")
        print(f"  [Dataset] Labels range: {self.labels.min()} - {self.labels.max()}")

    def __len__(self):
        return len(self.data)

    def _load_and_preprocess(self, img_path):
        """Load ảnh chromosome, crop foreground, convert to RGB cho augmentation."""
        # Đọc ảnh
        img = cv2.imread(img_path)
        if img is None:
            # Fallback: tạo ảnh đen
            img = np.zeros((cfg.IMG_SIZE, cfg.IMG_SIZE, 3), dtype=np.uint8)
            return img

        # Crop foreground (chromosome trên nền đen)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        index = np.where(gray > 0)
        
        if len(index[0]) == 0:
            # Ảnh toàn đen
            img_rgb = np.zeros((cfg.IMG_SIZE, cfg.IMG_SIZE, 3), dtype=np.uint8)
            return img_rgb

        x_min, x_max = int(max(0, index[0].min())), int(index[0].max())
        y_min, y_max = int(max(0, index[1].min())), int(index[1].max())
        cropped = gray[x_min : x_max + 1, y_min : y_max + 1]

        # Resize
        cropped_resized = cv2.resize(
            cropped, (cfg.IMG_SIZE, cfg.IMG_SIZE), interpolation=cv2.INTER_LINEAR
        )

        # Convert grayscale → 3-channel (cho compatibility với pretrained backbone)
        img_rgb = np.stack([cropped_resized] * 3, axis=-1)  # (H, W, 3)
        
        return img_rgb

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_path = str(row[self.img_col])

        # Nối với root dir nếu cần
        if self.img_root and not os.path.isabs(img_path):
            img_path = os.path.join(self.img_root, img_path)

        # Load và preprocess ảnh
        img = self._load_and_preprocess(img_path)

        # Augmentation
        if self.transform:
            img = self.transform(image=img)["image"]
        else:
            # Nếu không có transform, convert thủ công
            img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0

        # Label
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        
        # Dummy metadata vector (giữ nguyên interface với model)
        dummy_meta = torch.zeros(
            cfg.DUMMY_NUM_CONTINUOUS + len(cfg.DUMMY_CAT_DIMS), dtype=torch.float32
        )

        return img, dummy_meta, label


class ChromosomeDatasetGray(ChromosomeDataset):
    """
    Variant: trả ảnh 1 channel (grayscale) thay vì 3 channel.
    Sử dụng khi cfg.IN_CHANNELS = 1.
    """

    def _load_and_preprocess(self, img_path):
        img = cv2.imread(img_path)
        if img is None:
            return np.zeros((cfg.IMG_SIZE, cfg.IMG_SIZE, 1), dtype=np.uint8)

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        index = np.where(gray > 0)

        if len(index[0]) == 0:
            return np.zeros((cfg.IMG_SIZE, cfg.IMG_SIZE, 1), dtype=np.uint8)

        x_min, x_max = int(max(0, index[0].min())), int(index[0].max())
        y_min, y_max = int(max(0, index[1].min())), int(index[1].max())
        cropped = gray[x_min : x_max + 1, y_min : y_max + 1]

        cropped_resized = cv2.resize(
            cropped, (cfg.IMG_SIZE, cfg.IMG_SIZE), interpolation=cv2.INTER_LINEAR
        )

        return np.expand_dims(cropped_resized, axis=-1)  # (H, W, 1)


def get_dataset_class():
    """Trả về class Dataset phù hợp dựa trên IN_CHANNELS."""
    if cfg.IN_CHANNELS == 1:
        return ChromosomeDatasetGray
    else:
        return ChromosomeDataset


print("✅ Chromosome Dataset loaded")
print("=" * 70 + "\n")
