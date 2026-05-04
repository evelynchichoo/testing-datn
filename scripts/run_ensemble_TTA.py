"""
Inference & Evaluation with Ensemble + TTA for Chromosome Classification
Supports:
  - Single model inference
  - K-Fold ensemble with weighted TTA
"""
import sys
import os
import gc
import warnings
import argparse
import torch
import numpy as np
import pandas as pd
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from sklearn.metrics import (
    confusion_matrix, accuracy_score, cohen_kappa_score, f1_score,
    classification_report, balanced_accuracy_score,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from torch.amp import autocast

# Fix import path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

warnings.filterwarnings("ignore")

from src.config import cfg
from src.dataset import get_dataset_class
from src.model import G_MMNet
from src.augmentations import valid_tf

CHECKPOINT_DIR = cfg.OUTPUT_DIR
DEVICE = cfg.DEVICE
CLASSES = [str(i) for i in range(cfg.NUM_CLASSES)]
N_FOLDS = cfg.N_SPLITS

DatasetClass = get_dataset_class()


# =============================================================================
# 1. TTA INFERENCE
# =============================================================================
def advanced_tta_inference(model, images, metas):
    """Weighted TTA: original + flip + rotate + zoom."""
    p1 = F.softmax(model(images, metas), dim=1)
    p2 = F.softmax(model(TF.hflip(images), metas), dim=1)
    p3 = F.softmax(model(TF.vflip(images), metas), dim=1)
    p4 = F.softmax(model(torch.rot90(images, 1, [2, 3]), metas), dim=1)

    _, _, h, w = images.shape
    crop_h, crop_w = int(h * 0.85), int(w * 0.85)
    img_zoom = TF.center_crop(images, [crop_h, crop_w])
    img_zoom = TF.resize(img_zoom, [h, w], antialias=True)
    p5 = F.softmax(model(img_zoom, metas), dim=1)

    return (p1 * 0.35) + (p5 * 0.20) + (p2 * 0.15) + (p3 * 0.15) + (p4 * 0.15)


# =============================================================================
# 2. SINGLE MODEL INFERENCE
# =============================================================================
def evaluate_single(ckpt_path, test_csv):
    """Evaluate a single model checkpoint."""
    print(f"\n{'='*70}")
    print(f"EVALUATION - Single Model: {ckpt_path}")
    print(f"{'='*70}")

    # Dataset
    test_ds = DatasetClass(test_csv, img_root=cfg.IMG_ROOT, transform=valid_tf)
    test_loader = DataLoader(
        test_ds, batch_size=cfg.BATCH_SIZE * 2, shuffle=False,
        num_workers=4, pin_memory=True,
    )

    # Model
    model = G_MMNet(
        num_classes=cfg.NUM_CLASSES,
        cat_dims=cfg.DUMMY_CAT_DIMS,
        num_continuous=cfg.DUMMY_NUM_CONTINUOUS,
        use_cross_scale=cfg.USE_CROSS_SCALE,
    ).to(DEVICE)

    checkpoint = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(f"✅ Loaded checkpoint (epoch {checkpoint.get('epoch', '?')})")

    # Inference
    all_probs = []
    all_labels = []

    with torch.no_grad(), autocast("cuda"):
        for imgs, metas, labels in tqdm(test_loader, desc="Inference"):
            imgs, metas = imgs.to(DEVICE), metas.to(DEVICE)
            probs = advanced_tta_inference(model, imgs, metas)
            all_probs.append(probs.cpu().numpy())
            all_labels.append(labels.numpy())

    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)
    preds = np.argmax(all_probs, axis=1)

    # Metrics
    print_metrics(all_labels, preds)

    return all_labels, preds, all_probs


# =============================================================================
# 3. ENSEMBLE INFERENCE (K-Fold)
# =============================================================================
def evaluate_ensemble(test_csv):
    """Evaluate using K-Fold ensemble."""
    print(f"\n{'='*70}")
    print(f"EVALUATION - {N_FOLDS}-Fold Ensemble + TTA")
    print(f"{'='*70}")

    test_ds = DatasetClass(test_csv, img_root=cfg.IMG_ROOT, transform=valid_tf)
    test_loader = DataLoader(
        test_ds, batch_size=cfg.BATCH_SIZE * 2, shuffle=False,
        num_workers=4, pin_memory=True,
    )

    all_labels = test_ds.labels
    ensemble_probs = np.zeros((len(test_ds), cfg.NUM_CLASSES))
    n_loaded = 0

    for fold_id in range(1, N_FOLDS + 1):
        ckpt_path = os.path.join(CHECKPOINT_DIR, f"best_fold{fold_id}.pth")
        if not os.path.exists(ckpt_path):
            print(f"⚠️ Skip Fold {fold_id} (not found)")
            continue

        model = G_MMNet(
            num_classes=cfg.NUM_CLASSES,
            cat_dims=cfg.DUMMY_CAT_DIMS,
            num_continuous=cfg.DUMMY_NUM_CONTINUOUS,
            use_cross_scale=cfg.USE_CROSS_SCALE,
        ).to(DEVICE)

        try:
            checkpoint = torch.load(ckpt_path, map_location=DEVICE)
            model.load_state_dict(checkpoint["model_state_dict"])
            model.eval()
            print(f"  ✅ Fold {fold_id} loaded")
            n_loaded += 1
        except Exception as e:
            print(f"  ❌ Fold {fold_id} error: {e}")
            continue

        fold_probs = []
        with torch.no_grad(), autocast("cuda"):
            for imgs, metas, _ in tqdm(test_loader, leave=False, desc=f"Fold {fold_id}"):
                imgs, metas = imgs.to(DEVICE), metas.to(DEVICE)
                probs = advanced_tta_inference(model, imgs, metas)
                fold_probs.append(probs.cpu().numpy())

        ensemble_probs += np.concatenate(fold_probs)
        del model
        torch.cuda.empty_cache()
        gc.collect()

    if n_loaded == 0:
        print("❌ No checkpoints found!")
        return

    ensemble_probs /= n_loaded
    preds = np.argmax(ensemble_probs, axis=1)

    print_metrics(all_labels, preds)

    return all_labels, preds, ensemble_probs


# =============================================================================
# 4. METRICS & VISUALIZATION
# =============================================================================
def print_metrics(labels, preds):
    """Print classification metrics and save confusion matrix."""
    print(f"\n{'='*60}")
    print("CLASSIFICATION REPORT")
    print(f"{'='*60}")
    print(classification_report(labels, preds, target_names=CLASSES, digits=4))

    acc = accuracy_score(labels, preds)
    bacc = balanced_accuracy_score(labels, preds)
    kappa = cohen_kappa_score(labels, preds)
    f1 = f1_score(labels, preds, average="weighted", zero_division=0)

    print(f"Accuracy:          {acc*100:.2f}%")
    print(f"Balanced Accuracy: {bacc*100:.2f}%")
    print(f"Kappa:             {kappa*100:.2f}%")
    print(f"Weighted F1:       {f1*100:.2f}%")

    # Confusion Matrix
    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix (Acc={acc*100:.2f}%, Kappa={kappa*100:.2f}%)")
    plt.tight_layout()

    cm_path = os.path.join(cfg.OUTPUT_DIR, "confusion_matrix.png")
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)
    print(f"\n✅ Confusion matrix saved: {cm_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate J-MambaNet for Chromosome")
    parser.add_argument(
        "--mode", type=str, default="single",
        choices=["single", "ensemble"],
        help="'single' for single checkpoint, 'ensemble' for K-fold ensemble",
    )
    parser.add_argument(
        "--ckpt", type=str, default=os.path.join(cfg.OUTPUT_DIR, "best_model.pth"),
        help="Path to checkpoint (for single mode)",
    )
    parser.add_argument(
        "--test_csv", type=str, default=cfg.CSV_TEST,
        help="Path to test CSV file",
    )
    args = parser.parse_args()

    if args.mode == "ensemble":
        evaluate_ensemble(args.test_csv)
    else:
        evaluate_single(args.ckpt, args.test_csv)
