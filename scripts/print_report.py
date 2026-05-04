"""
Generate detailed evaluation report for chromosome classification.
"""
import sys
import os
import argparse
import torch
import numpy as np
import pandas as pd
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, cohen_kappa_score, f1_score,
    balanced_accuracy_score,
)
from torch.amp import autocast
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from src.config import cfg
from src.dataset import get_dataset_class
from src.model import G_MMNet
from src.augmentations import valid_tf

DatasetClass = get_dataset_class()
CLASSES = [str(i) for i in range(cfg.NUM_CLASSES)]


def generate_report(ckpt_path, test_csv, output_dir="reports"):
    os.makedirs(output_dir, exist_ok=True)

    # Load model
    model = G_MMNet(
        num_classes=cfg.NUM_CLASSES,
        cat_dims=cfg.DUMMY_CAT_DIMS,
        num_continuous=cfg.DUMMY_NUM_CONTINUOUS,
    ).to(cfg.DEVICE)
    
    checkpoint = torch.load(ckpt_path, map_location=cfg.DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Dataset
    test_ds = DatasetClass(test_csv, img_root=cfg.IMG_ROOT, transform=valid_tf)
    test_loader = DataLoader(
        test_ds, batch_size=cfg.BATCH_SIZE * 2, shuffle=False,
        num_workers=4, pin_memory=True,
    )

    # Inference
    all_probs = []
    all_labels = []

    with torch.no_grad(), autocast("cuda"):
        for imgs, metas, labels in tqdm(test_loader, desc="Inference"):
            imgs, metas = imgs.to(cfg.DEVICE), metas.to(cfg.DEVICE)
            logits = model(imgs, metas)
            probs = F.softmax(logits, dim=1)
            all_probs.append(probs.cpu().numpy())
            all_labels.append(labels.numpy())

    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)
    preds = np.argmax(all_probs, axis=1)

    # 1. Classification Report
    report = classification_report(all_labels, preds, target_names=CLASSES, digits=4)
    print(report)
    
    with open(os.path.join(output_dir, "classification_report.txt"), "w") as f:
        f.write(report)
        f.write(f"\nAccuracy: {accuracy_score(all_labels, preds)*100:.2f}%\n")
        f.write(f"Kappa: {cohen_kappa_score(all_labels, preds)*100:.2f}%\n")
        f.write(f"Weighted F1: {f1_score(all_labels, preds, average='weighted')*100:.2f}%\n")

    # 2. Confusion Matrix
    cm = confusion_matrix(all_labels, preds)
    fig, ax = plt.subplots(figsize=(16, 14))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES, ax=ax)
    ax.set_xlabel("Predicted", fontsize=14)
    ax.set_ylabel("True", fontsize=14)
    ax.set_title("Chromosome Classification - Confusion Matrix", fontsize=16)
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=150)
    plt.close(fig)

    # 3. Per-class accuracy
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    fig, ax = plt.subplots(figsize=(14, 6))
    bars = ax.bar(CLASSES, per_class_acc * 100, color="steelblue")
    ax.set_xlabel("Chromosome Class", fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title("Per-Class Accuracy", fontsize=14)
    ax.set_ylim(0, 105)
    for bar, acc in zip(bars, per_class_acc):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{acc*100:.1f}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "per_class_accuracy.png"), dpi=150)
    plt.close(fig)

    print(f"\n✅ Reports saved to: {output_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default=os.path.join(cfg.OUTPUT_DIR, "best_model.pth"))
    parser.add_argument("--test_csv", type=str, default=cfg.CSV_TEST)
    parser.add_argument("--output_dir", type=str, default="reports")
    args = parser.parse_args()
    
    generate_report(args.ckpt, args.test_csv, args.output_dir)
