"""
Train J-MambaNet for Chromosome Classification (24 classes)
Supports both:
  - Simple train/valid split (using CSV_TRAIN + CSV_VALID from config)
  - K-Fold cross-validation
"""
import sys
import os

# Fix import path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import time
import gc
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from sklearn.model_selection import StratifiedKFold

from src.config import cfg
from src.utils import seed_everything, FocalLoss
from src.dataset import get_dataset_class
from src.augmentations import train_tf, valid_tf
from src.model import G_MMNet
from src.engine import train_one_epoch, valid_one_epoch

seed_everything(cfg.SEED)

DatasetClass = get_dataset_class()


def train_single_split():
    """Train with predefined train/valid CSV files."""
    print("=" * 70)
    print(f"TRAINING - J-MambaNet for Chromosome (Single Split)")
    print(f"Device: {cfg.DEVICE}")
    print("=" * 70)

    # 1. Datasets & Dataloaders
    train_ds = DatasetClass(cfg.CSV_TRAIN, img_root=cfg.IMG_ROOT, transform=train_tf)
    val_ds = DatasetClass(cfg.CSV_VALID, img_root=cfg.IMG_ROOT, transform=valid_tf)

    train_loader = DataLoader(
        train_ds, batch_size=cfg.BATCH_SIZE, shuffle=True,
        num_workers=4, persistent_workers=True, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.BATCH_SIZE * 2, shuffle=False,
        num_workers=4, persistent_workers=True, pin_memory=True,
    )
    print(f"✅ Train: {len(train_ds)} | Val: {len(val_ds)}")

    # 2. Loss
    if cfg.USE_FOCAL_LOSS:
        criterion = FocalLoss(
            gamma=cfg.FOCAL_LOSS_GAMMA, label_smoothing=cfg.LABEL_SMOOTHING
        ).to(cfg.DEVICE)
        print(f"✅ FocalLoss (gamma={cfg.FOCAL_LOSS_GAMMA}, LS={cfg.LABEL_SMOOTHING})")
    else:
        criterion = nn.CrossEntropyLoss(
            label_smoothing=cfg.LABEL_SMOOTHING
        ).to(cfg.DEVICE)
        print(f"✅ CrossEntropyLoss (LS={cfg.LABEL_SMOOTHING})")

    # 3. Model
    model = G_MMNet(
        num_classes=cfg.NUM_CLASSES,
        cat_dims=cfg.DUMMY_CAT_DIMS,
        num_continuous=cfg.DUMMY_NUM_CONTINUOUS,
        use_cross_scale=cfg.USE_CROSS_SCALE,
    ).to(cfg.DEVICE)

    # 4. Optimizer (2-part: backbone + head)
    backbone_params = []
    head_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "backbone" in name:
            backbone_params.append(param)
        else:
            head_params.append(param)

    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": cfg.LR_BACKBONE, "weight_decay": cfg.WEIGHT_DECAY},
        {"params": head_params, "lr": cfg.LR_HEAD, "weight_decay": cfg.WEIGHT_DECAY},
    ])

    # 5. Scheduler: Warmup + Cosine
    total_steps = cfg.EPOCHS * len(train_loader)
    warmup_steps = cfg.WARMUP_EPOCHS * len(train_loader)
    warmup_scheduler = LinearLR(optimizer, start_factor=0.1, total_iters=warmup_steps)
    cosine_scheduler = CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps)
    scheduler = SequentialLR(
        optimizer, schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_steps],
    )

    # 6. Resume checkpoint
    start_epoch = 1
    if cfg.RESUME_CHECKPOINT and os.path.exists(cfg.RESUME_CHECKPOINT):
        ckpt = torch.load(cfg.RESUME_CHECKPOINT, map_location=cfg.DEVICE)
        model.load_state_dict(ckpt["model_state_dict"])
        start_epoch = ckpt.get("epoch", 0) + 1
        print(f"✅ Resumed from epoch {start_epoch}")

    # 7. Training loop
    best_kappa = 0
    best_acc = 0
    patience_counter = 0

    for epoch in range(start_epoch, cfg.EPOCHS + 1):
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, cfg.DEVICE, epoch, scheduler
        )
        val_loss, metrics = valid_one_epoch(
            model, val_loader, criterion, cfg.DEVICE
        )

        lr_now = optimizer.param_groups[1]["lr"]

        if np.isnan(train_loss) or np.isnan(val_loss):
            print(f"❌ NaN loss at epoch {epoch}. Stopping.")
            break

        print(
            f"Ep {epoch:3d} | T_Loss: {train_loss:.4f} | V_Loss: {val_loss:.4f} | "
            f"LR: {lr_now:.1e} | Kappa: {metrics['Kappa']*100:.2f}% | "
            f"F1: {metrics['F1-Score']*100:.2f}% | Acc: {metrics['Accuracy']*100:.2f}%"
        )

        # Save best
        if metrics["Kappa"] > best_kappa:
            best_kappa = metrics["Kappa"]
            best_acc = metrics["Accuracy"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "best_kappa": best_kappa,
                },
                os.path.join(cfg.OUTPUT_DIR, "best_model.pth"),
            )
            print(
                f"  🏆 NEW BEST! Kappa: {best_kappa*100:.2f}% | "
                f"F1: {metrics['F1-Score']*100:.2f}% | Acc: {best_acc*100:.2f}%"
            )
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= cfg.PATIENCE:
                print(f"\n  🛑 Early stopping at epoch {epoch}")
                break

    print(f"\n{'='*70}")
    print(f"✅ Training complete. Best Kappa: {best_kappa*100:.2f}% | Best Acc: {best_acc*100:.2f}%")
    print(f"{'='*70}")


def train_kfold():
    """Train with K-Fold cross-validation (combine train+valid CSV)."""
    print("=" * 70)
    print(f"TRAINING - J-MambaNet for Chromosome (K-Fold CV)")
    print(f"Device: {cfg.DEVICE} | Folds: {cfg.FOLDS_TO_RUN}")
    print("=" * 70)

    # Combine train + valid into one DataFrame
    dfs = []
    for csv_path in [cfg.CSV_TRAIN, cfg.CSV_VALID]:
        if os.path.exists(csv_path):
            dfs.append(pd.read_csv(csv_path))
    df_full = pd.concat(dfs, ignore_index=True)

    # Determine image column name
    img_col = "image_dir"
    for col in ["image_dir", "image_path", "filepath"]:
        if col in df_full.columns:
            img_col = col
            break

    labels = df_full["label"].values
    skf = StratifiedKFold(n_splits=cfg.N_SPLITS, shuffle=True, random_state=cfg.SEED)
    splits = list(skf.split(df_full, labels))

    print(f"✅ Total samples: {len(df_full)} | Folds: {cfg.N_SPLITS}")

    all_fold_metrics = []

    for fold_id in cfg.FOLDS_TO_RUN:
        train_idx, val_idx = splits[fold_id]

        print(f"\n{'='*80}")
        print(f"🔥 FOLD {fold_id + 1}/{cfg.N_SPLITS}")
        print(f"{'='*80}")

        # Save temporary CSVs for this fold
        fold_dir = os.path.join(cfg.OUTPUT_DIR, f"fold_{fold_id}")
        os.makedirs(fold_dir, exist_ok=True)

        train_csv = os.path.join(fold_dir, "train.csv")
        val_csv = os.path.join(fold_dir, "valid.csv")
        df_full.iloc[train_idx].to_csv(train_csv, index=False)
        df_full.iloc[val_idx].to_csv(val_csv, index=False)

        # Create datasets
        train_ds = DatasetClass(train_csv, img_root=cfg.IMG_ROOT, transform=train_tf)
        val_ds = DatasetClass(val_csv, img_root=cfg.IMG_ROOT, transform=valid_tf)

        train_loader = DataLoader(
            train_ds, batch_size=cfg.BATCH_SIZE, shuffle=True,
            num_workers=4, persistent_workers=True, pin_memory=True,
        )
        val_loader = DataLoader(
            val_ds, batch_size=cfg.BATCH_SIZE * 2, shuffle=False,
            num_workers=4, persistent_workers=True, pin_memory=True,
        )

        print(f"  Train: {len(train_ds)} | Val: {len(val_ds)}")

        # Loss
        if cfg.USE_FOCAL_LOSS:
            criterion = FocalLoss(
                gamma=cfg.FOCAL_LOSS_GAMMA, label_smoothing=cfg.LABEL_SMOOTHING
            ).to(cfg.DEVICE)
        else:
            criterion = nn.CrossEntropyLoss(
                label_smoothing=cfg.LABEL_SMOOTHING
            ).to(cfg.DEVICE)

        # Model
        model = G_MMNet(
            num_classes=cfg.NUM_CLASSES,
            cat_dims=cfg.DUMMY_CAT_DIMS,
            num_continuous=cfg.DUMMY_NUM_CONTINUOUS,
            use_cross_scale=cfg.USE_CROSS_SCALE,
        ).to(cfg.DEVICE)

        # Optimizer
        backbone_params = []
        head_params = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if "backbone" in name:
                backbone_params.append(param)
            else:
                head_params.append(param)

        optimizer = torch.optim.AdamW([
            {"params": backbone_params, "lr": cfg.LR_BACKBONE, "weight_decay": cfg.WEIGHT_DECAY},
            {"params": head_params, "lr": cfg.LR_HEAD, "weight_decay": cfg.WEIGHT_DECAY},
        ])

        total_steps = cfg.EPOCHS * len(train_loader)
        warmup_steps = cfg.WARMUP_EPOCHS * len(train_loader)
        warmup_scheduler = LinearLR(optimizer, start_factor=0.1, total_iters=warmup_steps)
        cosine_scheduler = CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps)
        scheduler = SequentialLR(
            optimizer, schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_steps],
        )

        # Training loop
        best_kappa = 0
        best_acc = 0
        best_f1 = 0
        patience_counter = 0

        for epoch in range(1, cfg.EPOCHS + 1):
            train_loss = train_one_epoch(
                model, train_loader, criterion, optimizer, cfg.DEVICE, epoch, scheduler
            )
            val_loss, metrics = valid_one_epoch(
                model, val_loader, criterion, cfg.DEVICE
            )

            lr_now = optimizer.param_groups[1]["lr"]

            if np.isnan(train_loss) or np.isnan(val_loss):
                print(f"❌ NaN loss at epoch {epoch}. Stopping fold.")
                break

            print(
                f"Ep {epoch:3d} | T_Loss: {train_loss:.4f} | V_Loss: {val_loss:.4f} | "
                f"LR: {lr_now:.1e} | Kappa: {metrics['Kappa']*100:.2f}% | "
                f"F1: {metrics['F1-Score']*100:.2f}% | Acc: {metrics['Accuracy']*100:.2f}%"
            )

            if metrics["Kappa"] > best_kappa:
                best_kappa = metrics["Kappa"]
                best_acc = metrics["Accuracy"]
                best_f1 = metrics["F1-Score"]
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "best_kappa": best_kappa,
                    },
                    os.path.join(cfg.OUTPUT_DIR, f"best_fold{fold_id+1}.pth"),
                )
                print(
                    f"  🏆 NEW BEST (Fold {fold_id+1})! "
                    f"K: {best_kappa*100:.2f}% | F1: {best_f1*100:.2f}% | A: {best_acc*100:.2f}%"
                )
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= cfg.PATIENCE:
                    print(f"\n  🛑 Early stop at epoch {epoch}")
                    break

        all_fold_metrics.append({
            "fold": fold_id + 1,
            "kappa": best_kappa,
            "f1": best_f1,
            "acc": best_acc,
        })

        del model, optimizer, scheduler
        torch.cuda.empty_cache()
        gc.collect()

    # Summary
    print(f"\n{'='*80}")
    print(f"🏁 TRAINING COMPLETE - {len(cfg.FOLDS_TO_RUN)} folds")
    print(f"{'='*80}")

    metrics_df = pd.DataFrame(all_fold_metrics)
    print(metrics_df.to_string(index=False))

    if len(metrics_df) > 1:
        print(f"\nMean Kappa: {metrics_df['kappa'].mean()*100:.2f}% ± {metrics_df['kappa'].std()*100:.2f}%")
        print(f"Mean F1:    {metrics_df['f1'].mean()*100:.2f}% ± {metrics_df['f1'].std()*100:.2f}%")
        print(f"Mean Acc:   {metrics_df['acc'].mean()*100:.2f}% ± {metrics_df['acc'].std()*100:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train J-MambaNet for Chromosome")
    parser.add_argument(
        "--mode", type=str, default="single",
        choices=["single", "kfold"],
        help="Training mode: 'single' (train/valid split) or 'kfold' (cross-validation)",
    )
    args = parser.parse_args()

    if args.mode == "kfold":
        train_kfold()
    else:
        train_single_split()
