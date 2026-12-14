"""Training and evaluation loop for a single train-test split experiment."""

import json
import logging
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from config import TrainingConfig
from evaluation.confusion_matrix import generate_confusion_matrices
from evaluation.metrics import compute_and_save_metrics
from models import HybridVAEMamba2, vae_loss
from training.dataset import MRIDataset, save_split_ids


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger(f"exp_{log_path.parent.name}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def _plot_training_history(history_df: pd.DataFrame, ratio_name: str, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=200)

    axes[0].plot(history_df["epoch"], history_df["train_loss"], label="Train Total Loss", linewidth=2)
    axes[0].plot(history_df["epoch"], history_df["val_loss"], label="Val Total Loss", linewidth=2)
    axes[0].set_title(f"Training & Validation Loss ({ratio_name})", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    axes[1].plot(history_df["epoch"], history_df["train_acc"] * 100.0, label="Train Accuracy (%)", linewidth=2)
    axes[1].plot(history_df["epoch"], history_df["val_acc"] * 100.0, label="Val Accuracy (%)", linewidth=2)
    axes[1].plot(history_df["epoch"], history_df["val_macro_f1"] * 100.0, label="Val Macro F1 (%)", linewidth=2, linestyle="--")
    axes[1].set_title(f"Accuracy & Macro F1 ({ratio_name})", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score (%)")
    axes[1].set_ylim(0, 105)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def _evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    ce_loss_fn: nn.Module,
    cfg: TrainingConfig,
    device: torch.device,
) -> Tuple[float, float, float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    y_true_all, y_pred_all = [], []

    use_amp = cfg.use_amp and device.type == "cuda"
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            out = model(xb)
            cls_loss = ce_loss_fn(out["logits"], yb)
            v_loss, _, _ = vae_loss(
                out["x_recon"],
                xb,
                out["mu"],
                out["logvar"],
                recon_weight=cfg.vae_recon_weight,
                kl_weight=cfg.vae_kl_weight,
            )
            loss = cls_loss + v_loss

        bs = yb.size(0)
        total_loss += loss.item() * bs
        total_samples += bs
        preds = out["logits"].argmax(dim=1).cpu().numpy()
        y_pred_all.append(preds)
        y_true_all.append(yb.cpu().numpy())

    y_true = np.concatenate(y_true_all)
    y_pred = np.concatenate(y_pred_all)
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return total_loss / max(total_samples, 1), acc, macro_f1, y_true, y_pred


def train_and_evaluate_split(
    cfg: TrainingConfig,
    ratio_name: str,
    X_roi: np.ndarray,
    y: np.ndarray,
    df: pd.DataFrame,
    class_names: List[str],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    exp_dir: Path,
    checkpoint_path: Path,
) -> Dict[str, Any]:
    """Train Hybrid VAE + Mamba-2 on one split ratio and evaluate on held-out test set."""
    exp_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    logger = _setup_logger(exp_dir / "train.log")
    set_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = cfg.use_amp and device.type == "cuda"
    pin_memory = device.type == "cuda"

    # Save configuration and exact sample IDs for reproducibility
    with open(exp_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2)
    save_split_ids(df, train_idx, val_idx, test_idx, exp_dir / "split_sample_ids.csv")

    logger.info(f"=== Starting Experiment {ratio_name} on {device} ===")
    logger.info(
        f"Samples -> Train: {len(train_idx)} | Val: {len(val_idx)} | Test: {len(test_idx)}"
    )

    train_ds = MRIDataset(X_roi[train_idx], y[train_idx], augment=True)
    val_ds = MRIDataset(X_roi[val_idx], y[val_idx], augment=False)
    test_ds = MRIDataset(X_roi[test_idx], y[test_idx], augment=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin_memory,
    )

    model = HybridVAEMamba2(
        image_size=cfg.image_size,
        in_channels=cfg.in_channels,
        num_classes=len(class_names),
        vae_base_channels=cfg.vae_base_channels,
        latent_dim=cfg.latent_dim,
        mamba_d_model=cfg.mamba_d_model,
        mamba_d_state=cfg.mamba_d_state,
        mamba_d_conv=cfg.mamba_d_conv,
        mamba_expand=cfg.mamba_expand,
        mamba_headdim=cfg.mamba_headdim,
        mamba_num_layers=cfg.mamba_num_layers,
        dropout=cfg.dropout,
    ).to(device)

    # Inverse-frequency class weights computed ONLY on training indices (no leakage)
    counts = np.bincount(y[train_idx], minlength=len(class_names))
    class_weights = len(train_idx) / (len(class_names) * np.maximum(counts, 1))
    ce_loss_fn = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device)
    )
    logger.info(f"Train class counts: {dict(zip(class_names, counts.tolist()))}")
    logger.info(f"Class weights: {[round(float(w), 4) for w in class_weights]}")

    if cfg.optimizer_name.lower() == "adam":
        optimizer = torch.optim.Adam(
            model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
        )
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
        )

    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.epochs, eta_min=cfg.learning_rate * 0.05
        )
        if cfg.use_scheduler
        else None
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = []
    best_val_f1 = -1.0
    epochs_no_improve = 0
    t_start = time.time()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_cls_sum = 0.0
        tr_recon_sum = 0.0
        tr_kl_sum = 0.0
        tr_samples = 0
        tr_true, tr_pred = [], []

        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(xb)
                cls_loss = ce_loss_fn(out["logits"], yb)
                v_loss, r_loss, k_loss = vae_loss(
                    out["x_recon"],
                    xb,
                    out["mu"],
                    out["logvar"],
                    recon_weight=cfg.vae_recon_weight,
                    kl_weight=cfg.vae_kl_weight,
                )
                loss = cls_loss + v_loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()

            bs = yb.size(0)
            tr_loss_sum += loss.item() * bs
            tr_cls_sum += cls_loss.item() * bs
            tr_recon_sum += r_loss.item() * bs
            tr_kl_sum += k_loss.item() * bs
            tr_samples += bs
            tr_pred.append(out["logits"].argmax(dim=1).detach().cpu().numpy())
            tr_true.append(yb.detach().cpu().numpy())

        if scheduler is not None:
            scheduler.step()

        tr_acc = float(accuracy_score(np.concatenate(tr_true), np.concatenate(tr_pred)))
        val_loss, val_acc, val_f1, _, _ = _evaluate_loader(
            model, val_loader, ce_loss_fn, cfg, device
        )

        row = {
            "epoch": epoch,
            "train_loss": tr_loss_sum / max(tr_samples, 1),
            "train_cls_loss": tr_cls_sum / max(tr_samples, 1),
            "train_recon_loss": tr_recon_sum / max(tr_samples, 1),
            "train_kl_loss": tr_kl_sum / max(tr_samples, 1),
            "train_acc": tr_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_macro_f1": val_f1,
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)

        logger.info(
            f"[{ratio_name}] Epoch {epoch:02d}/{cfg.epochs} | "
            f"Train Loss: {row['train_loss']:.4f} Acc: {tr_acc*100:.2f}% | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc*100:.2f}% Macro-F1: {val_f1*100:.2f}%"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            epochs_no_improve = 0
            ckpt_payload = {
                "model_state_dict": model.state_dict(),
                "config": asdict(cfg),
                "class_names": class_names,
                "ratio": ratio_name,
                "best_val_macro_f1": best_val_f1,
                "epoch": epoch,
            }
            torch.save(ckpt_payload, checkpoint_path)
            torch.save(ckpt_payload, exp_dir / "best_model.pt")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= cfg.early_stopping_patience:
                logger.info(
                    f"[{ratio_name}] Early stopping triggered at epoch {epoch} "
                    f"(best Val Macro-F1: {best_val_f1*100:.2f}%)."
                )
                break

    train_time_sec = time.time() - t_start
    history_df = pd.DataFrame(history)
    history_df.to_csv(exp_dir / "training_history.csv", index=False)
    _plot_training_history(history_df, ratio_name, exp_dir / "loss_curves.png")

    # Load best checkpoint for single held-out test evaluation
    best_ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_loss, test_acc, test_f1, y_true, y_pred = _evaluate_loader(
        model, test_loader, ce_loss_fn, cfg, device
    )

    metrics = compute_and_save_metrics(
        y_true=y_true,
        y_pred=y_pred,
        class_names=class_names,
        ratio_name=ratio_name,
        out_dir=exp_dir,
    )
    generate_confusion_matrices(
        y_true=y_true,
        y_pred=y_pred,
        class_names=class_names,
        ratio_name=ratio_name,
        out_dir=exp_dir,
    )

    metrics["train_samples"] = int(len(train_idx))
    metrics["val_samples"] = int(len(val_idx))
    metrics["test_loss"] = round(float(test_loss), 4)
    metrics["train_time_sec"] = round(float(train_time_sec), 2)
    metrics["best_val_macro_f1"] = round(float(best_val_f1), 4)

    logger.info(
        f"[{ratio_name}] TEST RESULTS -> Acc: {metrics['accuracy']*100:.2f}% | "
        f"Weighted P/R/F1: {metrics['weighted_precision']*100:.2f}% / "
        f"{metrics['weighted_recall']*100:.2f}% / {metrics['weighted_f1']*100:.2f}% | "
        f"PD Recall: {metrics['pd_recall']*100:.2f}% | Time: {train_time_sec:.1f}s"
    )

    # Clean up GPU memory between experiments
    del model, optimizer, scaler
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return metrics
