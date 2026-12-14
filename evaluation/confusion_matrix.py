"""Confusion matrix visualizations (Multiclass raw/normalized + Binary PD-vs-Rest)."""

from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix


def _plot_matrix(
    cm: np.ndarray,
    labels: List[str],
    title: str,
    out_path: Path,
    fmt: str = "d",
    cmap: str = "Blues",
    cell_tags: List[List[str]] = None,
) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=200)
    im = ax.imshow(cm, interpolation="nearest", cmap=cmap)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True Label",
        xlabel="Predicted Label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.size > 0 else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val_str = f"{cm[i, j]:{fmt}}"
            if cell_tags is not None:
                text = f"{cell_tags[i][j]}\n{val_str}"
            else:
                text = val_str
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontsize=11,
                fontweight="bold",
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def generate_confusion_matrices(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    ratio_name: str,
    out_dir: Path,
) -> None:
    """Generate multiclass (raw & normalized %) and binary PD-vs-Rest confusion matrices."""
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = list(range(len(class_names)))

    # 1. Multiclass Confusion Matrix (Raw Counts)
    cm_raw = confusion_matrix(y_true, y_pred, labels=labels)
    _plot_matrix(
        cm_raw,
        class_names,
        title=f"Multiclass Confusion Matrix (Raw Counts) — Split {ratio_name}",
        out_path=out_dir / "confusion_matrix_multiclass_counts.png",
        fmt="d",
        cmap="Blues",
    )

    # 2. Multiclass Confusion Matrix (Normalized %)
    row_sums = cm_raw.sum(axis=1, keepdims=True)
    cm_pct = np.divide(
        cm_raw.astype(np.float64) * 100.0,
        np.maximum(row_sums, 1),
    )
    _plot_matrix(
        cm_pct,
        class_names,
        title=f"Multiclass Confusion Matrix (Normalized %) — Split {ratio_name}",
        out_path=out_dir / "confusion_matrix_multiclass_normalized.png",
        fmt=".1f",
        cmap="YlGnBu",
    )

    # 3. Binary Confusion Matrix (PD vs Non-PD, One-vs-Rest)
    pd_idx = class_names.index("PD") if "PD" in class_names else len(class_names) - 1
    y_true_bin = (y_true == pd_idx).astype(np.int64)
    y_pred_bin = (y_pred == pd_idx).astype(np.int64)
    cm_bin = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1])

    _plot_matrix(
        cm_bin,
        ["Non-PD (AD/CONTROL)", "PD"],
        title=f"Binary Confusion Matrix (PD Detection) — Split {ratio_name}",
        out_path=out_dir / "confusion_matrix_binary_pd.png",
        fmt="d",
        cmap="Purples",
        cell_tags=[["TN", "FP"], ["FN", "TP"]],
    )
