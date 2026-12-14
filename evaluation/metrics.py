"""Evaluation metrics calculation and reporting."""

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


def compute_and_save_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    ratio_name: str,
    out_dir: Path,
) -> Dict[str, Any]:
    """Compute overall, macro, weighted, per-class, and PD-vs-Rest binary metrics."""
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = list(range(len(class_names)))

    acc = float(accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )

    per_p, per_r, per_f1, per_sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )

    per_class_rows = []
    for idx, cname in enumerate(class_names):
        per_class_rows.append(
            {
                "Class": cname,
                "Precision": round(float(per_p[idx]), 4),
                "Recall": round(float(per_r[idx]), 4),
                "F1-Score": round(float(per_f1[idx]), 4),
                "Support": int(per_sup[idx]),
            }
        )
    per_class_rows.append(
        {
            "Class": "Macro Average",
            "Precision": round(float(macro_p), 4),
            "Recall": round(float(macro_r), 4),
            "F1-Score": round(float(macro_f1), 4),
            "Support": int(len(y_true)),
        }
    )
    per_class_rows.append(
        {
            "Class": "Weighted Average",
            "Precision": round(float(weighted_p), 4),
            "Recall": round(float(weighted_r), 4),
            "F1-Score": round(float(weighted_f1), 4),
            "Support": int(len(y_true)),
        }
    )
    pd.DataFrame(per_class_rows).to_csv(out_dir / "classification_report.csv", index=False)

    # PD-vs-Rest binary metrics (One-vs-Rest for Parkinson's Disease detection)
    pd_idx = class_names.index("PD") if "PD" in class_names else len(class_names) - 1
    y_true_bin = (y_true == pd_idx).astype(np.int64)
    y_pred_bin = (y_pred == pd_idx).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1]).ravel()
    pd_p, pd_r, pd_f1, _ = precision_recall_fscore_support(
        y_true_bin, y_pred_bin, average="binary", pos_label=1, zero_division=0
    )
    pd_acc = float(accuracy_score(y_true_bin, y_pred_bin))

    summary = {
        "ratio": ratio_name,
        "test_samples": int(len(y_true)),
        "accuracy": round(acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_precision": round(float(weighted_p), 4),
        "weighted_recall": round(float(weighted_r), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "pd_binary_accuracy": round(pd_acc, 4),
        "pd_precision": round(float(pd_p), 4),
        "pd_recall": round(float(pd_r), 4),
        "pd_f1": round(float(pd_f1), 4),
        "pd_binary_counts": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
        "per_class": per_class_rows[: len(class_names)],
        "sklearn_text_report": classification_report(
            y_true, y_pred, target_names=class_names, digits=4, zero_division=0
        ),
    }

    with open(out_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary
