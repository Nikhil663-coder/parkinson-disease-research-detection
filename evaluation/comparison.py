"""Performance comparison tables and publication-quality charts across all splits."""

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def generate_comparison_outputs(
    experiment_results: List[Dict[str, Any]],
    results_dir: Path,
    plots_dir: Path,
) -> pd.DataFrame:
    """Save consolidated CSV/JSON and generate 5 comparison charts."""
    results_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for res in experiment_results:
        rows.append(
            {
                "Train-Test Split": res["ratio"],
                "Train Samples": res["train_samples"],
                "Val Samples": res["val_samples"],
                "Test Samples": res["test_samples"],
                "Accuracy (%)": round(res["accuracy"] * 100.0, 2),
                "Macro Precision (%)": round(res["macro_precision"] * 100.0, 2),
                "Macro Recall (%)": round(res["macro_recall"] * 100.0, 2),
                "Macro F1-Score (%)": round(res["macro_f1"] * 100.0, 2),
                "Weighted Precision (%)": round(res["weighted_precision"] * 100.0, 2),
                "Weighted Recall (%)": round(res["weighted_recall"] * 100.0, 2),
                "Weighted F1-Score (%)": round(res["weighted_f1"] * 100.0, 2),
                "PD Precision (%)": round(res["pd_precision"] * 100.0, 2),
                "PD Recall (%)": round(res["pd_recall"] * 100.0, 2),
                "PD F1-Score (%)": round(res["pd_f1"] * 100.0, 2),
                "Training Time (s)": round(res["train_time_sec"], 2),
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "consolidated_results.csv", index=False)
    with open(results_dir / "consolidated_results.json", "w", encoding="utf-8") as f:
        json.dump(experiment_results, f, indent=2)

    # Try optional Excel export if openpyxl is installed
    try:
        df.to_excel(results_dir / "consolidated_results.xlsx", index=False)
    except Exception:
        pass

    splits = df["Train-Test Split"].tolist()
    x = np.arange(len(splits))

    # Individual metric bar charts (Weighted metrics + Accuracy)
    metric_specs = [
        ("Accuracy (%)", "Accuracy Comparison Across Train-Test Splits", "#2563eb", "accuracy_comparison.png"),
        ("Weighted Precision (%)", "Weighted Precision Comparison Across Train-Test Splits", "#059669", "precision_comparison.png"),
        ("Weighted Recall (%)", "Weighted Recall Comparison Across Train-Test Splits", "#d97706", "recall_comparison.png"),
        ("Weighted F1-Score (%)", "Weighted F1-Score Comparison Across Train-Test Splits", "#7c3aed", "f1_comparison.png"),
    ]

    for col, title, color, fname in metric_specs:
        fig, ax = plt.subplots(figsize=(7, 4.8), dpi=200)
        vals = df[col].to_numpy()
        bars = ax.bar(x, vals, width=0.52, color=color, edgecolor="#1e293b", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(splits, fontsize=11)
        ax.set_ylim(0, 108)
        ax.set_ylabel(f"{col}", fontsize=11)
        ax.set_xlabel("Train-Test Split Ratio", fontsize=11)
        ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 1.5,
                f"{v:.2f}%",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )
        fig.tight_layout()
        fig.savefig(plots_dir / fname, dpi=200, bbox_inches="tight")
        plt.close(fig)

    # Combined performance comparison chart
    fig, ax = plt.subplots(figsize=(9.5, 5.5), dpi=200)
    w = 0.19
    cols_colors = [
        ("Accuracy (%)", "Accuracy", "#2563eb"),
        ("Weighted Precision (%)", "Precision (Weighted)", "#059669"),
        ("Weighted Recall (%)", "Recall (Weighted)", "#d97706"),
        ("Weighted F1-Score (%)", "F1-Score (Weighted)", "#7c3aed"),
    ]
    for i, (col, label, color) in enumerate(cols_colors):
        offset = (i - 1.5) * w
        vals = df[col].to_numpy()
        bars = ax.bar(x + offset, vals, width=w, label=label, color=color, edgecolor="#1e293b", linewidth=0.6)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 1.0,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(splits, fontsize=11)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Score (%)", fontsize=11)
    ax.set_xlabel("Train-Test Split Ratio", fontsize=11)
    ax.set_title(
        "Hybrid VAE + Mamba-2 Performance Comparison Across Split Ratios",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", frameon=True, ncol=2)
    fig.tight_layout()
    fig.savefig(plots_dir / "combined_metrics_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    return df
