"""Main experiment runner executing all 4 train-test splits and generating comparisons."""

import sys
from pathlib import Path

# Ensure Parkinson_MRI_Project is on sys.path when invoked from workspace root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import CHECKPOINTS_DIR, PLOTS_DIR, RESULTS_DIR, TrainingConfig
from evaluation.comparison import generate_comparison_outputs
from prepare_roi_dataset import prepare_roi_dataset
from training.dataset import create_group_stratified_splits, load_roi_dataset
from training.train import train_and_evaluate_split


def run_all_experiments(cfg: TrainingConfig = TrainingConfig()) -> None:
    # 1. Ensure ROI-extracted dataset is prepared and cached
    prepare_roi_dataset(cfg)

    # 2. Load ROI dataset and metadata
    X_roi, y, df, class_names = load_roi_dataset()
    print(
        f"Loaded ROI dataset: X={X_roi.shape}, classes={class_names}, "
        f"total={len(y)}"
    )

    # 3. Create group-stratified, leakage-free splits
    splits = create_group_stratified_splits(
        df=df,
        y=y,
        seed=cfg.seed,
        val_fraction_of_train=cfg.val_fraction_of_train,
    )

    # 4. Run all 4 experiments
    all_results = []
    for ratio_name in cfg.split_ratios:
        train_idx, val_idx, test_idx = splits[ratio_name]
        ratio_tag = ratio_name.replace(":", "_")
        exp_dir = RESULTS_DIR / f"experiment_{ratio_tag}"
        ckpt_path = CHECKPOINTS_DIR / f"hybrid_vae_mamba2_{ratio_tag}.pt"

        res = train_and_evaluate_split(
            cfg=cfg,
            ratio_name=ratio_name,
            X_roi=X_roi,
            y=y,
            df=df,
            class_names=class_names,
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
            exp_dir=exp_dir,
            checkpoint_path=ckpt_path,
        )
        all_results.append(res)

    # 5. Generate consolidated comparison CSV/Excel and plots
    summary_df = generate_comparison_outputs(
        experiment_results=all_results,
        results_dir=RESULTS_DIR,
        plots_dir=PLOTS_DIR,
    )
    print("\n================ FINAL EXPERIMENT COMPARISON ================")
    print(summary_df.to_string(index=False))
    print(f"\nConsolidated results saved to: {RESULTS_DIR / 'consolidated_results.csv'}")
    print(f"Comparison plots saved to: {PLOTS_DIR}")


if __name__ == "__main__":
    run_all_experiments(TrainingConfig())
