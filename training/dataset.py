"""Dataset loading and leakage-free group-stratified splitting."""

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset

from config import EXPERIMENT_SPLITS, ROI_META_PATH, ROI_NPZ_PATH


class MRIDataset(Dataset):
    """PyTorch Dataset for ROI-extracted MRI slices."""

    def __init__(self, X: np.ndarray, y: np.ndarray, augment: bool = False):
        self.X = torch.from_numpy(np.asarray(X, dtype=np.float32))
        self.y = torch.from_numpy(np.asarray(y, dtype=np.int64))
        self.augment = augment

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.X[idx]
        if self.augment:
            # Light intensity jitter on brain pixels only (background == 0)
            mask = x != 0
            gain = 1.0 + (torch.rand(1).item() - 0.5) * 0.15
            bias = (torch.rand(1).item() - 0.5) * 0.15
            x = torch.where(mask, x * gain + bias, x)
            if torch.rand(1).item() < 0.5:
                x = torch.flip(x, dims=[-1])
        return x, self.y[idx]


def load_roi_dataset(
    npz_path: Path = ROI_NPZ_PATH,
    meta_path: Path = ROI_META_PATH,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, List[str]]:
    """Load cached ROI-extracted MRI dataset and metadata."""
    if not npz_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(
            f"ROI dataset not found at {npz_path}. Run prepare_roi_dataset.py first."
        )
    data = np.load(npz_path, allow_pickle=False)
    X_roi = data["X_roi"].astype(np.float32)
    y = data["y"].astype(np.int64)
    class_names = data["class_names"].tolist()
    df = pd.read_csv(meta_path)

    if len(X_roi) != len(df) or len(y) != len(df):
        raise ValueError("Mismatch between X_roi, y, and metadata row counts.")
    if np.isnan(X_roi).any() or np.isinf(X_roi).any():
        raise ValueError("NaN or Inf values detected in X_roi.")

    return X_roi, y, df, class_names


def create_group_stratified_splits(
    df: pd.DataFrame,
    y: np.ndarray,
    seed: int = 42,
    val_fraction_of_train: float = 0.10,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Create leakage-free group-stratified train/val/test splits for all 4 ratios.

    Uses StratifiedGroupKFold with N_SPLITS=20 so that:
      - 70:30 uses 6/20 folds for test (30%)
      - 75:25 uses 5/20 folds for test (25%)
      - 80:20 uses 4/20 folds for test (20%)
      - 85:15 uses 3/20 folds for test (15%)
    Neighboring slices in the same group never cross between train, val, and test.
    """
    groups = df["group"].to_numpy()
    min_groups_per_class = min(
        df.loc[df["label"] == c, "group"].nunique() for c in np.unique(y)
    )
    n_splits = min(20, int(min_groups_per_class))
    if n_splits < 4:
        raise ValueError(f"Insufficient groups ({n_splits}) for stratified group splitting.")

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(sgkf.split(np.zeros(len(y)), y, groups))
    rng = np.random.RandomState(seed)
    fold_order = rng.permutation(n_splits)

    splits: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for ratio_name, (_, test_frac) in EXPERIMENT_SPLITS.items():
        n_test_folds = max(1, round(test_frac * n_splits))
        test_fold_ids = fold_order[:n_test_folds]
        test_idx = np.sort(np.concatenate([folds[i][1] for i in test_fold_ids]))

        rem_fold_ids = fold_order[n_test_folds:]
        n_val_folds = max(1, round(val_fraction_of_train * len(rem_fold_ids)))
        val_fold_ids = rem_fold_ids[:n_val_folds]
        train_fold_ids = rem_fold_ids[n_val_folds:]

        val_idx = np.sort(np.concatenate([folds[i][1] for i in val_fold_ids]))
        train_idx = np.sort(np.concatenate([folds[i][1] for i in train_fold_ids]))

        # Sanity check: zero overlap across train, val, test
        assert len(set(train_idx) & set(test_idx)) == 0, "Train/Test index overlap!"
        assert len(set(val_idx) & set(test_idx)) == 0, "Val/Test index overlap!"
        assert len(set(train_idx) & set(val_idx)) == 0, "Train/Val index overlap!"

        # Group-level leakage check
        g_tr = set(groups[train_idx])
        g_va = set(groups[val_idx])
        g_te = set(groups[test_idx])
        assert len(g_tr & g_te) == 0, "Group leakage between train and test!"
        assert len(g_va & g_te) == 0, "Group leakage between val and test!"

        splits[ratio_name] = (train_idx, val_idx, test_idx)

    return splits


def save_split_ids(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    out_path: Path,
) -> None:
    """Save exact sample IDs and split assignments for reproducibility."""
    rows = []
    for subset_name, indices in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        sub = df.iloc[indices][["sample_id", "rel_path", "cls", "label", "group"]].copy()
        sub.insert(1, "experiment_split", subset_name)
        rows.append(sub)
    pd.concat(rows, ignore_index=True).to_csv(out_path, index=False)
