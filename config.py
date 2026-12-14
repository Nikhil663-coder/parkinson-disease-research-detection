"""Central configuration for the Parkinson's Disease Detection (VAE + Mamba-2) project."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple


PROJECT_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = PROJECT_ROOT.parent

RAW_ZIP_PATH = WORKSPACE_ROOT / "MRI-data.zip"
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw_mri"
DATASET_SUBPATH = Path("MRI-data") / "AD_PD_Final" / "3_cls"
ROI_DATA_DIR = PROJECT_ROOT / "data" / "ROI_dataset"
ROI_NPZ_PATH = ROI_DATA_DIR / "roi_dataset.npz"
ROI_META_PATH = ROI_DATA_DIR / "roi_metadata.csv"

RESULTS_DIR = PROJECT_ROOT / "results"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
PLOTS_DIR = PROJECT_ROOT / "plots"

EXPERIMENT_SPLITS: Dict[str, Tuple[float, float]] = {
    "70:30": (0.70, 0.30),
    "75:25": (0.75, 0.25),
    "80:20": (0.80, 0.20),
    "85:15": (0.85, 0.15),
}


@dataclass
class TrainingConfig:
    """Configurable hyperparameters for the Hybrid VAE + Mamba-2 pipeline."""

    # Reproducibility & Hardware
    seed: int = 42
    num_workers: int = 0

    # Input dimensions (H, W) from dataset inspection: 208 x 176
    image_size: Tuple[int, int] = (208, 176)
    in_channels: int = 1
    num_classes: int = 3  # Automatically verified from dataset metadata

    # VAE architecture
    vae_base_channels: int = 32
    latent_dim: int = 128
    vae_recon_weight: float = 0.25
    vae_kl_weight: float = 1e-4

    # Mamba-2 architecture
    mamba_d_model: int = 128
    mamba_d_state: int = 64
    mamba_d_conv: int = 4
    mamba_expand: int = 2
    mamba_headdim: int = 32
    mamba_num_layers: int = 2
    dropout: float = 0.25

    # Optimization
    batch_size: int = 32
    epochs: int = 25
    learning_rate: float = 3e-4
    weight_decay: float = 1e-2
    optimizer_name: str = "adamw"  # "adamw" or "adam"
    use_scheduler: bool = True
    early_stopping_patience: int = 7
    val_fraction_of_train: float = 0.10  # Internal validation split from train fold only
    grad_clip_norm: float = 1.0
    use_amp: bool = True

    # ROI Preparation (matching existing PD_MRI_Preprocessing_ROI_VAE_UNet_Final.ipynb)
    roi_seg_epochs: int = 15
    roi_seg_batch_size: int = 16
    roi_seg_lr: float = 1e-3

    # Split configuration
    split_ratios: List[str] = field(
        default_factory=lambda: ["70:30", "75:25", "80:20", "85:15"]
    )
