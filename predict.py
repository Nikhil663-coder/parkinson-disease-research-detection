"""Reusable single-image inference module for Hybrid VAE + Mamba-2."""

import sys
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models import HybridVAEMamba2
from prepare_roi_dataset import (
    brain_mask,
    denoise,
    enhance_clahe,
    normalize_brain,
    zscore_brain,
)


def load_hybrid_checkpoint(
    ckpt_path: Path, device: torch.device
) -> Tuple[HybridVAEMamba2, list, dict]:
    """Load a saved HybridVAEMamba2 checkpoint for inference."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    class_names = ckpt["class_names"]

    model = HybridVAEMamba2(
        image_size=tuple(cfg["image_size"]),
        in_channels=cfg["in_channels"],
        num_classes=len(class_names),
        vae_base_channels=cfg["vae_base_channels"],
        latent_dim=cfg["latent_dim"],
        mamba_d_model=cfg["mamba_d_model"],
        mamba_d_state=cfg["mamba_d_state"],
        mamba_d_conv=cfg["mamba_d_conv"],
        mamba_expand=cfg["mamba_expand"],
        mamba_headdim=cfg["mamba_headdim"],
        mamba_num_layers=cfg["mamba_num_layers"],
        dropout=cfg["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, class_names, cfg


def preprocess_single_image(
    pil_image: Image.Image, target_hw: Tuple[int, int] = (208, 176)
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Preprocess a single grayscale MRI slice matching the training pipeline.

    Returns:
        raw_gray: (H, W) uint8 resized grayscale image
        roi_pre: (H, W) float32 enhanced & masked image in [0, 1]
        x_tensor_np: (1, 1, H, W) float32 z-scored tensor ready for model input
    """
    h, w = target_hw
    g = np.array(pil_image.convert("L"))
    if g.shape != (h, w):
        g = cv2.resize(g, (w, h), interpolation=cv2.INTER_LINEAR)

    m = brain_mask(g)
    d = denoise(g)
    n = normalize_brain(d, m)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    e = enhance_clahe(n, m, clahe)
    x_norm = zscore_brain(e[None, None], m[None, None].astype(np.float32))
    return g, e, x_norm


@torch.no_grad()
def predict_mri(
    pil_image: Image.Image,
    model: HybridVAEMamba2,
    class_names: list,
    device: torch.device,
    target_hw: Tuple[int, int] = (208, 176),
) -> Dict[str, object]:
    """Run preprocessing and Hybrid VAE + Mamba-2 prediction on a single MRI slice."""
    raw_gray, roi_pre, x_np = preprocess_single_image(pil_image, target_hw=target_hw)
    x_t = torch.from_numpy(x_np).to(device)
    out = model(x_t)
    probs = torch.softmax(out["logits"], dim=1)[0].cpu().numpy()
    pred_idx = int(np.argmax(probs))
    recon = out["x_recon"][0, 0].cpu().numpy()

    return {
        "predicted_class": class_names[pred_idx],
        "confidence": float(probs[pred_idx]),
        "probabilities": {c: float(p) for c, p in zip(class_names, probs)},
        "raw_gray": raw_gray,
        "roi_preprocessed": roi_pre,
        "vae_reconstruction": recon,
    }
