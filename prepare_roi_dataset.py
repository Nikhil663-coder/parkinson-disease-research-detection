"""Prepare and cache the ROI-extracted MRI dataset using the existing preprocessing
and VAE U-Net ROI extraction pipeline from PD_MRI_Preprocessing_ROI_VAE_UNet_Final.ipynb.
"""

import hashlib
import os
import re
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage as ndi
from tqdm import tqdm

from config import (
    DATASET_SUBPATH,
    RAW_DATA_DIR,
    RAW_ZIP_PATH,
    ROI_DATA_DIR,
    ROI_META_PATH,
    ROI_NPZ_PATH,
    TrainingConfig,
)


def extract_zip_if_needed() -> Path:
    """Extract only the 3_cls dataset from MRI-data.zip, ignoring macOS metadata."""
    target_dir = RAW_DATA_DIR / DATASET_SUBPATH
    if target_dir.is_dir() and any(target_dir.rglob("*.png")):
        print(f"[ROI Prep] Raw dataset already extracted at: {target_dir}")
        return target_dir

    if not RAW_ZIP_PATH.is_file():
        raise FileNotFoundError(f"Dataset archive not found: {RAW_ZIP_PATH}")

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    prefix = "MRI-data/AD_PD_Final/3_cls/"
    print(f"[ROI Prep] Extracting {prefix} from {RAW_ZIP_PATH} ...")
    with zipfile.ZipFile(RAW_ZIP_PATH, "r") as zf:
        members = [
            m
            for m in zf.namelist()
            if m.startswith(prefix)
            and "__MACOSX" not in m
            and not m.endswith("/")
            and not os.path.basename(m).startswith("._")
            and m.lower().endswith(".png")
        ]
        for m in tqdm(members, desc="Extracting PNGs"):
            zf.extract(m, RAW_DATA_DIR)

    print(f"[ROI Prep] Extracted {len(members)} PNGs to {target_dir}")
    return target_dir


def build_metadata(dataset_dir: Path) -> pd.DataFrame:
    """Scan train/test class folders, deduplicate by MD5, and parse slice numbers."""
    rows = []
    seen = set()
    dupes = 0

    for split_name in ["train", "test"]:
        split_dir = dataset_dir / split_name
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Expected split folder missing: {split_dir}")
        for cls_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            cls_name = cls_dir.name
            for img_path in sorted(cls_dir.glob("*.png")):
                data = img_path.read_bytes()
                h = hashlib.md5(data).hexdigest()
                if h in seen:
                    dupes += 1
                    continue
                seen.add(h)
                nums = re.findall(r"\d+", img_path.name)
                slice_num = int(nums[-1]) if nums else -1
                rel_path = img_path.relative_to(dataset_dir).as_posix()
                rows.append((str(img_path), rel_path, cls_name, split_name, slice_num))

    df = pd.DataFrame(
        rows, columns=["path", "rel_path", "cls", "orig_split", "slice_num"]
    )
    class_names = sorted(df["cls"].unique().tolist())
    cls_to_idx = {c: i for i, c in enumerate(class_names)}
    df["label"] = df["cls"].map(cls_to_idx).astype(np.int64)
    df["group"] = (
        df["orig_split"].astype(str)
        + "_"
        + df["cls"].astype(str)
        + "_"
        + (df["slice_num"] // 10).astype(str)
    )
    df.insert(0, "sample_id", [f"S_{i:05d}" for i in range(len(df))])
    print(
        f"[ROI Prep] Unique images: {len(df)} (MD5 duplicates removed: {dupes}) | "
        f"Classes: {cls_to_idx}"
    )
    return df, class_names


def brain_mask(g: np.ndarray) -> np.ndarray:
    m = (g > 0).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats_, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        m = (lab == 1 + np.argmax(stats_[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    return ndi.binary_fill_holes(m).astype(np.uint8)


def denoise(g: np.ndarray, h: int = 8) -> np.ndarray:
    return cv2.fastNlMeansDenoising(
        g, None, h=h, templateWindowSize=7, searchWindowSize=21
    )


def normalize_brain(d: np.ndarray, m: np.ndarray) -> np.ndarray:
    v = d[m > 0].astype(np.float32)
    if v.size == 0:
        return np.zeros_like(d, dtype=np.float32)
    lo, hi = np.percentile(v, (1, 99))
    out = np.clip((d.astype(np.float32) - lo) / (hi - lo + 1e-8), 0.0, 1.0)
    return out * m


def enhance_clahe(n: np.ndarray, m: np.ndarray, clahe: cv2.CLAHE) -> np.ndarray:
    u8 = (n * 255).astype(np.uint8)
    return (clahe.apply(u8).astype(np.float32) / 255.0) * m


def zscore_brain(X: np.ndarray, M: np.ndarray) -> np.ndarray:
    out = np.zeros_like(X, dtype=np.float32)
    for i in range(len(X)):
        img = X[i, 0]
        msk = M[i, 0] > 0.5
        vals = img[msk]
        if vals.size > 0:
            mean = vals.mean()
            std = vals.std() + 1e-6
            normed = (img - mean) / std
            out[i, 0] = np.where(msk, normed, 0.0)
    return out


def _conv_block(i: int, o: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1),
        nn.BatchNorm2d(o),
        nn.ReLU(inplace=True),
        nn.Conv2d(o, o, 3, padding=1),
        nn.BatchNorm2d(o),
        nn.ReLU(inplace=True),
    )


class VAEUNet(nn.Module):
    """Existing ROI extraction VAE U-Net from PD_MRI_Preprocessing_ROI_VAE_UNet_Final.ipynb."""

    def __init__(self, base: int = 16, zdim: int = 64):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8]
        self.e1 = _conv_block(1, c[0])
        self.e2 = _conv_block(c[0], c[1])
        self.e3 = _conv_block(c[1], c[2])
        self.e4 = _conv_block(c[2], c[3])
        self.mu = nn.Conv2d(c[3], zdim, 1)
        self.logvar = nn.Conv2d(c[3], zdim, 1)
        self.zproj = nn.Conv2d(zdim, c[3], 1)
        self.d3 = _conv_block(c[3] + c[2], c[2])
        self.d2 = _conv_block(c[2] + c[1], c[1])
        self.d1 = _conv_block(c[1] + c[0], c[0])
        self.out = nn.Conv2d(c[0], 1, 1)

    def forward(self, x: torch.Tensor):
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        e4 = self.e4(F.max_pool2d(e3, 2))
        mu, logvar = self.mu(e4), self.logvar(e4)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if self.training else mu
        b = self.zproj(z)
        up = lambda t, ref: F.interpolate(
            t, size=ref.shape[-2:], mode="bilinear", align_corners=False
        )
        d3 = self.d3(torch.cat([up(b, e3), e3], 1))
        d2 = self.d2(torch.cat([up(d3, e2), e2], 1))
        d1 = self.d1(torch.cat([up(d2, e1), e1], 1))
        return self.out(d1), mu, logvar


def seg_loss(logits, target, mu, logvar, beta: float = 1e-3):
    bce = F.binary_cross_entropy_with_logits(logits, target)
    probs = torch.sigmoid(logits)
    inter = (probs * target).sum(dim=(1, 2, 3))
    denom = probs.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = 1.0 - ((2.0 * inter + 1.0) / (denom + 1.0)).mean()
    kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
    return bce + dice + beta * kl


def prepare_roi_dataset(cfg: TrainingConfig) -> None:
    if ROI_NPZ_PATH.is_file() and ROI_META_PATH.is_file():
        print(f"[ROI Prep] Cached ROI dataset already exists at: {ROI_NPZ_PATH}")
        return

    ROI_DATA_DIR.mkdir(parents=True, exist_ok=True)
    dataset_dir = extract_zip_if_needed()
    df, class_names = build_metadata(dataset_dir)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    H, W = cfg.image_size

    X_pre = np.zeros((len(df), 1, H, W), dtype=np.float32)
    M_pre = np.zeros((len(df), 1, H, W), dtype=np.float32)

    t0 = time.time()
    for i, path in enumerate(tqdm(df["path"], desc="Preprocessing MRI slices")):
        g = np.array(Image.open(path).convert("L"))
        if g.shape != (H, W):
            g = cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)
        m = brain_mask(g)
        d = denoise(g)
        n = normalize_brain(d, m)
        e = enhance_clahe(n, m, clahe)
        X_pre[i, 0] = e
        M_pre[i, 0] = m.astype(np.float32)

    print(f"[ROI Prep] Preprocessing completed in {time.time() - t0:.1f}s")

    Xz = zscore_brain(X_pre, M_pre)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ROI Prep] Training VAE U-Net ROI extractor on {device} ...")

    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    is_tr = (df["orig_split"] == "train").values
    Xtr = torch.from_numpy(Xz[is_tr])
    Mtr = torch.from_numpy(M_pre[is_tr])

    vae_unet = VAEUNet(base=16, zdim=64).to(device)
    opt = torch.optim.AdamW(vae_unet.parameters(), lr=cfg.roi_seg_lr)
    bs = cfg.roi_seg_batch_size

    for ep in range(1, cfg.roi_seg_epochs + 1):
        vae_unet.train()
        perm = torch.randperm(len(Xtr))
        ep_loss = 0.0
        for i in range(0, len(perm), bs):
            b = perm[i : i + bs]
            xb, mb = Xtr[b].to(device), Mtr[b].to(device)
            logits, mu, lv = vae_unet(xb)
            loss = seg_loss(logits, mb, mu, lv)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            ep_loss += loss.item() * len(b)
        print(f"  [VAE U-Net] Epoch {ep:02d}/{cfg.roi_seg_epochs} | Loss: {ep_loss / len(Xtr):.4f}")

    # Predict ROI masks on all images
    vae_unet.eval()
    roi_preds = []
    with torch.no_grad():
        for i in range(0, len(Xz), 64):
            xb = torch.from_numpy(Xz[i : i + 64]).to(device)
            logits, _, _ = vae_unet(xb)
            roi_preds.append((torch.sigmoid(logits) > 0.5).float().cpu().numpy())
    roi_pred = np.concatenate(roi_preds, axis=0)

    # Restrict preprocessed image to predicted ROI and z-score within ROI
    X_roi = zscore_brain(X_pre * roi_pred, roi_pred).astype(np.float32)

    np.savez_compressed(
        ROI_NPZ_PATH,
        X_roi=X_roi,
        y=df["label"].to_numpy(dtype=np.int64),
        class_names=np.array(class_names),
    )
    df.to_csv(ROI_META_PATH, index=False)
    print(f"[ROI Prep] Saved ROI dataset to {ROI_NPZ_PATH} | shape={X_roi.shape}")
    print(f"[ROI Prep] Saved metadata to {ROI_META_PATH}")


if __name__ == "__main__":
    prepare_roi_dataset(TrainingConfig())
