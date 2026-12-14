# End-to-End Project Report: Parkinson's Disease Detection Using MRI, Variational Autoencoder (VAE), and Mamba-2

---

## 1. Abstract & Project Objective
Parkinson's Disease (PD) is a progressive neurodegenerative disorder whose early and accurate diagnosis from structural brain Magnetic Resonance Imaging (MRI) remains challenging due to subtle anatomical variations and class overlap with Alzheimer's Disease (AD) and healthy controls (CONTROL). This project implements, trains, evaluates, and deploys a **Hybrid VAE + Mamba-2** deep learning framework for automated brain MRI classification using Region of Interest (ROI)-extracted slices across four train–test split ratios (`70:30`, `75:25`, `80:20`, and `85:15`).

---

## 2. Dataset Description & Verification
- **Source Archive**: `MRI-data.zip` (`MRI-data/AD_PD_Final/3_cls`)
- **Total Raw Images**: `7,839` PNG slices
- **MD5 Deduplication**: `23` duplicate files removed, yielding **`7,816` unique MRI slices**
- **Spatial Resolution**: Uniform `208 × 176` pixels (`1` grayscale channel)
- **Class Distribution (3-Class Task)**:
  - **AD (Alzheimer's Disease)**: `3,200` slices (`2,561` original train + `639` original test)
  - **CONTROL (Healthy Control)**: `3,660` slices (`2,998` original train + `662` original test)
  - **PD (Parkinson's Disease)**: `956` slices (`895` original train + `61` original test)

---

## 3. Stage 1: MRI Preprocessing & ROI Extraction
Implemented in `prepare_roi_dataset.py` (preserving the existing pipeline from `PD_MRI_Preprocessing_ROI_VAE_UNet_Final.ipynb`):

1. **Brain Mask Extraction (`brain_mask`)**: Non-zero thresholding (`g > 0`), `3×3` morphological opening, largest connected component selection, and hole filling (`scipy.ndimage.binary_fill_holes`).
2. **Noise Removal (`denoise`)**: Non-Local Means denoising (`cv2.fastNlMeansDenoising`, `h=8`, `templateWindowSize=7`, `searchWindowSize=21`).
3. **Intensity Normalization (`normalize_brain`)**: 1st–99th percentile clipping within the brain mask, rescaled to `[0, 1]`.
4. **Contrast Enhancement (`enhance_clahe`)**: Contrast-Limited Adaptive Histogram Equalization (`clipLimit=2.0`, `tileGridSize=(8, 8)`), masked to keep background at `0`.
5. **Z-Score Normalization (`zscore_brain`)**: Zero-mean, unit-variance standardization computed strictly over brain pixels.
6. **ROI Extraction (`VAEUNet`)**: A VAE-based U-Net (`base=16`, `zdim=64`) trained on the original training split for `15` epochs on CUDA (`Loss` converged from `0.2070` at epoch 1 to `0.0002` at epoch 15). Predicted binary ROI masks were applied to restrict the preprocessed images to the brain ROI and re-normalized.
7. **Cached Output**: Saved to `data/ROI_dataset/roi_dataset.npz` (`shape = (7816, 1, 208, 176)`) and `data/ROI_dataset/roi_metadata.csv`. Preprocessing completed in `595.2s`.

---

## 4. Stage 2: Hybrid VAE + Mamba-2 Architecture
Total trainable parameters: **`1,401,172`**.

```
ROI-Extracted MRI (B, 1, 208, 176)
        │
        ▼
┌───────────────────────────────────────────┐
│  Convolutional VAE Encoder (models/vae.py) │
│  4 Residual Strided Blocks: 1→32→64→128   │
│  Outputs spatial μ, log(σ²) ∈ (B,128,13,11)│
│  Reparameterization: z = μ + ε·σ (train)  │
│  Deterministic:      z = μ       (eval)   │
└───────┬──────────────────────────┬────────┘
        │                          │
        ▼                          ▼
  VAE Decoder               Flatten Spatial Grid
  Bilinear Upsampling       (B, 143, 128) + PosEmbed
  → x_recon (B,1,208,176)          │
  (MSE + KL Loss)                  ▼
                         ┌──────────────────────────┐
                         │ Mamba-2 SSD Encoder (×2) │
                         │ (models/mamba2.py)       │
                         │ Chunked SSD (chunk=16)   │
                         │ d_model=128, d_state=64  │
                         │ headdim=32, d_conv=4     │
                         └────────────┬─────────────┘
                                      │
                                      ▼
                         Global Mean + Max Pooling (256-d)
                                      │
                                      ▼
                         MLP Classification Head → 3 Classes
                         (AD, CONTROL, PD)
```

### Key Design Choices
- **Variational Autoencoder (`models/vae.py`)**: Enforces a structured, regularized latent space using MSE reconstruction loss (`weight=0.25`) and KL divergence (`weight=1e-4`), preserving anatomical features while preventing latent collapse.
- **Mamba-2 SSD (`models/mamba2.py`)**: Pure-PyTorch implementation of Mamba-2's Structured State Space Duality (SSD) using chunked parallel scan (`chunk_size=16`), causal depthwise 1D convolution, and gated RMSNorm—fully compatible with Windows + CUDA PyTorch without requiring Linux-only Triton/C++ extensions.
- **Joint Training Objective**:
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}}^{\text{weighted}}(\hat{y}, y) + 0.25\,\mathcal{L}_{\text{MSE}}(\hat{x}, x) + 10^{-4}\,\mathcal{L}_{\text{KL}}(\mu, \log \sigma^2)$$

---

## 5. Stage 3: Experimental Methodology & Leakage Prevention
- **Hardware & Software**: NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM), PyTorch `2.6.0+cu124`, CUDA Automatic Mixed Precision (AMP).
- **Group-Stratified Splitting (`training/dataset.py`)**:
  - Neighboring slices are grouped via `group = orig_split + "_" + cls + "_" + (slice_num // 10)`.
  - Partitioned using `StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)` so slices from the same group never leak between train, validation, and test sets.
  - Exact sample IDs for every split are saved in `results/experiment_<ratio>/split_sample_ids.csv`.
- **Zero Test Leakage**: An internal `10%` group-stratified validation subset is carved from the training folds only for `CosineAnnealingLR` scheduling, early stopping (`patience=7` on validation Macro-F1), and best-checkpoint selection. Inverse-frequency class weights are computed strictly on training samples.
- **Training Hyperparameters (`config.py`)**: `batch_size=32`, `max_epochs=25`, `AdamW(lr=3e-4, weight_decay=1e-2)`, gradient clipping `1.0`, `dropout=0.25`, `seed=42`.

---

## 6. Stage 4: Experimental Results & Performance Comparison

### 6.1 Consolidated Comparison Across Split Ratios

| Train–Test Split | Train / Val / Test | Epochs Run (Best) | Accuracy (%) | Macro Precision (%) | Macro Recall (%) | Macro F1 (%) | Weighted Precision (%) | Weighted Recall (%) | Weighted F1 (%) | PD Precision (%) | PD Recall (%) | PD F1 (%) | Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **70:30** | 5082 / 389 / 2345 | 21 (14) | 86.78 | 83.29 | **87.26** | 84.87 | 87.38 | 86.78 | 86.85 | 70.11 | **87.76** | **77.95** | **369.26** |
| **75:25** | 5082 / 779 / 1955 | 25 (19) | 87.31 | 83.69 | 86.76 | 84.90 | 87.83 | 87.31 | 87.32 | **70.59** | 83.61 | 76.55 | 415.30 |
| **80:20** | 5471 / 779 / 1566 | 25 (23) | **88.83** | **84.53** | 86.49 | **85.39** | **89.09** | **88.83** | **88.87** | 69.72 | 77.95 | 73.61 | 443.59 |
| **85:15** | 5861 / 778 / 1177 | 22 (15) | 87.17 | 83.09 | 85.47 | 84.10 | 87.51 | 87.17 | 87.20 | 68.86 | 78.77 | 73.48 | 413.85 |

### 6.2 Per-Class & Binary PD-vs-Rest Breakdown

#### Experiment 1: 70:30 Split (`2,345` Test Samples)
- **AD**: Precision `0.9028` | Recall `0.9292` | F1 `0.9158` | Support `960`
- **CONTROL**: Precision `0.8948` | Recall `0.8112` | F1 `0.8510` | Support `1091`
- **PD**: Precision `0.7011` | Recall `0.8776` | F1 `0.7795` | Support `294`
- **PD-vs-Rest Binary Confusion Matrix**: `TN = 1941`, `FP = 110`, `FN = 36`, `TP = 258` (Binary Accuracy: `93.77%`)

#### Experiment 2: 75:25 Split (`1,955` Test Samples)
- **AD**: Precision `0.8950` | Recall `0.9587` | F1 `0.9258` | Support `800`
- **CONTROL**: Precision `0.9098` | Recall `0.8079` | F1 `0.8558` | Support `911`
- **PD**: Precision `0.7059` | Recall `0.8361` | F1 `0.7655` | Support `244`
- **PD-vs-Rest Binary Confusion Matrix**: `TN = 1626`, `FP = 85`, `FN = 40`, `TP = 204` (Binary Accuracy: `93.61%`)

#### Experiment 3: 80:20 Split (`1,566` Test Samples)
- **AD**: Precision `0.9322` | Recall `0.9672` | F1 `0.9494` | Support `640`
- **CONTROL**: Precision `0.9064` | Recall `0.8482` | F1 `0.8763` | Support `731`
- **PD**: Precision `0.6972` | Recall `0.7795` | F1 `0.7361` | Support `195`
- **PD-vs-Rest Binary Confusion Matrix**: `TN = 1305`, `FP = 66`, `FN = 43`, `TP = 152` (Binary Accuracy: `93.04%`)

#### Experiment 4: 85:15 Split (`1,177` Test Samples)
- **AD**: Precision `0.9087` | Recall `0.9542` | F1 `0.9309` | Support `480`
- **CONTROL**: Precision `0.8953` | Recall `0.8221` | F1 `0.8571` | Support `551`
- **PD**: Precision `0.6886` | Recall `0.7877` | F1 `0.7348` | Support `146`
- **PD-vs-Rest Binary Confusion Matrix**: `TN = 979`, `FP = 52`, `FN = 31`, `TP = 115` (Binary Accuracy: `92.95%`)

---

## 7. Stage 5: Deployment & Interactive Dashboard
- **Inference Module (`predict.py`)**: Provides `load_hybrid_checkpoint()`, `preprocess_single_image()`, and `predict_mri()`. Verified on test sample `PD_303.png` (`Predicted: PD`, `99.98%` confidence).
- **Streamlit Web Application (`app.py`)**:
  - **Tab 1 — Live MRI Prediction**: Upload an MRI slice or select a test sample, inspect the preprocessed ROI and VAE reconstruction, and view class probabilities.
  - **Tab 2 — Split Comparison**: Consolidated metrics table and all 5 comparison charts.
  - **Tab 3 — Per-Experiment Details**: Per-class reports, loss/accuracy curves, and multiclass/binary confusion matrices.
- **Launch Command**:
  ```powershell
  cd Parkinson_MRI_Project
  python -m streamlit run app.py
  ```

---

## 8. Key Findings & Conclusion
1. **Best Overall Generalization**: The **`80:20` split** achieved the highest overall accuracy (**`88.83%`**), weighted F1-score (**`88.87%`**), and macro F1-score (**`85.39%`**), benefiting from a strong balance between training sample volume (`5,471`) and test set size (`1,566`).
2. **Highest Parkinson's Sensitivity**: The **`70:30` split** achieved the highest PD recall (**`87.76%`**) and PD F1-score (**`77.95%`**), as well as the highest PD-vs-Rest binary accuracy (**`93.77%`**), minimizing false negatives (`FN = 36` out of `294` PD cases).
3. **Convergence & Reproducibility**: All models converged cleanly within `21–25` epochs (`train_acc = 99.55%–99.89%`), with early stopping preserving peak validation Macro-F1 checkpoints and group-stratified splitting preventing slice-level data leakage.
