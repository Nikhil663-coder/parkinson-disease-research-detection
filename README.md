# Parkinson's Disease Research and Detection Using Brain MRI (Hybrid VAE + Mamba-2)

**Academic Major Project** — Automated 3-class classification of structural brain MRI slices into **Parkinson's Disease (PD)**, **Alzheimer's Disease (AD)**, and **Healthy Control (CONTROL)** using a **Convolutional Variational Autoencoder (VAE)** paired with a **Mamba-2 Structured State Space Duality (SSD)** backbone.

---

## 1. Research Overview & Motivation

Early and reliable detection of Parkinson's Disease from structural brain Magnetic Resonance Imaging (MRI) is challenging because subtle neuroanatomical changes often overlap with other neurodegenerative conditions such as Alzheimer's Disease and normal aging. This student research project investigates a leakage-free, end-to-end deep learning pipeline that:

1. Extracts clean Region of Interest (ROI) brain masks via multi-stage MRI preprocessing and a **VAE U-Net**.
2. Learns regularized spatial latent representations using a **Convolutional VAE**.
3. Models long-range spatial token dependencies using a pure-PyTorch **Mamba-2 SSD** sequence encoder.
4. Evaluates generalization and Parkinson's sensitivity systematically across four train–test split ratios (`70:30`, `75:25`, `80:20`, and `85:15`).

---

## 2. Dataset & Preprocessing Pipeline

- **Task**: 3-Class Brain MRI Slice Classification (`AD`, `CONTROL`, `PD`)
- **Dataset Size**: `7,816` unique grayscale MRI slices (`208 × 176`) after MD5 deduplication of `7,839` raw PNG slices:
  - **AD**: `3,200` slices
  - **CONTROL**: `3,660` slices
  - **PD**: `956` slices
- **Preprocessing & ROI Extraction (`prepare_roi_dataset.py`)**:
  1. Brain mask extraction (`brain_mask`) via thresholding, morphological opening, largest connected component selection, and hole filling.
  2. Non-Local Means denoising (`cv2.fastNlMeansDenoising`).
  3. 1st–99th percentile intensity normalization and CLAHE contrast enhancement.
  4. Brain-masked Z-score standardization.
  5. **VAE U-Net (`VAEUNet`)** ROI segmentation to isolate relevant brain regions.

> **Note:** Raw MRI archives (`MRI-data.zip`) and cached `.npz` arrays (`data/ROI_dataset/`) are excluded from this repository via `.gitignore` due to GitHub file size limits.

---

## 3. Model Architecture

The unified classifier (`models/hybrid_model.py`, `1,401,172` trainable parameters) combines:

- **Convolutional VAE (`models/vae.py`)**: Four residual strided convolutional blocks downsample `(1, 208, 176)` ROI-extracted slices into a `(128, 13, 11)` latent grid (`143` spatial tokens), regularized with MSE reconstruction loss (`weight=0.25`) and KL divergence (`weight=1e-4`).
- **Mamba-2 SSD Backbone (`models/mamba2.py`)**: Flattens the latent grid into `143` tokens with learnable positional embeddings and processes them through two stacked residual Mamba-2 SSD blocks (`d_model=128`, `d_state=64`, `headdim=32`, `d_conv=4`, `chunk_size=16`).
- **Classification Head**: Global mean + max pooling (`256-d`) followed by an MLP classifier trained with inverse-frequency class-weighted cross-entropy loss.

---

## 4. Experimental Methodology & Results

To prevent slice-level data leakage, neighboring slices are grouped (`orig_split + cls + slice_num // 10`) and partitioned with `StratifiedGroupKFold` (`n_splits=20`, `seed=42`). Early stopping (`patience=7` on validation Macro-F1) and checkpoint selection use an internal 10% validation split carved strictly from training folds.

| Train–Test Split | Train / Val / Test | Accuracy (%) | Macro Precision (%) | Macro Recall (%) | Macro F1 (%) | PD Precision (%) | PD Recall (%) | PD F1 (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **70:30** | 5082 / 389 / 2345 | 86.78 | 83.29 | **87.26** | 84.87 | 70.11 | **87.76** | **77.95** |
| **75:25** | 5082 / 779 / 1955 | 87.31 | 83.69 | 86.76 | 84.90 | **70.59** | 83.61 | 76.55 |
| **80:20** | 5471 / 779 / 1566 | **88.83** | **84.53** | 86.49 | **85.39** | 69.72 | 77.95 | 73.61 |
| **85:15** | 5861 / 778 / 1177 | 87.17 | 83.09 | 85.47 | 84.10 | 68.86 | 78.77 | 73.48 |

- **Best Overall Accuracy & Macro-F1**: `80:20` split (`88.83%` accuracy, `85.39%` Macro-F1).
- **Highest PD Sensitivity**: `70:30` split (`87.76%` PD recall, `77.95%` PD F1, `93.77%` PD-vs-Rest binary accuracy).

For the full technical report, see [PROJECT_REPORT.md](PROJECT_REPORT.md).

---

## 5. Repository Structure

```text
Parkinson_MRI_Project/
├── models/
│   ├── vae.py                    # Convolutional VAE encoder, decoder & loss
│   ├── mamba2.py                 # Pure-PyTorch Mamba-2 SSD blocks & encoder
│   └── hybrid_model.py           # Unified Hybrid VAE + Mamba-2 classifier
├── training/
│   ├── dataset.py                # Dataset loader & StratifiedGroupKFold splits
│   ├── train.py                  # Training loop, AMP, early stopping & checkpointing
│   └── experiment_runner.py      # End-to-end 4-split experiment orchestrator
├── evaluation/
│   ├── metrics.py                # Per-class, macro, weighted & binary PD metrics
│   ├── confusion_matrix.py       # Multiclass & PD-vs-Rest confusion matrices
│   └── comparison.py             # Consolidated CSV/Excel & comparison charts
├── results/                      # Per-split metrics, reports & consolidated_results.csv
├── checkpoints/                  # Saved best model weights per split
├── notebooks/                    # Exploratory & preprocessing Jupyter notebooks
├── plots/                        # Cross-experiment comparison figures
├── app.py                        # Streamlit interactive dashboard & live MRI predictor
├── predict.py                    # Single-image inference module
├── config.py                     # Central hyperparameter & path configuration
├── prepare_roi_dataset.py        # MRI preprocessing & VAE U-Net ROI extraction
├── PROJECT_REPORT.md             # Detailed experimental report
└── requirements.txt              # Python dependencies
```

---

## 6. Setup & Usage

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   pip install streamlit  # required for the interactive dashboard (app.py)
   ```

2. **Prepare the ROI dataset** (requires `MRI-data.zip` in the parent workspace directory):
   ```bash
   python prepare_roi_dataset.py
   ```

3. **Run all four split experiments & evaluations**:
   ```bash
   python training/experiment_runner.py
   ```

4. **Run single-image inference**:
   ```bash
   python predict.py
   ```

5. **Launch the interactive Streamlit dashboard**:
   ```bash
   python -m streamlit run app.py
   ```

---

## Author

- **Nikhil** (`Nikhil663-coder`) — Student Research & Implementation
