"""Streamlit Dashboard for Parkinson's Disease Detection (Hybrid VAE + Mamba-2)."""

from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from PIL import Image

from config import CHECKPOINTS_DIR, PLOTS_DIR, RAW_DATA_DIR, DATASET_SUBPATH, RESULTS_DIR
from predict import load_hybrid_checkpoint, predict_mri

st.set_page_config(
    page_title="Parkinson's MRI Detection (VAE + Mamba-2)",
    page_icon="🧠",
    layout="wide",
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

AVAILABLE_SPLITS = {
    "80:20 (Best Overall - 88.83% Acc)": "80_20",
    "75:25 (87.31% Acc)": "75_25",
    "85:15 (87.17% Acc)": "85_15",
    "70:30 (Best PD Recall - 87.76%)": "70_30",
}


@st.cache_resource
def get_model(split_tag: str):
    ckpt_path = CHECKPOINTS_DIR / f"hybrid_vae_mamba2_{split_tag}.pt"
    return load_hybrid_checkpoint(ckpt_path, DEVICE)


def _norm_for_display(arr):
    lo, hi = arr.min(), arr.max()
    if hi - lo < 1e-6:
        return arr * 0.0
    return (arr - lo) / (hi - lo)


st.title("Parkinson's Disease Detection from Brain MRI")
st.caption(
    f"Hybrid Convolutional VAE + Mamba-2 (SSD) Classifier | Inference Device: **{DEVICE.type.upper()}**"
)

tab_predict, tab_compare, tab_details = st.tabs(
    ["Live MRI Prediction", "Split Comparison", "Per-Experiment Details"]
)

with tab_predict:
    col_cfg, col_main = st.columns([1, 2.3], gap="large")

    with col_cfg:
        st.subheader("Model & Input")
        split_label = st.selectbox("Select Trained Split Checkpoint", list(AVAILABLE_SPLITS.keys()))
        split_tag = AVAILABLE_SPLITS[split_label]
        model, class_names, cfg = get_model(split_tag)

        input_mode = st.radio("MRI Input Source", ["Upload MRI Image", "Use Dataset Test Sample"])
        pil_img = None
        sample_true_cls = None

        if input_mode == "Upload MRI Image":
            uploaded = st.file_uploader("Upload MRI slice (.png, .jpg, .jpeg)", type=["png", "jpg", "jpeg"])
            if uploaded is not None:
                pil_img = Image.open(uploaded)
        else:
            test_root = RAW_DATA_DIR / DATASET_SUBPATH / "test"
            if test_root.is_dir():
                cls_choice = st.selectbox("Sample Class Folder", ["PD", "AD", "CONTROL"])
                sample_files = sorted((test_root / cls_choice).glob("*.png"))[:50]
                if sample_files:
                    chosen = st.selectbox("Sample Slice", sample_files, format_func=lambda p: p.name)
                    pil_img = Image.open(chosen)
                    sample_true_cls = cls_choice
            else:
                st.warning("Local test folder not found. Please upload an MRI image.")

    with col_main:
        if pil_img is None:
            st.info("Upload an MRI slice or select a test sample on the left to run inference.")
        else:
            result = predict_mri(
                pil_img, model, class_names, DEVICE, target_hw=tuple(cfg["image_size"])
            )
            pred_cls = result["predicted_class"]
            conf = result["confidence"] * 100.0

            m1, m2, m3 = st.columns(3)
            m1.metric("Predicted Class", pred_cls)
            m2.metric("Confidence", f"{conf:.2f}%")
            m3.metric("Ground Truth", sample_true_cls if sample_true_cls else "Uploaded")

            c1, c2, c3 = st.columns(3)
            c1.image(result["raw_gray"], caption="1. Raw Input (208×176)", use_container_width=True)
            c2.image(
                _norm_for_display(result["roi_preprocessed"]),
                caption="2. Preprocessed & Masked",
                use_container_width=True,
            )
            c3.image(
                _norm_for_display(result["vae_reconstruction"]),
                caption="3. VAE Latent Reconstruction",
                use_container_width=True,
            )

            st.subheader("Class Probabilities")
            prob_df = pd.DataFrame(
                {
                    "Class": list(result["probabilities"].keys()),
                    "Probability (%)": [v * 100.0 for v in result["probabilities"].values()],
                }
            ).set_index("Class")
            st.bar_chart(prob_df)

with tab_compare:
    st.subheader("Consolidated Performance Across All Four Splits")
    csv_path = RESULTS_DIR / "consolidated_results.csv"
    if csv_path.is_file():
        st.dataframe(pd.read_csv(csv_path), use_container_width=True, hide_index=True)

    combined_plot = PLOTS_DIR / "combined_metrics_comparison.png"
    if combined_plot.is_file():
        st.image(str(combined_plot), caption="Combined Performance Comparison", use_container_width=True)

    p1, p2 = st.columns(2)
    if (PLOTS_DIR / "accuracy_comparison.png").is_file():
        p1.image(str(PLOTS_DIR / "accuracy_comparison.png"), use_container_width=True)
    if (PLOTS_DIR / "f1_comparison.png").is_file():
        p2.image(str(PLOTS_DIR / "f1_comparison.png"), use_container_width=True)

    p3, p4 = st.columns(2)
    if (PLOTS_DIR / "precision_comparison.png").is_file():
        p3.image(str(PLOTS_DIR / "precision_comparison.png"), use_container_width=True)
    if (PLOTS_DIR / "recall_comparison.png").is_file():
        p4.image(str(PLOTS_DIR / "recall_comparison.png"), use_container_width=True)

with tab_details:
    exp_tag = st.selectbox("Select Experiment Split", ["80_20", "75_25", "70_30", "85_15"])
    exp_dir = RESULTS_DIR / f"experiment_{exp_tag}"

    rep_path = exp_dir / "classification_report.csv"
    if rep_path.is_file():
        st.subheader(f"Classification Report ({exp_tag.replace('_', ':')})")
        st.dataframe(pd.read_csv(rep_path), use_container_width=True, hide_index=True)

    loss_img = exp_dir / "loss_curves.png"
    if loss_img.is_file():
        st.image(str(loss_img), caption="Training & Validation Loss / Accuracy Curves", use_container_width=True)

    cm1, cm2, cm3 = st.columns(3)
    if (exp_dir / "confusion_matrix_multiclass_counts.png").is_file():
        cm1.image(str(exp_dir / "confusion_matrix_multiclass_counts.png"), use_container_width=True)
    if (exp_dir / "confusion_matrix_multiclass_normalized.png").is_file():
        cm2.image(str(exp_dir / "confusion_matrix_multiclass_normalized.png"), use_container_width=True)
    if (exp_dir / "confusion_matrix_binary_pd.png").is_file():
        cm3.image(str(exp_dir / "confusion_matrix_binary_pd.png"), use_container_width=True)
