import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
import torch

torch.set_num_threads(1)

from model import CLASS_NAMES, ROOT_CAUSE_MAP, WaferCNN, compute_ewma, predict_with_gradcam

ROOT_DIR = Path(__file__).resolve().parent
WEIGHTS_PATH = ROOT_DIR / "artifacts" / "best_wafer_cnn.pt"
BUNDLE_PATH = ROOT_DIR / "artifacts" / "wafer_demo_bundle.npz"
METRICS_PATH = ROOT_DIR / "artifacts" / "wafer_metrics.json"

try:
    import pyarrow as _pa  # noqa: F401
    _ARROW_OK = True
except Exception:
    _ARROW_OK = False

st.set_page_config(
    page_title="Wafer Defect & Yield Risk Engine",
    page_icon="🔬",
    layout="wide",
)


def show_table(frame: pd.DataFrame):
    if _ARROW_OK:
        st.dataframe(frame, width="stretch", hide_index=True)
    else:
        st.markdown(frame.to_html(index=False, border=0), unsafe_allow_html=True)


@st.cache_resource
def load_model_and_metrics():
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    model = WaferCNN(num_classes=len(CLASS_NAMES))
    state = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, metrics


@st.cache_data
def load_demo_bundle():
    data = np.load(BUNDLE_PATH, allow_pickle=True)
    return {k: data[k] for k in data.files}


def main():
    model, metrics = load_model_and_metrics()
    bundle = load_demo_bundle()
    temp_T = float(metrics["temperature_T"])

    st.title("Explainable Wafer Defect & Yield Risk Engine")
    st.caption(
        "PyTorch CNN + D4 Symmetry + Grad-CAM + Temperature Scaling + Bayes Cost Optimization + EWMA Drift | Bhisham Sharma"
    )

    tab_inspect, tab_drift, tab_bench = st.tabs([
        "Live Wafer Inspector & Grad-CAM",
        "Lot Yield Drift Monitor (EWMA)",
        "Test Benchmarks & Calibration",
    ])

    with tab_inspect:
        st.subheader("Inspect Unseen Test Wafer & Expected Yield Risk")
        c_left, c_mid, c_right = st.columns(3)

        with c_left:
            selected_class = st.selectbox("Select Defect Category", CLASS_NAMES, index=CLASS_NAMES.index("Scratch"))
            class_idx = CLASS_NAMES.index(selected_class)
            matching = np.where(bundle["demo_y"] == class_idx)[0]
            sample_pos = st.slider("Sample Wafer #", 1, len(matching), 1)
            row_id = int(matching[sample_pos - 1])
            rot_k = st.select_slider("Rotate Wafer (D4 Symmetry Test)", options=[0, 90, 180, 270], value=0)

        with c_mid:
            c_inspect = st.number_input("Inspection Cost (Rs)", min_value=100, max_value=10000, value=500, step=100)
            c_miss = st.number_input("Missed Defect Yield Loss (Rs)", min_value=1000, max_value=500000, value=25000, step=1000)

        wmap = np.rot90(bundle["demo_X"][row_id], k=rot_k // 90).copy()
        probs, pred_idx, cam, latency_ms = predict_with_gradcam(model, wmap, temperature=temp_T)

        p_defect = float(1.0 - probs[0])
        exp_loss_pass = p_defect * c_miss
        flag_inspect = exp_loss_pass > c_inspect
        pred_name = CLASS_NAMES[pred_idx]

        with c_right:
            st.metric("Predicted Class", pred_name, delta=f"True: {selected_class}")
            st.metric("Calibrated Defect Risk", f"{p_defect * 100:.1f}%")
            st.metric("CPU Inference Latency", f"{latency_ms:.2f} ms")

        if flag_inspect:
            st.error(
                f"ACTION: INSPECT / CHECK TOOL — Expected loss if passed (`Rs {exp_loss_pass:,.0f}`) "
                f"> Inspection cost (`Rs {c_inspect:,.0f}`). {ROOT_CAUSE_MAP[pred_name]}"
            )
        else:
            st.success(
                f"ACTION: PASS WAFER — Expected loss (`Rs {exp_loss_pass:,.0f}`) "
                f"<= Inspection cost (`Rs {c_inspect:,.0f}`)."
            )

        p1, p2, p3 = st.columns([1, 1, 1.3])
        with p1:
            fig1, ax1 = plt.subplots(figsize=(4, 4))
            ax1.imshow(wmap, cmap="viridis", vmin=0, vmax=2)
            ax1.set_title(f"{bundle['demo_lots'][row_id]} | Wafer #{int(bundle['demo_widx'][row_id])}")
            ax1.axis("off")
            st.pyplot(fig1)
            plt.close(fig1)

        with p2:
            fig2, ax2 = plt.subplots(figsize=(4, 4))
            ax2.imshow(wmap, cmap="gray")
            ax2.imshow(cam, cmap="jet", alpha=0.55)
            ax2.set_title(f"Grad-CAM Proof ({pred_name})")
            ax2.axis("off")
            st.pyplot(fig2)
            plt.close(fig2)

        with p3:
            prob_df = pd.DataFrame({"Class": CLASS_NAMES, "Calibrated Prob (%)": np.round(probs * 100, 2)})
            prob_df = prob_df.sort_values("Calibrated Prob (%)", ascending=True)
            fig3, ax3 = plt.subplots(figsize=(5, 4))
            ax3.barh(prob_df["Class"], prob_df["Calibrated Prob (%)"], color="#1f77b4")
            ax3.set_xlim(0, 105)
            ax3.set_xlabel("Calibrated Probability (%)")
            ax3.set_title(f"Softmax(logits / T={temp_T:.3f})")
            ax3.grid(axis="x", alpha=0.25)
            plt.tight_layout()
            st.pyplot(fig3)
            plt.close(fig3)

    with tab_drift:
        st.subheader("Sequential Lot Yield Drift (EWMA Control Chart)")
        lot_options = list(dict.fromkeys(bundle["lot_names"].tolist()))
        default_lot_idx = lot_options.index("lot1387") if "lot1387" in lot_options else 0

        d1, d2, d3 = st.columns(3)
        chosen_lot = d1.selectbox("Select Unseen Test Lot", lot_options, index=default_lot_idx)
        lam = d2.slider("EWMA Smoothing (lambda)", 0.1, 0.7, 0.3, 0.05)
        ucl = d3.slider("Drift Alert Threshold (UCL %)", 3.0, 25.0, 10.0, 1.0)

        mask = bundle["lot_names"] == chosen_lot
        order = np.argsort(bundle["lot_widx"][mask])
        widx = bundle["lot_widx"][mask][order]
        raw_fail = bundle["lot_fail_pct"][mask][order]
        true_y = bundle["lot_y"][mask][order]
        lot_grids = bundle["lot_X"][mask][order]

        ewma = compute_ewma(raw_fail, lam=lam)
        pred_labels = []
        with torch.no_grad():
            for g in lot_grids:
                x = torch.from_numpy(g.astype(np.int64))
                x_3ch = torch.nn.functional.one_hot(x, 3).permute(2, 0, 1).float().unsqueeze(0)
                pred_labels.append(CLASS_NAMES[int(model(x_3ch).argmax(dim=1).item())])

        fig_ewma, ax_ewma = plt.subplots(figsize=(10, 4))
        ax_ewma.plot(widx, raw_fail, "o--", color="gray", alpha=0.6, label="Raw Fail % per Wafer")
        ax_ewma.plot(widx, ewma, "s-", color="#d62728", lw=2.2, label=f"EWMA Trend (lambda={lam:.2f})")
        ax_ewma.axhline(ucl, color="black", linestyle=":", lw=1.5, label=f"Alert Line (UCL = {ucl:.1f}%)")
        ax_ewma.set_xlabel("Wafer Sequence Index (1 -> 25)")
        ax_ewma.set_ylabel("Failed Dies (%)")
        ax_ewma.set_title(f"Batch Yield Drift — {chosen_lot} ({len(widx)} wafers)")
        ax_ewma.legend()
        ax_ewma.grid(alpha=0.25)
        plt.tight_layout()
        st.pyplot(fig_ewma)
        plt.close(fig_ewma)

        lot_table = pd.DataFrame({
            "Wafer #": widx.astype(int),
            "True Class": [CLASS_NAMES[int(i)] for i in true_y],
            "CNN Pred": pred_labels,
            "Fail Dies (%)": np.round(raw_fail, 2),
            "EWMA (%)": np.round(ewma, 2),
            "Alert": ["DRIFT ALERT" if v > ucl else "OK" for v in ewma],
        })
        show_table(lot_table)

    with tab_bench:
        st.subheader("Unseen Test Set Benchmarks (28,837 Wafers, Zero Lot Overlap)")
        cb = metrics["cost_benchmark"]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Test Accuracy", f"{metrics['test_accuracy'] * 100:.2f}%")
        k2.metric("Test Macro-F1 (9 Classes)", f"{metrics['test_macro_f1']:.4f}")
        k3.metric("ECE After Calibration", f"{metrics['ece_after']:.4f}", delta=f"Before: {metrics['ece_before']:.4f}")
        k4.metric("Quant Loss Reduction", f"{cb['savings_pct']:.1f}%", delta=f"Missed: {cb['argmax_missed']} -> {cb['quant_missed']}")

        c1, c2 = st.columns(2)
        with c1:
            hist_df = pd.DataFrame(metrics["history"])
            fig_h, ax_h = plt.subplots(figsize=(6, 4.2))
            ax_h.plot(hist_df["epoch"], hist_df["train_loss"], "o-", label="Train Loss")
            ax_h.plot(hist_df["epoch"], hist_df["val_loss"], "s-", label="Val Loss")
            ax_h.plot(hist_df["epoch"], hist_df["val_f1"], "^--", label="Val Macro-F1")
            ax_h.set_xlabel("Epoch")
            ax_h.set_title("Training Convergence (Best Val F1 = 0.8571)")
            ax_h.legend()
            ax_h.grid(alpha=0.25)
            plt.tight_layout()
            st.pyplot(fig_h)
            plt.close(fig_h)

        with c2:
            cm = np.array(metrics["confusion_matrix_pct"])
            fig_cm, ax_cm = plt.subplots(figsize=(6.5, 4.8))
            sns.heatmap(cm, annot=True, fmt=".1f", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax_cm)
            ax_cm.set_title("Test Confusion Matrix (% Recall per True Class)")
            ax_cm.set_xlabel("Predicted")
            ax_cm.set_ylabel("Actual")
            plt.tight_layout()
            st.pyplot(fig_cm)
            plt.close(fig_cm)

        st.subheader("Per-Class Test Report")
        rows = []
        for cname in CLASS_NAMES:
            r = metrics["per_class_report"][cname]
            rows.append({
                "Class": cname,
                "Precision": round(r["precision"], 4),
                "Recall": round(r["recall"], 4),
                "F1-Score": round(r["f1-score"], 4),
                "Support": int(r["support"]),
            })
        show_table(pd.DataFrame(rows))


if __name__ == "__main__":
    main()
