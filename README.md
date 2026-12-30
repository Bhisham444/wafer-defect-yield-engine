# Explainable Wafer Defect & Yield Risk Engine

End-to-end semiconductor wafer map defect classification, spatial explainability, and quantitative yield-risk monitoring built on the **WM-811K** fabrication dataset (`172,950` labeled wafers across `10,762` lots and `9` defect classes).

Inspired by manual device-testing bottlenecks seen during hardware/device characterization internships at **SCL Mohali** and **P3C Technology**, this system combines PyTorch deep learning with probability calibration, cost-optimal thresholding, and sequential batch drift control.

---

## Core Pipeline

1. **Leakage-Free Preprocessing & Lot-Safe Splitting:**
   - Resized `346` variable wafer grid dimensions (`0 = background, 1 = pass die, 2 = fail die`) to uniform `64x64` grids via nearest-neighbor interpolation and expanded each into **3 binary one-hot channels** (`3 x 64 x 64`).
   - Split wafers into Train (`115,295`), Val (`28,818`), and Test (`28,837`) using `StratifiedGroupKFold(n_splits=6)` grouped by `lotName` (**0 lot overlap** between train and test).
2. **D4 Symmetry Augmentation & Cost-Sensitive CNN (`model.py`):**
   - Applied lossless circular wafer symmetries (`90°/180°/270°` rotations + horizontal flip) during training.
   - Built a 4-block PyTorch CNN (`391,689` params) ending in `AdaptiveAvgPool2d(1,1)` (`256 x 8 x 8` preserved before pooling for crisp localization) and trained with smoothed inverse class weights (`1 / sqrt(count)`) to handle severe imbalance (`~85%` `none` vs `149` `Near-full`).
3. **Grad-CAM Visual Explainability:**
   - Hooks on `block4` (`256 x 8 x 8`) compute class-specific spatial heatmaps highlighting exact defect regions (`Scratch`, `Edge-Ring`, `Center`, `Donut`) alongside root-cause tool recommendations.
4. **Quant Calibration, Cost Optimization & Drift Control:**
   - **Temperature Scaling (`T = 0.7741` fit on Val logits):** Reduced Test Expected Calibration Error (ECE) nearly **5x** (`0.0204 -> 0.0042`).
   - **Bayes Expected-Loss Policy:** Replaced blind `argmax` with cost-optimal inspection (`Inspect` when `P(Defect) * C_miss > C_inspect`, `Rs 500` vs `Rs 25,000`), lifting Defect Recall from `93.29%` (`285` missed) to **`99.44%`** (`24` missed) and cutting simulated factory cost by **`49.2%` (`Rs 45.75L` saved on 28,837 test wafers)**.
   - **Batch EWMA Drift Monitor (`lambda = 0.3`):** Smooths die-failure percentage across sequential `waferIndex (1 -> 25)` inside each lot to filter isolated spikes while catching sustained tool drift.

---

## Verified Unseen Test Results (`n = 28,837`)

- **Test Accuracy:** `96.72%`
- **Test Macro-F1 (9 classes):** `0.8534` | **Test Macro-Recall:** `0.8831`
- **Rare-Class Test Recall:** `Near-full = 100.0%` (`24/24`), `Random = 92.4%`, `Edge-Ring = 94.9%`, `Center = 90.9%`, `Donut = 88.0%`, `Scratch = 79.8%`
- **Calibration ECE:** `0.0204 -> 0.0042` (`T = 0.7741`)
- **Yield Loss Reduction:** `Rs 9,299,000` (Argmax) -> `Rs 4,723,500` (Quant Cost-Opt) = **`49.2%` saved**

---

## Diagnostic Plots

<p align="center">
  <img src="reports/figures/gradcam_samples.png" width="95%" alt="Grad-CAM Spatial Explanations" />
</p>

<p align="center">
  <img src="reports/figures/training_and_ewma.png" width="95%" alt="Training Convergence and Lot 1387 EWMA Drift" />
</p>

<p align="center">
  <img src="reports/figures/confusion_matrix.png" width="75%" alt="Test Set Confusion Matrix" />
</p>

---

## Project Structure

```text
wafer-defect-yield-engine/
├── app.py                              # Interactive Streamlit app (Inspector, Grad-CAM, EWMA, Benchmarks)
├── model.py                            # WaferCNN architecture, Grad-CAM hooks & EWMA logic
├── requirements.txt
├── artifacts/
│   ├── best_wafer_cnn.pt               # Trained model weights (391,689 params)
│   ├── wafer_demo_bundle.npz           # Unseen test wafers & 8 test lots for live inference
│   └── wafer_metrics.json              # Verified test metrics, ECE, and cost benchmark
├── notebooks/
│   └── wafer_defect_yield_engine.ipynb # Full training & analysis Colab notebook
├── reports/figures/
└── tests/test_engine.py
```

## Run Locally

```bash
pip install -r requirements.txt
python tests/test_engine.py
streamlit run app.py
```

Bhisham Sharma — [LinkedIn](https://www.linkedin.com/in/bhisham-sharma-a5559622a)
