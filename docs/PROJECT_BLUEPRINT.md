# Explainable Wafer Defect & Yield Risk Engine — Project Blueprint

**Author:** Bhisham Sharma (M.Tech DCS, IIT Jodhpur)  
**Domain Motivation:** Inspired by real device testing bottlenecks observed during internships at **SCL Mohali** (Si-PIN photodiodes) and **P3C Technology** (solar cell characterization & degradation testing). Built independently on the **MIRLab WM-811K** semiconductor fabrication dataset.  
**Target Resume Title:** `Explainable Wafer Defect & Yield Risk Engine | PyTorch, Grad-CAM, NumPy, Streamlit`

---

## 1. Real-World Factory Problem Statement
In semiconductor fabrication, each circular silicon wafer contains hundreds/thousands of chips ("dies"). After electrical probe testing, each die is recorded as:
- `0`: Background (outside the wafer)
- `1`: Passing chip (working)
- `2`: Failing chip (defective)

**Dataset (`WM-811K` / `qingyi/wm811k-wafer-map` on Kaggle):**
- Total wafers: `811,457` across `46,393` lots (`LSWMD.pkl`)
- Manually labeled subset: `172,950` wafers across **9 classes**:
  `None` (~85%, healthy), `Center`, `Donut`, `Edge-Loc`, `Edge-Ring`, `Loc`, `Random`, `Near-full`, `Scratch`.
- Columns: `waferMap` (variable 2D `H x W` grid), `dieSize`, `lotName` (batch of 25 wafers), `waferIndex` (`1..25`), `failureType`, `trianTestLabel`.

**Why this matters in a real fab:**
1. **Root-Cause Tool Mapping:** Different defect shapes indicate specific broken tools (`Scratch` -> robotic arm/polish pad, `Edge-Ring` -> etching/CVD chamber edge uniformity, `Center` -> spin-coating nozzle, `Donut` -> thermal/plasma uniformity). Late detection ruins entire lots (crores in yield loss).
2. **Severe Class Imbalance:** ~85% wafers are `None`, so naive models achieve high accuracy while missing rare defects.
3. **Explainability Trust (`Grad-CAM`):** A fab engineer will not halt a multi-crore tool on a blind label (`"Scratch 90%"`) without spatial visual proof showing *where* on the wafer the defect lies.
4. **Economic Cost & Batch Drift (Quant Layer):** Missing a defect costs orders of magnitude more than inspecting a clean wafer, and sequential degradation inside a lot (`waferIndex 1 -> 25`) must trigger an early drift alert.

---

## 2. Step-by-Step Technical Architecture

### Step 1: Data Cleaning, 3-Channel Tensor & Lot-Safe Split
- Drop unlabeled rows (`failureType` empty); retain `172,950` labeled wafers.
- Convert variable-size `0/1/2` grids to fixed **`3 x 64 x 64`** binary masks via nearest-neighbor resizing:
  - Channel 0: `wafer == 0` (wafer geometry/empty)
  - Channel 1: `wafer == 1` (passing dies)
  - Channel 2: `wafer == 2` (failing dies)
- Split train/val/test using **`GroupShuffleSplit` on `lotName`** so wafers from the same lot never leak across splits.

### Step 2: Physics Symmetry Augmentation ($D_4$ Group)
- Circular wafers preserve defect semantics under exact `90°, 180°, 270°` rotations and horizontal/vertical flips (8 lossless dihedral symmetries, zero interpolation blur).

### Step 3: Cost-Sensitive PyTorch CNN (`WaferCNN`)
- **4 Conv Blocks:** `Conv2d -> BatchNorm2d -> ReLU` with `MaxPool2d(2)` on the first 3 blocks (`64x64 -> 32x32 -> 16x16 -> 8x8`), keeping Block 4 (`256 x 8 x 8`) without pooling for crisp Grad-CAM resolution.
- **Classifier Head:** `AdaptiveAvgPool2d((1, 1))` (`256` features) -> `Dropout(0.3)` -> `Linear(256, 9)` (`2,313` classifier weights vs ~2.1M if flattened!).
- **Imbalance Handling:** Class-Weighted Cross-Entropy / Focal Loss, evaluated via **Macro F1-Score** and **Per-Class Recall** (also benchmarked against `ResNet-18` on Macro F1 vs params vs `ms/wafer` latency).

### Step 4: Grad-CAM Visual Proof (on Block 4 `8x8` feature maps)
1. Forward hook captures Block 4 feature maps $A^k$ (`256 x 8 x 8`).
2. Backward hook captures gradients $\frac{\partial y^c}{\partial A^k}$ for the predicted defect class $c$.
3. Channel importance weights: $\alpha_k^c = \text{GlobalAvgPool}\!\left(\frac{\partial y^c}{\partial A^k}\right)$.
4. Heatmap: $L_{\text{Grad-CAM}}^c = \text{ReLU}\!\left(\sum_k \alpha_k^c A^k\right)$, upsampled to `64x64` and overlaid on the wafer map.

### Step 5: Quant Layer A — Temperature Scaling + Bayes Cost Matrix
1. **Probability Calibration:** Fit scalar $T > 0$ on validation logits (`Softmax(z / T)`) to minimize NLL and **ECE (Expected Calibration Error)**.
2. **Cost-Optimal Action Policy:** Define fab cost matrix $C(a, k)$ for actions $a \in \{\text{Pass}, \text{Inspect}, \text{Halt Tool}\}$ vs true defect $k$ (e.g., Inspect = ₹500 vs missed critical defect = ₹5,00,000), and pick:
   $$\text{Action}^* = \arg\min_a \sum_{k=1}^{9} P(y=k \mid x)\; C(a, k)$$

### Step 6: Quant Layer B — Batch Drift Detection (`EWMA`)
- Across sequential `waferIndex` (`1..25`) in a `lotName`, compute fail-die fraction $\rho_t = \frac{\#(\text{fail dies})}{\#(\text{total dies})}$.
- Track smoothed statistic $E_t = \lambda \rho_t + (1 - \lambda) E_{t-1}$ (e.g. $\lambda = 0.3$) so isolated random spikes do not cause false alarms while sustained tool drift triggers an early Upper Control Limit (UCL) alert.

### Step 7: Live Streamlit Web Application
- Interactive inspection dashboard: select/upload wafer -> Predicted Defect + Calibrated Probabilities + `PASS/INSPECT/HALT` Cost Decision + Grad-CAM Heatmap + Root-Cause Machine Hint + Lot EWMA Drift Chart + Inference Latency (`ms/wafer`).

---

## 3. Why This, Not That? (Interview Defense Table)

| Stage | Chosen Design | Avoided Alternative | Reason |
| :--- | :--- | :--- | :--- |
| Input | 3 binary masks + Nearest resize | Single `0/1/2` grayscale + Bilinear | Prevents averaging `0` and `2` into fake `1` ("pass die") |
| Split | `GroupShuffleSplit` (`lotName`) | Random `train_test_split` | Prevents lot-level leakage across train/test |
| Augmentation | $D_4$ `90°` rotations & flips | Arbitrary angle rotation / SMOTE | Preserves discrete grid without interpolation blur |
| Head | `AdaptiveAvgPool2d(1,1)` | `Flatten()` | Cuts classifier weights ~900x (2,313 vs ~2.1M) and keeps `8x8` Grad-CAM |
| Imbalance | Weighted / Focal Loss + Macro F1 | Unweighted loss + Accuracy | Accuracy (~85%) hides missed rare defects (`Donut`, `Scratch`) |
| Explainability | Grad-CAM | LIME / raw prediction | Fast single backward pass (`ms`) giving spatial fault proof |
| Risk Rule | Temp Scaling + Expected Cost | Raw `Softmax` + `argmax` | Fixes overconfidence and prices asymmetric failure costs |
| Batch Drift | EWMA (`0.3*new + 0.7*old`) | Single-wafer cutoff | Filters isolated spikes while catching sustained lot drift |

---

## 4. Build Checklist (Step-by-Step, Hands-On)
- [ ] **Phase 1:** Load `LSWMD.pkl` in Python/Colab, inspect shapes, plot sample wafers of all 9 classes, verify lot-safe split, save compact `64x64` 3-channel `.npz` subset.
- [ ] **Phase 2:** Write PyTorch `Dataset`, $D_4$ augmentation, `WaferCNN`, weighted training loop -> evaluate Macro F1 & per-class recall.
- [ ] **Phase 3:** Implement Grad-CAM hooks, `ResNet-18` latency/F1 comparison, Temperature Scaling (`ECE`), Expected-Loss matrix, and Lot `EWMA` drift plot.
- [ ] **Phase 4:** Build `app.py` (Streamlit), write unit tests & clean `README.md`, push to GitHub (`Bhisham444`), and deploy live on Streamlit Cloud.
