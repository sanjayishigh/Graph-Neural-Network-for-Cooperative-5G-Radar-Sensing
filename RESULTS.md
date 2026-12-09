# Empirical Evaluation & Performance Results

## 1. Held-Out Benchmark Performance

The pre-trained `ResidualCooperativeGCN` was evaluated on $1,500$ held-out test frames from the official synthetic radar dataset (`radar_graph_dataset.npz`), corresponding to the seeded $70/15/15$ train/validation/test split.

### Localization Precision Comparison

All errors are measured in meters relative to the ground-truth Cartesian position $\mathbf{p}^* = (x^*, y^*)$:

| Estimation Method | Coordinate MAE (m) | Coordinate RMSE (m) | Mean Euclidean Error (m) | Error Reduction vs. Single Radar |
|:---|---:|---:|---:|---:|
| **Single Radar 0 (Baseline)** | 2.1511 | 4.0473 | 3.3634 | *Reference* |
| **Confidence-Weighted Fusion** | 0.4536 | 0.5829 | 0.7093 | **78.9%** |
| **Residual Cooperative GCN (Ours)** | **0.4254** | **0.5473** | **0.6675** | **80.1%** |

### Relative Improvements:
- **Residual GCN vs. Single Radar 0**: **80.15% reduction** in Mean Euclidean Error (from $3.363\,\text{m}$ down to $0.668\,\text{m}$).
- **Residual GCN vs. Confidence Fusion**: **5.89% additional reduction** in Mean Euclidean Error (from $0.709\,\text{m}$ down to $0.668\,\text{m}$), demonstrating that the graph convolutional network successfully extracts spatial non-linear correlations and geometric cross-sensor biases beyond simple statistical weighting.

---

## 2. Target Detection Head Performance

The detection head classifies target presence ($y=1$) versus false alarm / background clutter ($y=0$) across the test frames:

| Detection Metric | Score | Physical Significance |
|:---|---:|:---|
| **Accuracy** | **86.59%** | Overall correct target discrimination rate |
| **Precision** | **93.92%** | High certainty; very low false alarm rate ($P_{\text{fa}} < 6.1\%$) |
| **Recall ($P_d$)** | **89.63%** | Probability of target detection across all true target frames |
| **F1 Score** | **91.72%** | Balanced harmonic mean of precision and recall |

---

## 3. Generalization on Unseen Dynamic Trajectory

To evaluate scientific validity and ensure that the trained neural network does not merely overfit to the synthetic training distribution, an independent evaluation script (`backend/evaluate_unseen.py`) was executed.

This test evaluated a completely novel $500$-frame Lissajous figure-8 flight path traversing the entire $100\,\text{m} \times 60\,\text{m}$ surveillance domain with intermittent signal loss (10% absent frames), evaluated **strictly zero-shot without retraining or fine-tuning**:

### Unseen Trajectory Localization Results

| Estimation Method | Coordinate MAE (m) | Coordinate RMSE (m) | Mean Euclidean Error (m) | Error Reduction vs. Single Radar |
|:---|---:|---:|---:|---:|
| **Single Radar 0 (Baseline)** | 19.2945 | 31.7722 | 29.3544 | *Reference* |
| **Confidence-Weighted Fusion** | 2.8642 | 3.8916 | 4.6518 | **84.15%** |
| **Residual Cooperative GCN (Ours)** | **2.8253** | **3.8522** | **4.6185** | **84.27%** |

### Unseen Trajectory Detection Results:
- **Precision**: **100.00%** (Zero false alarms on background clutter frames)
- **Accuracy**: **70.00%**
- **Recall**: **66.29%**
- **F1 Score**: **79.73%**
- Confusion Matrix: $\text{TP}=295$, $\text{FP}=0$, $\text{TN}=55$, $\text{FN}=150$

### Analysis of Generalization Behavior:
1. **Robust Error Suppression**: When targets maneuver near the boundary edges of the coverage area (where individual sensors experience severe range degradation), Single Radar 0 error balloons to $29.35\,\text{m}$. Both Confidence Fusion ($4.65\,\text{m}$) and the Residual GCN ($4.62\,\text{m}$) maintain stable bounded tracking, reducing error by over $84\%$.
2. **Conservative Detection Bias**: In out-of-distribution dynamic maneuvers, the GNN exhibits high precision ($100\%$) and zero false alarms, preferring to miss borderline ambiguous targets rather than producing phantom tracks.
3. **Safety of Residual Formulation**: Because the GNN predicts a bounded residual displacement added to the physical fusion baseline, even under extreme maneuvers or unseen dynamics the model cannot produce catastrophic divergence.

