# Cooperative 5G–Radar Sensing Intelligence Platform

An industrial-grade cooperative multi-static radar sensing intelligence platform powered by a trained **Residual Cooperative Graph Convolutional Network (GCN)**.

Five distributed radar stations (R1–R5) collaborate over simulated 5G communication sidelinks to detect moving airborne targets, reject localized sensor clutter, and achieve sub-meter spatial localization precision via graph message passing.

> **Research & Simulation Notice**: This software platform is an academic and engineering demonstration utilizing synthetic radar simulation data. It does not interface with physical radar transceiver hardware, electromagnetic front-ends, or operational 5G cellular infrastructure.

---

## Technical Documentation Suite

For comprehensive scientific and technical references, consult the dedicated documentation files:
- 🏗️ **[PROJECT_ARCHITECTURE.md](PROJECT_ARCHITECTURE.md)**: System architecture, decoupled FastAPI/React design, 5G mesh network topology, and API contract specifications.
- 📐 **[METHODOLOGY.md](METHODOLOGY.md)**: Multi-static sensing theory, Kipf & Welling GCN formulation, normalized Laplacian operators, confidence-weighted fusion baseline, and residual loss functions.
- 📊 **[RESULTS.md](RESULTS.md)**: Full empirical benchmark metrics (held-out test set and unseen dynamic trajectory generalization experiments).
- ⚠️ **[LIMITATIONS.md](LIMITATIONS.md)**: Transparent scientific disclosures on simulation assumptions, 2D planar constraints, RF channel simplifications, and generalization boundaries.

---

## System Architecture

```
                                      5G MESH NETWORK (7 Links)
  [Radar R1 (5, 5)]   <─────────────────────────>   [Radar R2 (50, 5)]   <─────────────────────────>   [Radar R3 (95, 5)]
         ▲                                                  ▲                                                  ▲
         │                                                  │                                                  │
         ▼                                                  ▼                                                  ▼
  [Radar R4 (20, 55)] <─────────────────────────────────────────────────────────────────────────────>   [Radar R5 (80, 55)]
```

### Graph Neural Network Formulation
- **Nodes ($N=5$)**: Distributed radar stations at known physical coordinates.
- **Node Features ($D=7$)**:
  1. `sensor_x`: Radar X coordinate (m)
  2. `sensor_y`: Radar Y coordinate (m)
  3. `estimated_x`: Local radar target estimate X (m)
  4. `estimated_y`: Local radar target estimate Y (m)
  5. `radial_velocity`: Radial Doppler velocity (m/s)
  6. `snr`: Local Signal-to-Noise Ratio (dB)
  7. `detection_confidence`: Local detection confidence score $[0.0, 1.0]$
- **Adjacency Matrix ($A \in \mathbb{R}^{5 \times 5}$)**: Symmetric 5G sidelinks within a $65.0\,\text{m}$ communication radius (7 active full-duplex edges).
- **GNN Model (`ResidualCooperativeGCN`)**:
  - Input Features: $\mathbb{R}^{5 \times 7}$
  - Graph Convolution 1: $7 \to 32$ with normalized adjacency $\mathbf{\hat{A}} = \mathbf{\tilde{D}}^{-\frac{1}{2}} \mathbf{\tilde{A}} \mathbf{\tilde{D}}^{-\frac{1}{2}}$ and ReLU
  - Graph Convolution 2: $32 \to 64$ with ReLU
  - Global Mean Pooling across the 5 nodes $\to$ graph embedding $\mathbf{h} \in \mathbb{R}^{64}$
  - **Detection Head**: MLP $(64 \to 32 \to 1)$ with Sigmoid for target detection classification
  - **Residual Correction Head**: MLP $(64 \to 32 \to 2)$ predicting spatial displacement offset $(\Delta x, \Delta y)$
  - **Final Predicted Coordinates**:
    $$\mathbf{p}_{\text{GNN}} = \mathbf{p}_{\text{fusion}} + (\Delta x, \Delta y) \odot \boldsymbol{\sigma}_y$$
    where $\mathbf{p}_{\text{fusion}}$ is the confidence-weighted local target estimate baseline.

---

## Held-Out Benchmark Performance

Evaluated on $1,500$ held-out synthetic test frames (seeded 70/15/15 train/val/test split):

### Localization Error Comparison (Meters — Lower is Better)

| Method | Coordinate MAE | Coordinate RMSE | Mean Euclidean Error | Error Reduction vs. Single Radar |
|:---|---:|---:|---:|---:|
| **Single Radar 0 (Baseline)** | 2.151 m | 4.047 m | 3.363 m | *Baseline* |
| **Confidence Fusion** | 0.454 m | 0.583 m | 0.709 m | **78.9%** |
| **Residual Cooperative GCN (Ours)** | **0.425 m** | **0.547 m** | **0.668 m** | **80.1%** |

### Detection Head Classification Metrics

| Metric | Score | Physical Significance |
|:---|---:|:---|
| **Accuracy** | **86.59%** | Discrimination between true targets and clutter |
| **Precision** | **93.92%** | High tracking reliability, minimal false alarms |
| **Recall ($P_d$)** | **89.63%** | Target detection probability across all frames |
| **F1 Score** | **91.72%** | Balanced harmonic precision/recall metric |

---

## Engineering User Interface & Visual Design

The dashboard was redesigned to follow a restrained, aerospace-grade engineering monitoring aesthetic (inspired by Cambridge Pixel SPx Fuse and modern telemetry surveillance consoles):

- **Color Tokens**:
  - Background: `#111827` (slate dark gray)
  - Sidebar / Header: `#151C29`
  - Cards & Containers: `#1F2937` with 1px border `#374151`
  - Secondary Accents: `#273244`
  - Primary Text: `#F3F4F6` | Secondary Text: `#9CA3AF`
  - Primary Accent: `#4F7CAC` | Success: `#3F9B7A` | Warning: `#D4A24C` | Error: `#C76B6B`
  - GNN Prediction: Teal (`#38A3A5`) | Ground Truth: Amber (`#D4A24C`) | Fusion: Muted Purple (`#8B7BA8`)
- **Key Modules**:
  1. **Radar Network Scope**: Isometric 2D Cartesian display ($100\,\text{m} \times 60\,\text{m}$), $10\,\text{m}$ grid markers, 5 radar nodes, dashed communication links, and dynamic leader line callouts that prevent label overlapping.
  2. **KPI Telemetry Matrix**: Real-time readouts for active nodes, target detection status, detection confidence, and predicted coordinates.
  3. **Sensor Array Table**: Live status, coordinates, Doppler velocity, SNR, and confidence for all 5 stations.
  4. **Target Tracking History**: Dual-axis chronological plots displaying multi-method coordinate trajectories and real-time localization error curves.
  5. **Simulation Controller**: Play, pause, step forward/backward, speed multiplier ($0.5\times$ to $4\times$), and scrub bar.
  6. **GNN Analytics & Model Performance**: Deep inspection of graph convolutions, normalized adjacency matrix heatmaps, and held-out benchmark comparative charts.
  7. **System Settings & Custom Live Inference**: Interactive testing panel to submit arbitrary sensor measurements to `POST /predict` with live visual scope updates.

---

## Quick Start & Verification Guide

### 1. Start the FastAPI Backend

```bash
cd cooperative-radar-gnn

# Install Python requirements
pip install -r requirements.txt

# Launch FastAPI backend service
python backend/main.py
# Or using uvicorn directly:
uvicorn main:app --host 127.0.0.1 --port 8000
```

The backend starts at `http://127.0.0.1:8000`. Interactive OpenAPI documentation is accessible at `http://127.0.0.1:8000/docs`.

### 2. Start the React Frontend

In a separate terminal:

```bash
cd cooperative-radar-gnn/frontend

# Install frontend dependencies (if not already installed)
npm install

# Start Vite development server
npm run dev
```

Open your browser at **`http://localhost:3000`**.

### 3. Build Frontend for Production

```bash
cd cooperative-radar-gnn/frontend
npm run build
```

The production bundle is output to `frontend/dist/`.

### 4. Run the Unseen Trajectory Scientific Evaluation

To independently evaluate the trained model on a novel dynamic trajectory without retraining:

```bash
cd cooperative-radar-gnn
python backend/evaluate_unseen.py
```

Results are saved to `CooperativeRadarGNN/model_artifacts_v2/unseen_trajectory_evaluation.json`.

---

## REST API Reference

| Method | Endpoint | Description |
|:---|:---|:---|
| `GET` | `/health` | System status, device, model state, and total dataset frame count |
| `GET` | `/network` | 5 radar station positions, adjacency matrix, and normalization parameters |
| `GET` | `/demo/{frame_id}` | Replay frame (0–9,999) with ground truth, baseline comparisons, and GNN prediction |
| `GET` | `/metrics` | Official held-out test evaluation benchmarks |
| `POST` | `/predict` | Operational live inference on 5 custom sensor observations (no ground truth exposed) |

---

## Keyboard Shortcuts

- `Spacebar`: Toggle Play / Pause simulation playback
- `ArrowRight`: Step forward one frame
- `ArrowLeft`: Step backward one frame
- `R`: Reset playback to Frame 0
"# Graph-Neural-Network-for-Cooperative-5G-Radar-Sensing" 
