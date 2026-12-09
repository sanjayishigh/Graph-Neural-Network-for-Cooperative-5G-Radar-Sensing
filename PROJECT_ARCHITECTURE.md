# Project Architecture & System Design

## 1. System Overview

The **Cooperative 5G–Radar Sensing Intelligence Platform** is an end-to-end multi-static radar sensing application that fuses distributed radar measurements using a Graph Convolutional Network (GCN). The system is partitioned into a decoupled, high-performance architecture:

```
┌────────────────────────────────────────────────────────────────────────┐
│                        FastAPI Backend Service                         │
│                           (Python / PyTorch)                           │
│                                                                        │
│  ┌───────────────────────┐         ┌────────────────────────────────┐  │
│  │   Synthetic Dataset   │         │    ResidualCooperativeGCN      │  │
│  │ (10,000 Radar Frames) │         │ (7->32->64 GCN + Dual Heads)   │  │
│  └──────────┬────────────┘         └───────────────▲────────────────┘  │
│             │                                      │                   │
│             ▼                                      │                   │
│  ┌─────────────────────────────────────────────────┴────────────────┐  │
│  │  REST API Layer: /health, /network, /demo/{id}, /metrics,        │  │
│  │                  /predict (live custom inference)                │  │
│  └──────────────────────────────────┬───────────────────────────────┘  │
└─────────────────────────────────────┼──────────────────────────────────┘
                                      │ HTTP / JSON (Port 8000)
                                      ▼
┌────────────────────────────────────────────────────────────────────────┐
│                     React Observability Frontend                       │
│                      (Vite / Tailwind / Recharts)                      │
│                                                                        │
│  ┌──────────────────────────────┬───────────────────────────────────┐  │
│  │      Top Navigation Bar      │       KPI Telemetry Matrix        │  │
│  ├──────────────────────────────┴───────────────────────────────────┤  │
│  │            Tactical 2D Radar Scope (SVG, 100m x 60m)             │  │
│  ├──────────────────────────────┬───────────────────────────────────┤  │
│  │    Sensor Telemetry Array    │    Simulation Playback Control    │  │
│  ├──────────────────────────────┴───────────────────────────────────┤  │
│  │    Chronological Trajectory Plot  │  System Event / Audit Stream │  │
│  └───────────────────────────────────┴──────────────────────────────┘  │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Sensor Network Topology

The surveillance field spans a $100\,\text{m} \times 60\,\text{m}$ Cartesian area monitored by 5 distributed multi-static radar stations:

| Sensor ID | Label | X Coordinate (m) | Y Coordinate (m) | Physical Location |
|:---:|:---:|:---:|:---:|:---|
| 0 | R1 | 5.0 | 5.0 | Southwest perimeter |
| 1 | R2 | 50.0 | 5.0 | South-Central baseline |
| 2 | R3 | 95.0 | 5.0 | Southeast perimeter |
| 3 | R4 | 20.0 | 55.0 | Northwest perimeter |
| 4 | R5 | 80.0 | 55.0 | Northeast perimeter |

### Communication Adjacency
Communication links represent bidirectional 5G Ultra-Reliable Low-Latency Communication (URLLC) sidelinks established when inter-sensor distance satisfies $d_{ij} \le 65.0\,\text{m}$.

The symmetric adjacency matrix $\mathbf{A} \in \{0, 1\}^{5 \times 5}$ is:

$$\mathbf{A} = \begin{bmatrix}
0 & 1 & 0 & 1 & 0 \\
1 & 0 & 1 & 1 & 1 \\
0 & 1 & 0 & 0 & 1 \\
1 & 1 & 0 & 0 & 1 \\
0 & 1 & 1 & 1 & 0
\end{bmatrix}$$

Active communication edges ($E = 7$ bidirectional pairs):
- `(R1, R2)`: $45.0\,\text{m}$
- `(R1, R4)`: $52.2\,\text{m}$
- `(R2, R3)`: $45.0\,\text{m}$
- `(R2, R4)`: $58.3\,\text{m}$
- `(R2, R5)`: $58.3\,\text{m}$
- `(R3, R5)`: $52.2\,\text{m}$
- `(R4, R5)`: $60.0\,\text{m}$

Sensor pairs `(R1, R3)` ($90.0\,\text{m}$), `(R1, R5)` ($92.2\,\text{m}$), and `(R3, R4)` ($92.2\,\text{m}$) exceed the $65.0\,\text{m}$ threshold and rely on multi-hop graph message passing through intermediate nodes (primarily node R2).

---

## 3. Data Flow & Inference Pipeline

```
Raw Sensor Observations (5 stations x 7 attributes)
  │
  ├─► Confidence-Weighted Fusion Baseline (p_fusion)
  │
  ├─► Feature Standardization: x_norm = (x - x_mean) / x_std
  │
  ├─► Graph Convolution 1: H^(1) = ReLU( A_norm * X_norm * W_1 + b_1 )
  │
  ├─► Graph Convolution 2: H^(2) = ReLU( A_norm * H^(1) * W_2 + b_2 )
  │
  ├─► Global Mean Pooling: h_graph = mean( H^(2), dim=nodes )  [64-dim]
  │     │
  │     ├─► Detection Head (64 -> 32 -> 1) ──► Sigmoid ──► P(Target Present)
  │     │
  │     └─► Correction Head (64 -> 32 -> 2) ──► Residual displacement (dx, dy)
  │
  └─► Coordinate Reconstruction: p_pred = p_fusion + (dx, dy) * y_std
```

### Node Feature Vector
Each node $i \in \{0, \dots, 4\}$ provides a 7-dimensional feature vector:
1. `sensor_x`: Fixed radar coordinate $x_i$ (meters)
2. `sensor_y`: Fixed radar coordinate $y_i$ (meters)
3. `estimated_x`: Local radar observation estimate $\hat{x}_i$ (meters)
4. `estimated_y`: Local radar observation estimate $\hat{y}_i$ (meters)
5. `radial_velocity`: Doppler velocity $v_{r,i}$ along sensor-target line of sight (m/s)
6. `snr`: Local Signal-to-Noise Ratio (dB)
7. `detection_confidence`: Local detector heuristic confidence $c_i \in [0.0, 1.0]$

---

## 4. Backend Service Architecture

The backend is built with **FastAPI** (`backend/main.py`) and is organized into modular layers:

- **Model Execution Layer**: Loads the trained checkpoint `cooperative_radar_residual_gcn.pth` with normalization vectors into memory on startup. Operates CPU inference synchronously with low latency ($< 5\,\text{ms}$ per graph forward pass).
- **Simulation Replay Engine**: Indexes `radar_graph_dataset.npz` (10,000 frames) allowing random-access seek and playback with ground-truth trajectory data.
- **Live Inference Engine**: Exposes `POST /predict` where external sensor arrays can submit custom 5-node observations and receive real-time detection and fused localization coordinates without ground-truth contamination.
- **Evaluation Service**: Serves verified held-out benchmark metrics via `GET /metrics`.
- **CORS & Middleware**: Configured for local cross-origin requests from the React development server (`localhost:3000`).

### REST API Contract

| Route | Method | Payload / Params | Return Type | Description |
|:---|:---:|:---|:---|:---|
| `/health` | `GET` | None | `HealthResponse` | Service status, device, model state, frame capacity |
| `/network` | `GET` | None | `NetworkResponse` | Radar coordinates, adjacency matrix, normalization statistics |
| `/demo/{frame_id}` | `GET` | `frame_id: int` | `FrameResponse` | Complete telemetry frame with ground truth, baselines, and GNN |
| `/metrics` | `GET` | None | `MetricsResponse` | Held-out test evaluation benchmarks |
| `/predict` | `POST` | `PredictRequest` (5 sensors) | `PredictResponse` | Operational inference on arbitrary observations (no ground truth) |

---

## 5. Frontend Architecture & Component Hierarchy

The frontend is a single-page React 18 application built with Vite and Tailwind CSS. It uses an industrial observability palette:

```
App.jsx (Root Application State & Playback Coordinator)
 ├── TopNavbar.jsx (System status, playback action triggers, telemetry export)
 ├── Sidebar.jsx (Page navigation: Overview, Network, Tracking, Analytics, Performance, Settings)
 └── [Active Route View]
      ├── Overview:
      │    ├── KPISection.jsx (Active nodes, detection status, confidence, coordinates)
      │    ├── RadarVisualization.jsx (Isometric Cartesian SVG scope, leader callouts)
      │    ├── SimulationControls.jsx (Play/pause, step forward/back, scrubber, speed)
      │    ├── SensorDetailsPanel.jsx (5-node telemetry cards with Doppler & SNR)
      │    ├── TargetTrackingPanel.jsx (Recharts trajectory history & error trend)
      │    └── EventLog.jsx (Chronological timestamped audit log)
      ├── Radar Network: Focus view on sensor graph, coverage rings, and link health
      ├── Target Tracking: Historical trajectory plots and coordinate error trends
      ├── GNN Analytics: Layer graph inspection, normalized adjacency, feature matrices
      ├── Model Performance: Held-out benchmark metrics, error histograms, ablation tables
      └── System Settings: Layer display toggles, custom inference playground, JSON/CSV exports
```

### Visual Token Hierarchy
- Main Background: `#111827` (slate dark gray)
- Sidebar / Header: `#151C29` (deep slate navy)
- Card Containers: `#1F2937` with 1px border `#374151`
- Accent Secondary: `#273244`
- Text Primary: `#F3F4F6`
- Text Secondary: `#9CA3AF`
- Accent Blue: `#4F7CAC`
- GNN Teal: `#38A3A5`
- Target Amber: `#D4A24C`
- Error / Alarm Red: `#C76B6B`
- Status Green: `#3F9B7A`
- Fusion Purple: `#8B7BA8`

