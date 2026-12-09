# Cooperative Radar Intelligence Platform - Frontend

High-performance, professional React dashboard for cooperative 5G-radar multi-static sensing and Graph Neural Network intelligence.

## Technology Stack

- **React 18** (JavaScript)
- **Vite** build tooling & HMR
- **Tailwind CSS** with aerospace dark-mode aesthetics
- **Framer Motion** for smooth transitions
- **Lucide React** tactical iconography
- **Recharts** for chronological trajectory and multi-baseline error comparisons

## Features

1. **2D Multi-Static Tactical Scope**:
   - 5 radar nodes (R1-R5) placed at precise physical coordinate anchors.
   - 7 communication mesh links based on actual 65.0m transmission adjacency.
   - Dynamic rotating radar sweep beam.
   - Distinct visual markers for GNN predicted target, ground-truth (during dataset replay), confidence-weighted fusion, and individual radar estimation vectors.
2. **Sensor Details Matrix**:
   - Real-time display of local target estimates, Doppler velocity, SNR, and confidence for all 5 radars.
   - Visual alerts highlighting degraded or low-confidence sensors.
3. **Trajectory & Error Tracking**:
   - Time-series tracking comparing Single Radar 0, Confidence Fusion, and Residual Cooperative GCN against Ground Truth.
4. **GNN Architecture Inspector**:
   - Visual inspection of the message passing pipeline: Input (5x7) -> GCN1 (7->32) -> GCN2 (32->64) -> Mean Pool -> Detection Head & Residual Localization Head.
   - Full 5x5 communication adjacency matrix and normalized input features table.
5. **Verified Benchmark Evaluation**:
   - Live metrics loaded directly from `/metrics`.
   - Localization MAE, RMSE, and Euclidean error comparison.
6. **Playback Controller**:
   - Play, pause, step forward, step backward, reset, playback speed (0.5x, 1x, 2x, 4x), and 10,000-frame scrubber.
   - Keyboard shortcuts: `Spacebar` (Play/Pause), `ArrowRight` (Step Forward), `ArrowLeft` (Step Backward), `R` (Reset).
7. **Telemetry & Data Export**:
   - Export frame JSON, export benchmark metrics CSV, and export simulation history JSON.
   - Live custom inference tester for the `/predict` endpoint.

## Running the Frontend

```bash
npm install
npm run dev
```

Opens at [http://localhost:3000](http://localhost:3000). Communicates with the FastAPI backend at `http://127.0.0.1:8000`.
