# Cooperative 5G-Radar Sensing Intelligence Platform - Backend

FastAPI service powering the 5G cooperative radar sensing intelligence platform with a trained Residual Cooperative Graph Convolutional Network (GCN).

## Architecture

The system models distributed multi-static radar sensing as graph message-passing:
- **Graph Nodes**: 5 cooperative radar sensors (R1 to R5) located at fixed coordinate points:
  - R1: (5.0, 5.0)
  - R2: (50.0, 5.0)
  - R3: (95.0, 5.0)
  - R4: (20.0, 55.0)
  - R5: (80.0, 55.0)
- **Node Features**: 7 features per radar:
  `[sensor_x, sensor_y, estimated_x, estimated_y, radial_velocity, snr, detection_confidence]`
- **Graph Edges**: Communication links based on 65.0m transmission radius adjacency.
- **Model**: `ResidualCooperativeGCN`
  - GCNConv 1 (7 -> 32, ReLU)
  - GCNConv 2 (32 -> 64, ReLU)
  - Global Mean Pooling across radar nodes
  - Detection Head: Binary classification (target presence probability)
  - Residual Correction Head: Predicts \((\Delta x, \Delta y)\) spatial correction on top of the confidence-weighted fusion baseline.

## Endpoints

- `GET /health` - Service health status, model architecture info, device status.
- `GET /network` - Sensor positions, adjacency matrix, communication links, and feature definitions.
- `GET /demo/{frame_id}` - Replay synthetic observation frames (0-9999) with ground truth and baseline comparisons.
- `GET /metrics` - Verified benchmark evaluation metrics on held-out synthetic test data.
- `POST /predict` - Live operational inference endpoint accepting 5 sensor observations (no ground truth).

## Running the Backend

```bash
python -m pip install -r ../requirements.txt
python main.py
# or
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

