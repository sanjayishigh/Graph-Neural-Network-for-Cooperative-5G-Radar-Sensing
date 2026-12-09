"""
Comprehensive QA Test Suite for Cooperative 5G-Radar Sensing Intelligence Platform
Executes rigorous verification of all API endpoints, model inferences, data constraints,
and documentation/artifact integrity.
"""

import os
import sys
import json
import time
import numpy as np
import torch

# Path setup
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

results = {
    "passed": [],
    "failed": [],
    "fixes": [],
    "limitations": []
}

def log_pass(test_id, name, details=""):
    print(f"  [PASS] {test_id}: {name} {('- ' + details) if details else ''}")
    results["passed"].append({"id": test_id, "name": name, "details": details})

def log_fail(test_id, name, error=""):
    import traceback
    tb = traceback.format_exc()
    print(f"  [FAIL] {test_id}: {name} {('- ' + error) if error else ''}")
    if tb and "NoneType: None" not in tb:
        print(f"    Traceback: {tb.strip()}")
    results["failed"].append({"id": test_id, "name": name, "error": error})

print("=" * 80)
print("COOPERATIVE 5G-RADAR SENSING PLATFORM: FULL QUALITY ASSURANCE SUITE")
print("=" * 80)

# ---------------------------------------------------------------------------
# Test Category 1: Artifact & Documentation Verification
# ---------------------------------------------------------------------------
print("\n--- 1. VERIFYING ARTIFACTS AND DOCUMENTATION ---")
docs_to_check = [
    "README.md",
    "PROJECT_ARCHITECTURE.md",
    "METHODOLOGY.md",
    "RESULTS.md",
    "LIMITATIONS.md",
    "requirements.txt"
]

for doc in docs_to_check:
    doc_path = os.path.join(PROJECT_ROOT, doc)
    if os.path.exists(doc_path) and os.path.getsize(doc_path) > 10:
        log_pass("DOC_CHECK", f"Documentation file '{doc}' exists and is populated ({os.path.getsize(doc_path)} bytes)")
    else:
        log_fail("DOC_CHECK", f"Documentation file '{doc}' is missing or empty")

model_artifact_path = os.path.join(
    PROJECT_ROOT, "CooperativeRadarGNN", "model_artifacts_v2", "cooperative_radar_residual_gcn.pth"
)
metrics_artifact_path = os.path.join(
    PROJECT_ROOT, "CooperativeRadarGNN", "model_artifacts_v2", "evaluation_metrics_v2.json"
)
dataset_path = os.path.join(
    PROJECT_ROOT, "CooperativeRadarGNN", "radar_graph_dataset.npz"
)

if os.path.exists(model_artifact_path):
    log_pass("MODEL_ARTIFACT", f"PyTorch checkpoint exists at {model_artifact_path} ({os.path.getsize(model_artifact_path)} bytes)")
else:
    log_fail("MODEL_ARTIFACT", f"Model checkpoint missing at {model_artifact_path}")

if os.path.exists(metrics_artifact_path):
    log_pass("METRICS_ARTIFACT", f"Benchmark metrics JSON exists at {metrics_artifact_path}")
else:
    log_fail("METRICS_ARTIFACT", f"Metrics JSON missing at {metrics_artifact_path}")

if os.path.exists(dataset_path):
    log_pass("DATASET_ARTIFACT", f"Synthetic radar dataset exists at {dataset_path} ({os.path.getsize(dataset_path)} bytes)")
else:
    log_fail("DATASET_ARTIFACT", f"Dataset file missing at {dataset_path}")

# ---------------------------------------------------------------------------
# Test Category 2: Backend Import & Health Endpoint
# ---------------------------------------------------------------------------
print("\n--- 2. VERIFYING BACKEND SYSTEM HEALTH (/health) ---")
try:
    try:
        import backend.main as bm
    except ImportError:
        import main as bm
    health = bm.get_health()
    assert health["status"] == "healthy", f"Status is not healthy: {health['status']}"
    assert health["model_loaded"] is True, "model_loaded is False"
    assert health["total_dataset_frames"] == 10000, f"Expected 10000 frames, got {health['total_dataset_frames']}"
    assert health["sensors_count"] == 5, f"Expected 5 sensors, got {health['sensors_count']}"
    assert health["architecture"] == "ResidualCooperativeGCN"
    log_pass("GET /health", "System health report verified", f"Status: {health['status']}, Frames: {health['total_dataset_frames']}")
except Exception as e:
    log_fail("GET /health", "Health verification failed", str(e))

# ---------------------------------------------------------------------------
# Test Category 3: Network Topology Endpoint (/network)
# ---------------------------------------------------------------------------
print("\n--- 3. VERIFYING NETWORK TOPOLOGY (/network) ---")
try:
    network = bm.get_network()
    sensors = network["sensors"]
    assert len(sensors) == 5, f"Expected 5 sensors, found {len(sensors)}"
    
    # Expected sensor positions
    expected_pos = [(5.0, 5.0), (50.0, 5.0), (95.0, 5.0), (20.0, 55.0), (80.0, 55.0)]
    for i, s in enumerate(sensors):
        assert abs(s["x"] - expected_pos[i][0]) < 1e-3, f"Sensor {i} X position mismatch"
        assert abs(s["y"] - expected_pos[i][1]) < 1e-3, f"Sensor {i} Y position mismatch"
        assert s["name"] == f"Radar R{i+1}"
    
    links = network["communication_links"]
    assert len(links) == 7, f"Expected 7 bidirectional links, got {len(links)}"
    
    adj = np.array(network["adjacency_matrix"])
    assert adj.shape == (5, 5), f"Adjacency matrix shape is {adj.shape}"
    # Verify symmetry of adjacency matrix
    assert np.allclose(adj, adj.T), "Adjacency matrix is not symmetric"
    
    norm = network["normalization"]
    assert len(norm["x_mean"]) == 7, "x_mean must have 7 features"
    assert len(norm["x_std"]) == 7, "x_std must have 7 features"
    assert len(norm["y_mean"]) == 2, "y_mean must have 2 dimensions"
    assert len(norm["y_std"]) == 2, "y_std must have 2 dimensions"
    
    log_pass("GET /network", "Network topology verified", f"5 sensors, 7 edges, symmetric adjacency, 7 feature normalization")
except Exception as e:
    log_fail("GET /network", "Network verification failed", str(e))

# ---------------------------------------------------------------------------
# Test Category 4: Frame Replay (/demo/0, /demo/100, /demo/9999)
# ---------------------------------------------------------------------------
print("\n--- 4. VERIFYING DEMO FRAME REPLAY (/demo/{frame_id}) ---")
frames_to_test = [0, 100, 9999]
for fid in frames_to_test:
    try:
        frame = bm.get_demo_frame(fid)
        assert frame["frame_id"] == fid, f"Frame ID mismatch: expected {fid}, got {frame['frame_id']}"
        assert frame["mode"] == "synthetic_dataset_replay"
        assert "ground_truth" in frame and frame["ground_truth"] is not None
        assert "sensors" in frame and len(frame["sensors"]) == 5
        assert "gnn_prediction" in frame
        gnn = frame["gnn_prediction"]
        assert "predicted_x" in gnn and "predicted_y" in gnn
        assert "target_detected" in gnn and isinstance(gnn["target_detected"], bool)
        assert "detection_probability" in gnn and 0.0 <= gnn["detection_probability"] <= 1.0
        assert "localization_error" in gnn and gnn["localization_error"] >= 0.0
        
        # Baselines verification
        assert "baselines" in frame
        assert "confidence_fusion" in frame["baselines"]
        assert "single_radar_0" in frame["baselines"]
        
        log_pass(f"GET /demo/{fid}", f"Frame #{fid} telemetry verified",
                 f"GT: ({frame['ground_truth']['target_x']:.1f}, {frame['ground_truth']['target_y']:.1f}), "
                 f"Pred: ({gnn['predicted_x']:.1f}, {gnn['predicted_y']:.1f}), "
                 f"Err: {gnn['localization_error']:.2f}m, "
                 f"Det: {gnn['target_detected']} (p={gnn['detection_probability']:.3f})")
    except Exception as e:
        log_fail(f"GET /demo/{fid}", f"Frame #{fid} verification failed", str(e))

# Test boundary condition: frame 10000 should raise HTTPException 404
try:
    from fastapi import HTTPException
    bm.get_demo_frame(10000)
    log_fail("GET /demo/10000", "Expected HTTPException 404 for out-of-bounds frame 10000, but call succeeded")
except HTTPException as he:
    if he.status_code == 404:
        log_pass("GET /demo/10000", "Out of bounds frame 10000 correctly rejected with 404 Not Found")
    else:
        log_fail("GET /demo/10000", f"Unexpected status code {he.status_code}")
except Exception as e:
    log_fail("GET /demo/10000", "Unexpected error", str(e))

# ---------------------------------------------------------------------------
# Test Category 5: Metrics Endpoint (/metrics)
# ---------------------------------------------------------------------------
print("\n--- 5. VERIFYING BENCHMARK METRICS (/metrics) ---")
try:
    metrics = bm.get_metrics()
    assert "detection_accuracy" in metrics
    assert "test_comparison" in metrics
    assert len(metrics["test_comparison"]) == 3
    
    methods = [row["Method"] for row in metrics["test_comparison"]]
    assert "Single radar 0" in methods
    assert "Confidence fusion" in methods
    assert "Residual GCN" in methods
    
    # Check that Residual GCN has lower Euclidean error than Single Radar 0 and Confidence Fusion
    euc_errors = {row["Method"]: row["Mean Euclidean Error"] for row in metrics["test_comparison"]}
    assert euc_errors["Residual GCN"] < euc_errors["Confidence fusion"], "Residual GCN should beat Confidence Fusion"
    assert euc_errors["Residual GCN"] < euc_errors["Single radar 0"], "Residual GCN should beat Single Radar 0"
    
    log_pass("GET /metrics", "Held-out test benchmark metrics verified",
             f"Accuracy: {metrics['detection_accuracy']*100:.2f}%, "
             f"Single R0 Err: {euc_errors['Single radar 0']:.3f}m, "
             f"Fusion Err: {euc_errors['Confidence fusion']:.3f}m, "
             f"GCN Err: {euc_errors['Residual GCN']:.3f}m")
except Exception as e:
    log_fail("GET /metrics", "Metrics verification failed", str(e))

# ---------------------------------------------------------------------------
# Test Category 6: Live Custom Inference (/predict)
# ---------------------------------------------------------------------------
print("\n--- 6. VERIFYING LIVE CUSTOM INFERENCE (/predict) ---")
try:
    # Build a valid 5-radar observation for a target at (48.0, 32.0)
    sensors_input = []
    for i, (sx, sy) in enumerate([(5.0, 5.0), (50.0, 5.0), (95.0, 5.0), (20.0, 55.0), (80.0, 55.0)]):
        dist = np.hypot(48.0 - sx, 32.0 - sy)
        sensors_input.append(bm.SensorInputItem(
            sensor_id=i,
            sensor_x=sx,
            sensor_y=sy,
            estimated_x=48.0 + float(np.random.normal(0, 0.4)),
            estimated_y=32.0 + float(np.random.normal(0, 0.4)),
            radial_velocity=0.05,
            snr=max(10.0, float(25.0 - 0.15 * dist)),
            detection_confidence=0.88
        ))
    
    req = bm.PredictRequest(sensors=sensors_input)
    t0 = time.time()
    pred_res = bm.predict_live(req)
    infer_time_ms = (time.time() - t0) * 1000
    
    loc = pred_res["localization"]
    det = pred_res["detection"]
    baselines = pred_res["baselines"]
    
    assert "predicted_x" in loc and "predicted_y" in loc
    assert "target_detected" in det and isinstance(det["target_detected"], bool)
    assert det["target_detected"] is True, "Target at (48, 32) should be detected with high confidence"
    assert "confidence_fusion" in baselines
    assert "single_radar_0" in baselines
    assert "node_embeddings" in pred_res
    
    # Verify no ground truth exists in the live prediction payload (prevents data leakage)
    assert "ground_truth" not in pred_res or pred_res.get("ground_truth") is None
    
    # Proximity check
    pred_err = np.hypot(loc["predicted_x"] - 48.0, loc["predicted_y"] - 32.0)
    assert pred_err < 2.0, f"Predicted position too far from input estimates: err = {pred_err:.2f}m"
    
    log_pass("POST /predict", "Live inference completed without ground truth exposure",
             f"Pred: ({loc['predicted_x']:.2f}, {loc['predicted_y']:.2f}), "
             f"Det prob: {det['detection_probability']:.3f}, Latency: {infer_time_ms:.2f}ms")
except Exception as e:
    log_fail("POST /predict", "Live inference test failed", str(e))

# Test clutter / no target observation in /predict
try:
    clutter_input = []
    for i, (sx, sy) in enumerate([(5.0, 5.0), (50.0, 5.0), (95.0, 5.0), (20.0, 55.0), (80.0, 55.0)]):
        clutter_input.append(bm.SensorInputItem(
            sensor_id=i,
            sensor_x=sx,
            sensor_y=sy,
            estimated_x=sx + float(np.random.uniform(-10, 10)),
            estimated_y=sy + float(np.random.uniform(-10, 10)),
            radial_velocity=0.0,
            snr=3.0,
            detection_confidence=0.08
        ))
    req_clutter = bm.PredictRequest(sensors=clutter_input)
    clutter_res = bm.predict_live(req_clutter)
    log_pass("POST /predict (Clutter)", "Low SNR/confidence input processed correctly",
             f"Det prob: {clutter_res['detection']['detection_probability']:.4f}, "
             f"Target detected: {clutter_res['detection']['target_detected']}")
except Exception as e:
    log_fail("POST /predict (Clutter)", "Clutter prediction failed", str(e))

print("=" * 80)
print(f"BACKEND QA SUMMARY: {len(results['passed'])} PASSED, {len(results['failed'])} FAILED")
print("=" * 80)
