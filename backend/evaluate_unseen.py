"""
Scientific Validity Evaluation: Unseen Simulated Trajectory
Evaluates the pre-trained ResidualCooperativeGCN on a novel, dynamically generated
trajectory across the 100m x 60m surveillance region without retraining.

Preserves the exact trained model checkpoint and does NOT alter
CooperativeRadarGNN/model_artifacts_v2/evaluation_metrics_v2.json.
Results are saved to unseen_trajectory_evaluation.json.
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Path resolution
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
CHECKPOINT_PATH = os.path.join(
    PROJECT_ROOT, "CooperativeRadarGNN", "model_artifacts_v2", "cooperative_radar_residual_gcn.pth"
)
OUTPUT_METRICS_PATH = os.path.join(
    PROJECT_ROOT, "CooperativeRadarGNN", "model_artifacts_v2", "unseen_trajectory_evaluation.json"
)

# ---------------------------------------------------------------------------
# Exact Model Architecture Definition (identical to checkpoint)
# ---------------------------------------------------------------------------
class GCNConv(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        support = self.linear(x)
        return torch.matmul(adj, support)


class ResidualCooperativeGCN(nn.Module):
    def __init__(self, in_features: int = 7, hidden_dim: int = 32, embedding_dim: int = 64):
        super().__init__()
        self.gcn1 = GCNConv(in_features, hidden_dim)
        self.gcn2 = GCNConv(hidden_dim, embedding_dim)

        self.detection_head = nn.Sequential(
            nn.Linear(embedding_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )
        self.correction_head = nn.Sequential(
            nn.Linear(embedding_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 2),
        )

    def forward(self, x: torch.Tensor, adj: torch.Tensor):
        h1 = F.relu(self.gcn1(x, adj))
        h2 = F.relu(self.gcn2(h1, adj))

        if h2.dim() == 3:
            h_graph = torch.mean(h2, dim=1)
        else:
            h_graph = torch.mean(h2, dim=0, keepdim=True)

        det_logits = self.detection_head(h_graph)
        correction = self.correction_head(h_graph)
        return det_logits, correction, h2


# ---------------------------------------------------------------------------
# Sensor positions and communication topology
# ---------------------------------------------------------------------------
SENSOR_POSITIONS = np.array([
    [5.0, 5.0],    # R1: Southwest
    [50.0, 5.0],   # R2: South-Center
    [95.0, 5.0],   # R3: Southeast
    [20.0, 55.0],  # R4: Northwest
    [80.0, 55.0]   # R5: Northeast
], dtype=np.float32)


def generate_unseen_trajectory(num_frames: int = 400, seed: int = 999):
    """
    Generates a novel continuous S-curve / figure-8 flight path across
    the surveillance space [15-85m X, 15-50m Y] with 10% no-target frames.
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 4 * np.pi, num_frames)

    # Parametric Lissajous / figure-8 curve
    true_x = 50.0 + 26.0 * np.sin(t)
    true_y = 32.0 + 13.0 * np.sin(2.0 * t)

    # Velocity components
    dt = 0.5
    vel_x = np.gradient(true_x, dt) * 0.05
    vel_y = np.gradient(true_y, dt) * 0.05

    # Target presence flag: 90% detected, 10% absent (intermittent tracking drop)
    target_present = np.ones(num_frames, dtype=bool)
    absent_intervals = [(80, 110), (250, 275)]
    for start, end in absent_intervals:
        target_present[start:end] = False

    frames_features = []
    ground_truth = []
    is_detected_list = []

    for k in range(num_frames):
        present = target_present[k]
        tx, ty = true_x[k], true_y[k]
        vx, vy = vel_x[k], vel_y[k]

        node_feat = np.zeros((5, 7), dtype=np.float32)

        for i, spos in enumerate(SENSOR_POSITIONS):
            node_feat[i, 0] = spos[0]
            node_feat[i, 1] = spos[1]

            if present:
                rel = np.array([tx - spos[0], ty - spos[1]], dtype=np.float32)
                dist = float(np.linalg.norm(rel))
                angle = float(np.arctan2(rel[1], rel[0]))

                # Sensor detection probability based on distance (nominal coverage ~60m)
                p_detect = 1.0 / (1.0 + np.exp((dist - 55.0) / 6.0))
                detected = bool(rng.uniform(0, 1) < p_detect)

                if detected:
                    noise_r = rng.normal(0, 0.45)
                    noise_theta = rng.normal(0, 0.012)
                    meas_dist = max(1.0, dist + noise_r)
                    meas_theta = angle + noise_theta

                    est_x = spos[0] + meas_dist * np.cos(meas_theta)
                    est_y = spos[1] + meas_dist * np.sin(meas_theta)

                    # Radial Doppler
                    unit = rel / (dist + 1e-6)
                    rad_vel = float(np.dot([vx, vy], unit) + rng.normal(0, 0.04))

                    # SNR calculation
                    snr = float(np.clip(10.0 * np.log10(1e6 / (dist**3 + 1.0)) + rng.normal(0, 0.8), 6.0, 28.0))
                    confidence = float(np.clip(0.65 + 0.30 * (snr / 28.0) + rng.normal(0, 0.03), 0.50, 0.98))
                else:
                    # Sensor missed the target
                    est_x = spos[0] + rng.uniform(-10.0, 10.0)
                    est_y = spos[1] + rng.uniform(-10.0, 10.0)
                    rad_vel = float(rng.normal(0, 0.3))
                    snr = float(rng.uniform(3.0, 8.0))
                    confidence = float(rng.uniform(0.08, 0.25))

                node_feat[i, 2] = est_x
                node_feat[i, 3] = est_y
                node_feat[i, 4] = rad_vel
                node_feat[i, 5] = snr
                node_feat[i, 6] = confidence

            else:
                # No target present (clutter only)
                est_x = spos[0] + rng.uniform(-15.0, 15.0)
                est_y = spos[1] + rng.uniform(-15.0, 15.0)
                node_feat[i, 2] = est_x
                node_feat[i, 3] = est_y
                node_feat[i, 4] = float(rng.normal(0, 0.2))
                node_feat[i, 5] = float(rng.uniform(2.0, 7.0))
                node_feat[i, 6] = float(rng.uniform(0.05, 0.20))

        frames_features.append(node_feat)
        ground_truth.append([tx, ty] if present else [np.nan, np.nan])
        is_detected_list.append(present)

    return (
        np.array(frames_features, dtype=np.float32),
        np.array(ground_truth, dtype=np.float32),
        np.array(is_detected_list, dtype=bool)
    )


def run_evaluation():
    print("=" * 72)
    print("SCIENTIFIC VALIDITY EVALUATION: UNSEEN DYNAMIC TRAJECTORY")
    print("Cooperative 5G-Radar Sensing Platform (Residual Cooperative GCN)")
    print("=" * 72)

    if not os.path.exists(CHECKPOINT_PATH):
        print(f"Error: Trained checkpoint not found at {CHECKPOINT_PATH}")
        sys.exit(1)

    # 1. Load trained checkpoint and exact normalization constants
    device = torch.device("cpu")
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)

    x_mean = np.array(ckpt["x_mean"], dtype=np.float32)
    x_std = np.array(ckpt["x_std"], dtype=np.float32)
    y_mean = np.array(ckpt["y_mean"], dtype=np.float32)
    y_std = np.array(ckpt["y_std"], dtype=np.float32)
    adj_norm = torch.tensor(ckpt["adjacency_normalized"], dtype=torch.float32, device=device)

    model = ResidualCooperativeGCN()
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print("Loaded trained model and normalization parameters.")

    # 2. Generate unseen trajectory
    NUM_FRAMES = 500
    print(f"Generating unseen dynamic trajectory ({NUM_FRAMES} frames, seed=999)...")
    frames_features, ground_truth, targets_present = generate_unseen_trajectory(num_frames=NUM_FRAMES, seed=999)

    # 3. Evaluate Single Radar 0, Confidence Fusion, and Residual GCN
    r0_errors = []
    fusion_errors = []
    gcn_errors = []

    r0_coords = []
    fusion_coords = []
    gcn_coords = []
    true_coords = []

    pred_detected_flags = []
    actual_detected_flags = []

    with torch.no_grad():
        for k in range(NUM_FRAMES):
            feat = frames_features[k]  # (5, 7)
            present = targets_present[k]

            # Confidence Fusion Baseline
            conf = feat[:, 6:7]
            xy_est = feat[:, 2:4]
            conf_sum = float(np.sum(conf))
            if conf_sum > 1e-6:
                fusion_xy = np.sum(conf * xy_est, axis=0) / conf_sum
            else:
                fusion_xy = np.mean(xy_est, axis=0)

            # Single Radar 0 Baseline
            r0_xy = feat[0, 2:4]

            # GNN Forward Pass
            x_norm = (feat - x_mean) / x_std
            x_tensor = torch.tensor(x_norm, dtype=torch.float32, device=device)
            det_logits, correction_norm, _ = model(x_tensor, adj_norm)

            det_prob = float(torch.sigmoid(det_logits.squeeze()).item())
            target_pred = det_prob >= 0.5
            pred_detected_flags.append(target_pred)
            actual_detected_flags.append(present)

            # Residual correction
            corr_np = correction_norm.squeeze(0).cpu().numpy()
            delta_xy = corr_np * y_std
            gcn_xy = fusion_xy + delta_xy

            # Compute localization error only on frames with active targets
            if present:
                gt = ground_truth[k]
                r0_err = float(np.linalg.norm(r0_xy - gt))
                fus_err = float(np.linalg.norm(fusion_xy - gt))
                gcn_err = float(np.linalg.norm(gcn_xy - gt))

                r0_errors.append(r0_err)
                fusion_errors.append(fus_err)
                gcn_errors.append(gcn_err)

                r0_coords.append(r0_xy)
                fusion_coords.append(fusion_xy)
                gcn_coords.append(gcn_xy)
                true_coords.append(gt)

    r0_coords = np.array(r0_coords)
    fusion_coords = np.array(fusion_coords)
    gcn_coords = np.array(gcn_coords)
    true_coords = np.array(true_coords)

    # 4. Compute Metrics
    # Detection classification metrics
    y_true = np.array(actual_detected_flags, dtype=int)
    y_pred = np.array(pred_detected_flags, dtype=int)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    acc = (tp + tn) / max(1, len(y_true))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-6, prec + rec)

    # Localization error metrics
    def calc_metrics(est_coords, gt_coords):
        diff = est_coords - gt_coords  # (N, 2)
        mae = float(np.mean(np.abs(diff)))
        rmse = float(np.sqrt(np.mean(diff**2)))
        euclidean = float(np.mean(np.linalg.norm(diff, axis=1)))
        return mae, rmse, euclidean

    r0_mae, r0_rmse, r0_euc = calc_metrics(r0_coords, true_coords)
    fus_mae, fus_rmse, fus_euc = calc_metrics(fusion_coords, true_coords)
    gcn_mae, gcn_rmse, gcn_euc = calc_metrics(gcn_coords, true_coords)

    # 5. Output ASCII Table
    print("\nUNSEEN TRAJECTORY BENCHMARK RESULTS:")
    print("-" * 72)
    print(f"{'Method':<25} {'Coord MAE (m)':<15} {'Coord RMSE (m)':<16} {'Euclidean Err (m)':<16}")
    print("-" * 72)
    print(f"{'Single Radar 0':<25} {r0_mae:<15.4f} {r0_rmse:<16.4f} {r0_euc:<16.4f}")
    print(f"{'Confidence Fusion':<25} {fus_mae:<15.4f} {fus_rmse:<16.4f} {fus_euc:<16.4f}")
    print(f"{'Residual GCN (Ours)':<25} {gcn_mae:<15.4f} {gcn_rmse:<16.4f} {gcn_euc:<16.4f}")
    print("-" * 72)

    improvement_over_r0 = (1.0 - gcn_euc / r0_euc) * 100.0
    improvement_over_fus = (1.0 - gcn_euc / fus_euc) * 100.0
    print(f"Residual GCN vs Single Radar 0:       {improvement_over_r0:+.1f}% error reduction")
    print(f"Residual GCN vs Confidence Fusion:    {improvement_over_fus:+.1f}% error reduction")

    print("\nTARGET DETECTION CLASSIFICATION:")
    print("-" * 72)
    print(f"Accuracy:  {acc * 100:.2f}%")
    print(f"Precision: {prec * 100:.2f}%")
    print(f"Recall:    {rec * 100:.2f}%")
    print(f"F1 Score:  {f1 * 100:.2f}%")
    print(f"Confusion Matrix: TP={tp}, FP={fp}, TN={tn}, FN={fn}")
    print("-" * 72)

    # 6. Save JSON report for scientific reproducibility
    report = {
        "trajectory_type": "Lissajous S-curve figure-8",
        "num_frames": NUM_FRAMES,
        "seed": 999,
        "detection_metrics": {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn}
        },
        "localization_comparison": [
            {
                "Method": "Single Radar 0",
                "Coordinate MAE": r0_mae,
                "Coordinate RMSE": r0_rmse,
                "Mean Euclidean Error": r0_euc
            },
            {
                "Method": "Confidence Fusion",
                "Coordinate MAE": fus_mae,
                "Coordinate RMSE": fus_rmse,
                "Mean Euclidean Error": fus_euc
            },
            {
                "Method": "Residual GCN",
                "Coordinate MAE": gcn_mae,
                "Coordinate RMSE": gcn_rmse,
                "Mean Euclidean Error": gcn_euc
            }
        ],
        "relative_error_reduction_vs_single_radar": improvement_over_r0,
        "relative_error_reduction_vs_fusion": improvement_over_fus,
        "note": "Evaluation on novel unseen dynamic trajectory; model weights and original test metrics were unchanged."
    }

    with open(OUTPUT_METRICS_PATH, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nUnseen trajectory evaluation report saved to:\n  {OUTPUT_METRICS_PATH}")
    print("=" * 72)


if __name__ == "__main__":
    run_evaluation()

