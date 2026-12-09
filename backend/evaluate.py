"""
Evaluation script for Cooperative Radar GNN.
Evaluates model performance on radar test datasets.
Computes Detection Probability (Pd), False Alarm Rate (Pfa), Precision, Recall, and F1-score.
"""

import os
import argparse
import numpy as np

from graph_builder import RadarGraphBuilder
from gnn_model import get_model, PYTORCH_AVAILABLE

if PYTORCH_AVAILABLE:
    import torch


def compute_metrics(y_true, y_pred):
    """Compute binary classification metrics for Target (1) vs Clutter (0)."""
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    total = tp + fp + tn + fn
    accuracy = (tp + tn) / max(1, total)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)  # Probability of Detection (Pd)
    f1 = 2 * precision * recall / max(1e-6, (precision + recall))
    p_fa = fp / max(1, fp + tn)    # Probability of False Alarm (Pfa)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall_Pd": recall,
        "f1_score": f1,
        "false_alarm_rate_Pfa": p_fa,
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
    }


def evaluate(model_path: str, data_path: str):
    if not PYTORCH_AVAILABLE:
        print("PyTorch is not installed. Please install requirements first.")
        return

    if not os.path.exists(model_path):
        print(f"Error: Model checkpoint not found at {model_path}")
        return

    print(f"Loading weights from {model_path}...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_model(model_type="gat", in_channels=4, hidden_channels=64, out_channels=2)

    checkpoint = torch.load(model_path, map_location=device)
    if "model_state_dict" in checkpoint and len(checkpoint["model_state_dict"]) > 0:
        model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    if not os.path.exists(data_path):
        print(f"Dataset not found at {data_path}")
        return

    npz = np.load(data_path, allow_pickle=True)
    frames_data = npz["frames_data"]
    frames_labels = npz["frames_labels"]

    # Use last 20% frames for testing
    test_start = int(0.8 * len(frames_data))
    test_frames = frames_data[test_start:]
    test_labels = frames_labels[test_start:]

    builder = RadarGraphBuilder(distance_threshold=150.0)
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for f_data, f_lbl in zip(test_frames, test_labels):
            if len(f_data) == 0:
                continue

            graph = builder.build_graph_from_detections(f_data, f_lbl)
            if graph is None:
                continue

            graph = graph.to(device)
            logits, _ = model(graph.x, graph.edge_index, getattr(graph, "edge_attr", None))

            preds = torch.argmax(logits, dim=1).cpu().numpy()
            targets = (graph.y >= 0).cpu().numpy().astype(int)

            all_preds.extend(preds)
            all_targets.extend(targets)

    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)

    metrics = compute_metrics(y_true, y_pred)

    print("=" * 50)
    print("Cooperative Radar GNN Evaluation Results:")
    print("=" * 50)
    print(f"Total Test Detections Evaluated: {len(y_true)}")
    print(f"Overall Accuracy:                {metrics['accuracy'] * 100:.2f}%")
    print(f"Probability of Detection (Pd):  {metrics['recall_Pd'] * 100:.2f}%")
    print(f"False Alarm Rate (Pfa):          {metrics['false_alarm_rate_Pfa'] * 100:.2f}%")
    print(f"Precision:                       {metrics['precision'] * 100:.2f}%")
    print(f"F1-Score:                        {metrics['f1_score']:.4f}")
    print(f"Confusion Matrix:                {metrics['confusion_matrix']}")
    print("=" * 50)

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Cooperative Radar GNN")
    parser.add_argument("--model_path", type=str, default="../models/best_model.pth")
    parser.add_argument("--data_path", type=str, default="../dataset/radar_data.npz")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    m_path = os.path.normpath(os.path.join(base_dir, args.model_path))
    d_path = os.path.normpath(os.path.join(base_dir, args.data_path))

    evaluate(m_path, d_path)

