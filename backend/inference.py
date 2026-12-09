"""
Inference Engine for Cooperative Radar GNN.
Accepts raw multi-static radar detections, runs GNN forward pass,
filters clutter, and outputs fused target predictions with confidence scores.
"""

import os
from typing import List, Dict, Any
import numpy as np

from graph_builder import RadarGraphBuilder
from gnn_model import get_model, PYTORCH_AVAILABLE

if PYTORCH_AVAILABLE:
    import torch
    import torch.nn.functional as F


class RadarGNNInference:
    def __init__(self, model_path: str = None, distance_threshold: float = 150.0):
        self.device = torch.device("cuda" if (PYTORCH_AVAILABLE and torch.cuda.is_available()) else "cpu")
        self.builder = RadarGraphBuilder(distance_threshold=distance_threshold)
        self.model = None

        if model_path is None:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            model_path = os.path.normpath(os.path.join(base_dir, "..", "models", "best_model.pth"))

        self.load_model(model_path)

    def load_model(self, model_path: str):
        if not PYTORCH_AVAILABLE:
            print("PyTorch is unavailable. Operating in mock inference mode.")
            return

        self.model = get_model(model_type="gat", in_channels=4, hidden_channels=64, out_channels=2)
        if os.path.exists(model_path):
            try:
                ckpt = torch.load(model_path, map_location=self.device)
                if isinstance(ckpt, dict) and "model_state_dict" in ckpt and len(ckpt["model_state_dict"]) > 0:
                    self.model.load_state_dict(ckpt["model_state_dict"])
                    print(f"Loaded trained GNN weights from {model_path}")
            except Exception as e:
                print(f"Warning: Could not load checkpoint weights ({e}). Initialized with random weights.")
        self.model.to(self.device)
        self.model.eval()

    def predict(self, detections: np.ndarray) -> Dict[str, Any]:
        """
        Run inference on detection points.
        detections: array of shape (N, 7) -> [x, y, doppler_v, snr, radar_id, range, azimuth]

        Returns:
            Dictionary containing:
            - num_detections
            - target_indices: list of detection indices classified as real targets
            - clutter_indices: list of detection indices classified as clutter
            - predictions: list of formatted prediction records with confidence
        """
        if len(detections) == 0:
            return {"num_detections": 0, "targets": [], "clutter": [], "predictions": []}

        graph = self.builder.build_graph_from_detections(detections)

        if PYTORCH_AVAILABLE and self.model is not None and graph is not None:
            graph = graph.to(self.device)
            with torch.no_grad():
                logits, embeddings = self.model(
                    graph.x, graph.edge_index, getattr(graph, "edge_attr", None)
                )
                probs = F.softmax(logits, dim=1).cpu().numpy()
                classes = np.argmax(probs, axis=1)
        else:
            # Fallback heuristic: SNR > 8.0 classified as target
            snrs = detections[:, 3]
            classes = (snrs > 8.0).astype(int)
            probs = np.stack([1.0 - (snrs / 20.0).clip(0, 1), (snrs / 20.0).clip(0, 1)], axis=1)

        target_indices = np.where(classes == 1)[0].tolist()
        clutter_indices = np.where(classes == 0)[0].tolist()

        predictions = []
        for i, det in enumerate(detections):
            predictions.append({
                "detection_id": i,
                "x": float(det[0]),
                "y": float(det[1]),
                "doppler_velocity": float(det[2]),
                "snr": float(det[3]),
                "radar_id": int(det[4]),
                "is_target": bool(classes[i] == 1),
                "confidence": float(probs[i, 1]),
            })

        return {
            "num_detections": len(detections),
            "target_count": len(target_indices),
            "clutter_count": len(clutter_indices),
            "target_indices": target_indices,
            "clutter_indices": clutter_indices,
            "predictions": predictions,
        }


if __name__ == "__main__":
    engine = RadarGNNInference()
    dummy_dets = np.array([
        [240.0, 310.0, 14.2, 18.5, 0, 392.0, 0.9],
        [245.0, 315.0, 13.8, 16.2, 1, 310.0, 0.8],
        [800.0, 120.0, -1.2, 4.2, 2, 750.0, -0.4],  # Clutter-like
    ], dtype=np.float32)

    res = engine.predict(dummy_dets)
    print("Inference completed:")
    print(f"Total Detections: {res['num_detections']}, Targets: {res['target_count']}, Clutter: {res['clutter_count']}")
    for p in res["predictions"]:
        print(f"  Det {p['detection_id']}: {'Target' if p['is_target'] else 'Clutter'} (Conf: {p['confidence']:.2f}) at ({p['x']:.1f}, {p['y']:.1f})")

