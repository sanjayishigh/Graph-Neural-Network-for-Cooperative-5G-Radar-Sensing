"""
Graph Builder for Cooperative Radar Networks.
Converts raw radar detection points from multiple cooperative radar nodes
into PyTorch Geometric Graph Data objects (nodes, edges, node features, edge features).
"""

import numpy as np

try:
    import torch
    from torch_geometric.data import Data
except ImportError:
    torch = None
    Data = None


class RadarGraphBuilder:
    def __init__(
        self,
        distance_threshold: float = 120.0,
        max_neighbors: int = 8,
        cross_radar_only: bool = False,
    ):
        """
        Args:
            distance_threshold: Maximum spatial distance (meters) to connect two detections with an edge.
            max_neighbors: Maximum number of incoming/outgoing edges per node (k-NN style cap).
            cross_radar_only: If True, only connect detections coming from distinct radar stations.
        """
        self.distance_threshold = distance_threshold
        self.max_neighbors = max_neighbors
        self.cross_radar_only = cross_radar_only

    def build_graph_from_detections(self, detections: np.ndarray, labels: np.ndarray = None):
        """
        Convert detection matrix to graph edge_index, node features, edge features, and labels.
        detections: shape (N, 7) -> [x, y, doppler_v, snr, radar_id, range, azimuth]
        labels: optional ground-truth target ID per detection (-1 for clutter)

        Returns:
            PyTorch Geometric Data object or dictionary of graph tensors.
        """
        num_nodes = len(detections)
        if num_nodes == 0:
            return None

        # Node features: normalize coords, velocity, snr
        node_features = detections[:, :4].astype(np.float32)  # [x, y, doppler_v, snr]
        radar_ids = detections[:, 4].astype(np.int64)

        # Pairwise distance matrix
        pos = detections[:, :2]  # x, y
        diff = pos[:, np.newaxis, :] - pos[np.newaxis, :, :]  # (N, N, 2)
        dist = np.linalg.norm(diff, axis=-1)  # (N, N)

        src_nodes = []
        dst_nodes = []
        edge_feats = []

        for i in range(num_nodes):
            # Candidates within distance threshold (excluding self loop for now)
            candidates = np.where((dist[i] > 0) & (dist[i] <= self.distance_threshold))[0]

            if self.cross_radar_only:
                candidates = [c for c in candidates if radar_ids[c] != radar_ids[i]]

            # Sort by distance and keep up to max_neighbors
            if len(candidates) > self.max_neighbors:
                sorted_idx = np.argsort(dist[i, candidates])[: self.max_neighbors]
                candidates = [candidates[k] for k in sorted_idx]

            for j in candidates:
                src_nodes.append(i)
                dst_nodes.append(j)

                # Edge features: [dx, dy, distance, delta_doppler, is_cross_radar]
                dx = diff[i, j, 0]
                dy = diff[i, j, 1]
                d_ij = dist[i, j]
                delta_v = abs(detections[i, 2] - detections[j, 2])
                is_cross = 1.0 if radar_ids[i] != radar_ids[j] else 0.0

                edge_feats.append([dx, dy, d_ij, delta_v, is_cross])

        if len(src_nodes) == 0:
            # Self-loops if no neighbors found
            src_nodes = list(range(num_nodes))
            dst_nodes = list(range(num_nodes))
            edge_feats = [[0.0, 0.0, 0.0, 0.0, 0.0] for _ in range(num_nodes)]

        edge_index = np.array([src_nodes, dst_nodes], dtype=np.int64)
        edge_attr = np.array(edge_feats, dtype=np.float32)

        # PyTorch Geometric Data format if PyTorch is available
        if torch is not None and Data is not None:
            x_tensor = torch.tensor(node_features, dtype=torch.float)
            edge_index_tensor = torch.tensor(edge_index, dtype=torch.long)
            edge_attr_tensor = torch.tensor(edge_attr, dtype=torch.float)
            y_tensor = (
                torch.tensor(labels, dtype=torch.long)
                if labels is not None
                else None
            )

            graph_data = Data(
                x=x_tensor,
                edge_index=edge_index_tensor,
                edge_attr=edge_attr_tensor,
                y=y_tensor,
                pos=torch.tensor(pos, dtype=torch.float),
            )
            return graph_data

        # Fallback dictionary if PyTorch/PyG is not yet installed
        return {
            "x": node_features,
            "edge_index": edge_index,
            "edge_attr": edge_attr,
            "y": labels,
            "pos": pos,
        }


if __name__ == "__main__":
    # Smoke test with synthetic random data
    builder = RadarGraphBuilder(distance_threshold=150.0)
    dummy_detections = np.array([
        [100.0, 100.0, 12.0, 15.0, 0, 100.0, 0.5],
        [110.0, 105.0, 11.5, 14.2, 1, 105.0, 0.6],
        [450.0, 480.0, -5.0, 8.0, 2, 450.0, -1.2],
    ], dtype=np.float32)
    dummy_labels = np.array([0, 0, -1])

    graph = builder.build_graph_from_detections(dummy_detections, dummy_labels)
    print("Graph successfully constructed:")
    if isinstance(graph, dict):
        print(f"Nodes: {graph['x'].shape[0]}, Edges: {graph['edge_index'].shape[1]}")
    else:
        print(graph)

