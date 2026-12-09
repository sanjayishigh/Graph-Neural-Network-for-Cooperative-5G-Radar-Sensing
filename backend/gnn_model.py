"""
GNN Model Architecture for Cooperative Radar Networks.
Provides Graph Attention / Convolutional Neural Networks designed for:
1. Target Detection / Clutter Filtering (Node Classification)
2. Cooperative Track Association (Edge Prediction / Clustering)
"""

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.nn import GATConv, GCNConv, global_mean_pool
    PYTORCH_AVAILABLE = True
except ImportError:
    PYTORCH_AVAILABLE = False


if PYTORCH_AVAILABLE:
    class CooperativeRadarGNN(nn.Module):
        """
        Graph Attention Network with Edge Feature integration for
        cooperative radar detection classification and state estimation.
        """
        def __init__(
            self,
            in_channels: int = 4,      # [x, y, doppler_v, snr]
            hidden_channels: int = 64,
            out_channels: int = 2,     # [clutter, target] or number of target classes
            edge_dim: int = 5,         # [dx, dy, distance, delta_v, is_cross]
            heads: int = 4,
            dropout: float = 0.2,
        ):
            super().__init__()
            self.dropout = dropout

            # Input projection
            self.node_encoder = nn.Linear(in_channels, hidden_channels)

            # GAT layers with edge conditioning
            self.conv1 = GATConv(
                hidden_channels,
                hidden_channels // heads,
                heads=heads,
                edge_dim=edge_dim,
                dropout=dropout,
            )
            self.conv2 = GATConv(
                hidden_channels,
                hidden_channels // heads,
                heads=heads,
                edge_dim=edge_dim,
                dropout=dropout,
            )

            # Node-level prediction head (Target vs Clutter)
            self.classifier = nn.Sequential(
                nn.Linear(hidden_channels, hidden_channels // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_channels // 2, out_channels),
            )

            # Edge-level association head (Link prediction: same target)
            self.edge_classifier = nn.Sequential(
                nn.Linear(hidden_channels * 2 + edge_dim, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
            )

        def forward(self, x, edge_index, edge_attr=None):
            # Initial node embedding
            h = F.relu(self.node_encoder(x))
            h = F.dropout(h, p=self.dropout, training=self.training)

            # Message passing layer 1
            h = F.relu(self.conv1(h, edge_index, edge_attr=edge_attr))
            h = F.dropout(h, p=self.dropout, training=self.training)

            # Message passing layer 2
            h = self.conv2(h, edge_index, edge_attr=edge_attr)

            # Node classification logits
            out = self.classifier(h)
            return out, h

        def predict_associations(self, h, edge_index, edge_attr):
            """Predict probability that two connected nodes belong to the same target."""
            src, dst = edge_index[0], edge_index[1]
            edge_features = torch.cat([h[src], h[dst], edge_attr], dim=-1)
            scores = torch.sigmoid(self.edge_classifier(edge_features)).squeeze(-1)
            return scores


    class LightweightRadarGNN(nn.Module):
        """
        Pure PyTorch GNN without external torch_geometric dependencies
        (useful for quick prototyping and low-dependency deployment).
        """
        def __init__(self, in_features: int = 4, hidden_dim: int = 64, num_classes: int = 2):
            super().__init__()
            self.fc_in = nn.Linear(in_features, hidden_dim)
            self.fc_msg = nn.Linear(hidden_dim * 2, hidden_dim)
            self.fc_update = nn.Linear(hidden_dim * 2, hidden_dim)
            self.classifier = nn.Linear(hidden_dim, num_classes)

        def forward(self, x, edge_index):
            # x: (N, in_features), edge_index: (2, E)
            h = F.relu(self.fc_in(x))
            src, dst = edge_index[0], edge_index[1]

            # Message passing
            msg = F.relu(self.fc_msg(torch.cat([h[src], h[dst]], dim=-1)))
            agg = torch.zeros_like(h)
            agg.index_add_(0, dst, msg)

            # Node update
            h_new = F.relu(self.fc_update(torch.cat([h, agg], dim=-1)))
            out = self.classifier(h_new)
            return out, h_new

else:
    # Minimal mock for when PyTorch is not yet installed in current shell
    class CooperativeRadarGNN:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, *args, **kwargs):
            raise NotImplementedError("PyTorch is required to run CooperativeRadarGNN.")


def get_model(model_type: str = "gat", in_channels: int = 4, hidden_channels: int = 64, out_channels: int = 2):
    """Factory helper to instantiate cooperative radar GNN."""
    if not PYTORCH_AVAILABLE:
        return CooperativeRadarGNN()

    if model_type == "gat":
        return CooperativeRadarGNN(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
        )
    return LightweightRadarGNN(
        in_features=in_channels,
        hidden_dim=hidden_channels,
        num_classes=out_channels,
    )

