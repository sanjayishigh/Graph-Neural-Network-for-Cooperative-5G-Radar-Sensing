"""
Training Pipeline for Cooperative Radar GNN.
Loads radar detection frames, builds graph representations, trains the GNN,
and saves the best model weights to models/best_model.pth.
"""

import os
import argparse
import numpy as np

from graph_builder import RadarGraphBuilder
from gnn_model import get_model, PYTORCH_AVAILABLE

if PYTORCH_AVAILABLE:
    import torch
    import torch.nn as nn
    import torch.optim as optim


def train_epoch(model, graphs, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total_nodes = 0

    for data in graphs:
        if data is None or len(data.x) == 0:
            continue

        data = data.to(device)
        optimizer.zero_grad()

        # Forward pass
        logits, _ = model(data.x, data.edge_index, getattr(data, "edge_attr", None))

        # Binary label: 1 if target (label >= 0), 0 if clutter (label == -1)
        targets = (data.y >= 0).long()

        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        preds = torch.argmax(logits, dim=1)
        correct += (preds == targets).sum().item()
        total_nodes += len(targets)

    avg_loss = total_loss / max(1, len(graphs))
    accuracy = correct / max(1, total_nodes)
    return avg_loss, accuracy


def validate(model, graphs, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total_nodes = 0

    with torch.no_grad():
        for data in graphs:
            if data is None or len(data.x) == 0:
                continue

            data = data.to(device)
            logits, _ = model(data.x, data.edge_index, getattr(data, "edge_attr", None))
            targets = (data.y >= 0).long()

            loss = criterion(logits, targets)
            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            correct += (preds == targets).sum().item()
            total_nodes += len(targets)

    avg_loss = total_loss / max(1, len(graphs))
    accuracy = correct / max(1, total_nodes)
    return avg_loss, accuracy


def main():
    parser = argparse.ArgumentParser(description="Train Cooperative Radar GNN")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--data_path", type=str, default="../dataset/radar_data.npz", help="Path to radar dataset")
    parser.add_argument("--save_path", type=str, default="../models/best_model.pth", help="Path to save best model")
    parser.add_argument("--hidden_dim", type=int, default=64, help="Hidden dimension of GNN layers")
    args = parser.parse_args()

    if not PYTORCH_AVAILABLE:
        print("PyTorch is not installed. Please install requirements: pip install -r requirements.txt")
        return

    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.normpath(os.path.join(base_dir, args.data_path))
    save_path = os.path.normpath(os.path.join(base_dir, args.save_path))
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    if not os.path.exists(data_path):
        print(f"Dataset not found at {data_path}. Generating now...")
        from data_generator import generate_and_save_dataset
        generate_and_save_dataset(data_path)

    print(f"Loading cooperative radar dataset from {data_path}...")
    npz = np.load(data_path, allow_pickle=True)
    frames_data = npz["frames_data"]
    frames_labels = npz["frames_labels"]

    print(f"Building graphs from {len(frames_data)} detection frames...")
    builder = RadarGraphBuilder(distance_threshold=150.0)
    all_graphs = []
    for f_data, f_lbl in zip(frames_data, frames_labels):
        if len(f_data) > 0:
            graph = builder.build_graph_from_detections(f_data, f_lbl)
            if graph is not None:
                all_graphs.append(graph)

    # Train / Val Split (80 / 20)
    split_idx = int(0.8 * len(all_graphs))
    train_graphs = all_graphs[:split_idx]
    val_graphs = all_graphs[split_idx:]
    print(f"Train graphs: {len(train_graphs)}, Validation graphs: {len(val_graphs)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    model = get_model(model_type="gat", in_channels=4, hidden_channels=args.hidden_dim, out_channels=2)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_val_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_epoch(model, train_graphs, optimizer, criterion, device)
        val_loss, val_acc = validate(model, val_graphs, criterion, device)

        print(
            f"Epoch [{epoch:02d}/{args.epochs:02d}] "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}%"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "val_loss": val_loss,
            }, save_path)
            print(f"  --> Saved new best checkpoint to {save_path}")

    print("Training finished successfully.")


if __name__ == "__main__":
    main()

