import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

N_CLASSES = 3


# =============================================================================
# LOAD EXISTING DATASETS (no image generation)
# =============================================================================
def load_data(data_dir):
    datasets = []
    image_size = None
    data_seed = None
    for name, expected_size in [("train", 1000), ("val", 500), ("test", 500)]:
        filename = data_dir / f"{name}.npz"
        if not filename.is_file():
            raise FileNotFoundError(f"Missing {filename}. Run generate_dataset.py first.")
        with np.load(filename) as data:
            X, y = data["X"], data["y"]
            size, seed = int(data["image_size"]), int(data["seed"])
        if X.shape != (expected_size, 1, size, size) or y.shape != (expected_size,):
            raise ValueError(f"Invalid dataset shape in {filename}: X={X.shape}, y={y.shape}")
        if X.dtype != np.float32 or y.dtype != np.int64 or not np.isin(y, [0, 1, 2]).all():
            raise ValueError(f"Invalid data types or labels in {filename}")
        if image_size is not None and (size != image_size or seed != data_seed):
            raise ValueError("All three dataset files must have the same image size and generation seed.")
        image_size, data_seed = size, seed
        datasets.append(TensorDataset(torch.from_numpy(X), torch.from_numpy(y)))
        print(f"Loaded: {filename} | {X.shape} | class counts = {np.bincount(y)}", flush=True)
    return tuple(datasets), image_size, data_seed


# =============================================================================
# STANDARD CNN: ordinary counterpart of the notebook's C4CNN
# =============================================================================
class CNN(nn.Module):
    def __init__(self, channels, n_classes=3):
        super().__init__()
        kernel_size = 3

        # Instead of LiftingConv2d.
        self.input_layer = nn.Conv2d(1, channels[0], kernel_size, padding=1)

        # Instead of GroupConv2d + MaxPool3d.
        self.hidden_layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels[nc], channels[nc + 1], kernel_size, padding=1),
                nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
            ) for nc in range(len(channels) - 2)
        ])

        self.output_layer = nn.Sequential(
            nn.Conv2d(channels[-2], channels[-1], kernel_size, padding=1),
            nn.MaxPool2d(kernel_size=3, stride=1, padding=0),
            nn.ReLU(),
        )

        # The notebook does not have a classification head yet.
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(channels[-1], n_classes)

    def forward(self, x):
        x = self.input_layer(x)
        for layer in self.hidden_layers:
            x = layer(x)
        x = self.output_layer(x)
        x = self.avg_pool(x)
        x = torch.flatten(x, start_dim=1)
        return self.fc(x)  # logits; CrossEntropyLoss applies log-softmax


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# =============================================================================
# TRAINING AND EVALUATION (also usable for C4CNN later)
# =============================================================================
def make_loaders(datasets, batch_size, seed, device):
    generator = torch.Generator().manual_seed(seed)
    pin = device.type == "cuda"
    return (
        DataLoader(datasets[0], batch_size=batch_size, shuffle=True,
                   generator=generator, pin_memory=pin),
        DataLoader(datasets[1], batch_size=batch_size, shuffle=False, pin_memory=pin),
        DataLoader(datasets[2], batch_size=batch_size, shuffle=False, pin_memory=pin),
    )


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(training):
        for X, y in loader:
            X = X.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad()

            logits = model(X)
            loss = F.cross_entropy(logits, y)

            if training:
                loss.backward()
                optimizer.step()

            loss_sum += loss.item() * y.size(0)
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += y.size(0)

    return loss_sum / total, correct / total


def train_model(model, loaders, device, epochs, lr):
    train_loader, val_loader, test_loader = loaders
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    history = []

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, device)

        history.append([epoch, train_loss, train_acc, val_loss, val_acc])
        # Choose the checkpoint only using validation data.
        if (val_acc > best_val_acc or
                (val_acc == best_val_acc and val_loss < best_val_loss)):
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}

        print(f"Epoch {epoch:3d}/{epochs} | "
              f"Train loss: {train_loss:.5f}, acc: {100*train_acc:6.2f}% | "
              f"Val loss: {val_loss:.5f}, acc: {100*val_acc:6.2f}%", flush=True)

    # Test the best validation checkpoint, not necessarily the last epoch.
    model.load_state_dict(best_state)
    test_loss, test_acc = run_epoch(model, test_loader, device)
    return history, best_epoch, best_val_acc, test_loss, test_acc


def save_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


# =============================================================================
# MAIN: train several CNN widths on the same dataset
# =============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--widths", type=int, nargs="+", default=[2, 4, 8, 16, 32])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "hydrogen_dataset")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "hydrogen_results")
    args = parser.parse_args()

    if min(args.widths) < 1 or args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error("Require positive widths, epochs, batch-size and lr.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    datasets, image_size, data_seed = load_data(args.data_dir)

    run_dir = args.output_dir / (f"CNN_S{image_size}_dataSeed{data_seed}_seed{args.seed}_"
                                 f"ep{args.epochs}_bs{args.batch_size}_lr{args.lr:g}")
    run_dir.mkdir(exist_ok=True)
    results = []
    for width in args.widths:
        # Keep all five convolutional layers; scale their widths together.
        channels = [width * 2**i for i in range(5)]
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed)

        model = CNN(channels, n_classes=N_CLASSES).to(device)
        n_params = count_parameters(model)
        loaders = make_loaders(datasets, args.batch_size, args.seed, device)
        print(f"\nCNN channels={channels}, trainable parameters={n_params}", flush=True)

        history, best_epoch, val_acc, test_loss, test_acc = train_model(
            model, loaders, device, args.epochs, args.lr)

        save_csv(run_dir / f"history_width_{width}.csv",
                 ["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy"], history)
        torch.save(model.state_dict(), run_dir / f"model_width_{width}.pt")

        results.append(["CNN", width, "-".join(map(str, channels)), n_params,
                        best_epoch, val_acc, test_loss, test_acc])
        # Save after each model, so completed results survive interruption.
        save_csv(run_dir / "results_CNN.csv",
                 ["architecture", "width", "channels", "trainable_parameters",
                  "best_epoch", "best_val_accuracy", "test_loss", "test_accuracy"], results)
        print(f"Best epoch: {best_epoch} | Test accuracy: {100*test_acc:.2f}%", flush=True)

    print(f"\nResults saved in: {run_dir}", flush=True)


if __name__ == "__main__":
    main()
