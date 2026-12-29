import os
import csv
import json
import time
import copy
import random
import math

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


# ============================================================
# Configuration
# ============================================================

SEED = 42
RESULTS_DIR = "deeponet_results"

M = 50 #ilość próbek funkcji źródłowych do branch network
Q_TRAIN = 100 #liczba x-ów do trunk network
K_TRAIN = 5 #k do modów sinusoidalnych f źródła

N_TRAIN = 2000
N_VALID = 300
N_TEST = 100

# Notebook baseline - taki sam jak w oryginalnym notebooku
BASELINE_EPOCHS = 50
BASELINE_BATCH = 32
BASELINE_LR = 1e-3

# One improved supervised configuration
SUP_EPOCHS = 500
SUP_BATCH = 64
SUP_LR = 1e-3

# Physics-informed training
PHYS_EPOCHS = 500
PHYS_BATCH = 32
PHYS_LR = 1e-3
N_COLLOCATION = 100 #ilość punktów w których sprawdzamy rów różniczkowe
BC_WEIGHT = 10.0 #waga losu warunków brzegowych

# Checkpoint: choose the best validation result from the last
# CHECKPOINT_WINDOW epochs.
CHECKPOINT_WINDOW = 100

PRED_BATCH = 32 #wielkość batcha przy ewaluacji
X_EVAL = torch.linspace(0.0, 1.0, 201) #siatka x do ewaluacji i wykresów

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def synchronize():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


set_seed(SEED)
os.makedirs(RESULTS_DIR, exist_ok=True)

print(f"Device: {DEVICE}")


# ============================================================
# Poisson problem
#
#       -u''(x) = f(x)
#       u(0) = u(1) = 0
#
# f(x) = sum_k a_k sin(k*pi*x)
# u(x) = sum_k a_k/(k*pi)^2 sin(k*pi*x)
# ============================================================

SENSOR_X = torch.linspace(0.0, 1.0, M)


def evaluate_source(a, x):
    """
    a:
        [B, K] Fourier coefficients

    x:
        [N] or [B, Q, 1]

    returns:
        [B, N] or [B, Q]
    """
    k = torch.arange(
        1,
        a.shape[-1] + 1,
        device=a.device,
        dtype=a.dtype,
    )

    if x.ndim == 1:
        return a @ torch.sin(math.pi * x[:, None] * k).T

    return (
        a[:, None, :]
        * torch.sin(math.pi * x * k)
    ).sum(dim=-1)


def exact_solution(a, x):
    k = torch.arange(
        1,
        a.shape[-1] + 1,
        device=a.device,
        dtype=a.dtype,
    )

    return evaluate_source(
        a / (math.pi * k) ** 2,
        x,
    )


def make_dataset(a, x):
    f_sensors = evaluate_source(a, SENSOR_X)

    x_batch = (
        x[None, :, None]
        .expand(len(a), -1, -1)
        .contiguous()
    )

    u = exact_solution(a, x)

    return f_sensors, x_batch, u


# ============================================================
# DeepONet architecture
#
# Architecture copied from the notebook:
# branch: input 50, width 128, depth 3, output 64
# trunk:  input 1,  width 128, depth 3, output 64
# ============================================================

class MLP(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        width=128,
        depth=3,
    ):
        super().__init__()

        layers = [
            nn.Linear(input_dim, width),
            nn.Tanh(),
        ]

        for _ in range(depth - 1):
            layers += [
                nn.Linear(width, width),
                nn.Tanh(),
            ]

        layers.append(nn.Linear(width, output_dim))

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class DeepONet(nn.Module):
    def __init__(self, n_sensors, latent_dim=64):
        super().__init__()

        self.branch = MLP(
            input_dim=n_sensors,
            output_dim=latent_dim,
            width=128,
            depth=3,
        )

        self.trunk = MLP(
            input_dim=1,
            output_dim=latent_dim,
            width=128,
            depth=3,
        )

        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, f_sensors, x):
        """
        f_sensors: [B, M]
        x:         [B, Q, 1]
        output:    [B, Q]
        """
        branch_features = self.branch(f_sensors)
        trunk_features = self.trunk(x)

        u = torch.einsum(
            "bp,bqp->bq",
            branch_features,
            trunk_features,
        )

        return u + self.bias


# ============================================================
# Data
# ============================================================

# Separate generators make the datasets reproducible.
g_train = torch.Generator().manual_seed(SEED + 1)
g_valid = torch.Generator().manual_seed(SEED + 2)
g_test = torch.Generator().manual_seed(234)

a_train = torch.randn(N_TRAIN, K_TRAIN, generator=g_train)
a_valid = torch.randn(N_VALID, K_TRAIN, generator=g_valid)
a_test = torch.randn(N_TEST, K_TRAIN, generator=g_test)

train_dataset = TensorDataset(
    *make_dataset(a_train, X_EVAL)
)

valid_dataset = TensorDataset(
    *make_dataset(a_valid, X_EVAL)
)

baseline_loader = DataLoader(
    train_dataset,
    batch_size=BASELINE_BATCH,
    shuffle=True,
)

supervised_loader = DataLoader(
    train_dataset,
    batch_size=SUP_BATCH,
    shuffle=True,
)

physics_loader = DataLoader(
    TensorDataset(a_train),
    batch_size=PHYS_BATCH,
    shuffle=True,
)

# All models start from exactly the same weights.
initial_model = DeepONet(M, 64).to(DEVICE)
INITIAL_STATE = copy.deepcopy(initial_model.state_dict())
del initial_model


# ============================================================
# Checkpoint
# ============================================================

class BestCheckpoint:
    """
    Keeps checkpoints from the most recent window of epochs.
    At the end, restores the one with the smallest validation loss.
    """

    def __init__(self, window=100):
        self.window = window
        self.candidates = []
        self.best_epoch = None
        self.best_loss = float("inf")

    def update(self, model, epoch, val_loss):
        state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }

        self.candidates.append(
            (float(val_loss), int(epoch), state)
        )

        if len(self.candidates) > self.window:
            self.candidates.pop(0)

    def restore(self, model):
        if not self.candidates:
            raise RuntimeError("No checkpoint was saved.")

        best = min(self.candidates, key=lambda item: item[0])

        self.best_loss = best[0]
        self.best_epoch = best[1]

        model.load_state_dict(best[2])


# ============================================================
# Prediction and evaluation
# ============================================================

@torch.no_grad()
def predict(model, a, x=X_EVAL):
    model.eval()

    f_sensors = evaluate_source(a, SENSOR_X)

    x_batch = (
        x[None, :, None]
        .expand(len(a), -1, -1)
        .contiguous()
    )

    predictions = []

    for start in range(0, len(a), PRED_BATCH):
        stop = start + PRED_BATCH

        f = f_sensors[start:stop].to(DEVICE)
        z = x_batch[start:stop].to(DEVICE)

        predictions.append(model(f, z).cpu())

    return torch.cat(predictions, dim=0)


@torch.no_grad()
def evaluate(model, a):
    pred = predict(model, a, X_EVAL)
    exact = exact_solution(a, X_EVAL)

    mse_per_function = (pred - exact).square().mean(dim=1)

    relative_l2 = (
        (pred - exact).norm(dim=1)
        / exact.norm(dim=1).clamp_min(1e-12)
    )

    return {
        "mse_mean": float(mse_per_function.mean()),
        "mse_median": float(mse_per_function.median()),
        "relative_l2_mean": float(relative_l2.mean()),
        "relative_l2_median": float(relative_l2.median()),
        "relative_l2_90": float(relative_l2.quantile(0.9)),
    }


# ============================================================
# Supervised training
# ============================================================

def train_supervised(
    name,
    epochs,
    batch_size,
    learning_rate,
):
    print(f"\n========== {name} ==========")

    loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
    )

    model = DeepONet(M, 64).to(DEVICE)
    model.load_state_dict(INITIAL_STATE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=20,
        min_lr=1e-5,
    )

    checkpoint = BestCheckpoint(CHECKPOINT_WINDOW)

    history = {
        "train": [],
        "validation": [],
        "learning_rate": [],
    }

    synchronize()
    start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        train_sum = 0.0

        for f, x, u in loader:
            f = f.to(DEVICE)
            x = x.to(DEVICE)
            u = u.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            prediction = model(f, x)
            loss = (prediction - u).square().mean()

            loss.backward()
            optimizer.step()

            train_sum += loss.item() * len(f)

        train_loss = train_sum / len(train_dataset)

        val_metrics = evaluate(model, a_valid)
        val_loss = val_metrics["mse_mean"]

        scheduler.step(val_loss)

        history["train"].append(train_loss)
        history["validation"].append(val_loss)
        history["learning_rate"].append(
            optimizer.param_groups[0]["lr"]
        )

        checkpoint.update(model, epoch, val_loss)

        if epoch == 1 or epoch % 25 == 0:
            print(
                f"Epoch {epoch:4d}/{epochs} | "
                f"train MSE = {train_loss:.4e} | "
                f"val MSE = {val_loss:.4e} | "
                f"lr = {optimizer.param_groups[0]['lr']:.2e}"
            )

    synchronize()
    elapsed = time.perf_counter() - start

    checkpoint.restore(model)

    print(
        f"Best checkpoint: epoch {checkpoint.best_epoch}, "
        f"validation MSE = {checkpoint.best_loss:.4e}"
    )
    print(f"Training time: {elapsed:.2f} s")

    return model, history, elapsed, checkpoint.best_epoch


# ============================================================
# Physics-informed training
# ============================================================

def physics_batch(a):
    """
    Source values at sensors and random interior collocation points.
    The source is not differentiated with respect to x.
    """
    a = a.to(DEVICE)

    x = torch.rand(
        len(a),
        N_COLLOCATION,
        1,
        device=DEVICE,
    )

    f_sensors = evaluate_source(
        a,
        SENSOR_X.to(DEVICE),
    )

    f_collocation = evaluate_source(a, x).detach()

    return f_sensors, x, f_collocation


def physics_loss(model, f_sensors, x, f_collocation):
    """
    Residual:
        r(x) = -u_xx(x) - f(x)

    Derivatives are taken with respect to x only.
    """
    x = x.detach().clone().requires_grad_(True)

    u = model(f_sensors, x)

    du_dx = torch.autograd.grad(
        outputs=u,
        inputs=x,
        grad_outputs=torch.ones_like(u),
        create_graph=True,
    )[0]

    d2u_dx2 = torch.autograd.grad(
        outputs=du_dx,
        inputs=x,
        grad_outputs=torch.ones_like(du_dx),
        create_graph=True,
    )[0]

    residual = -d2u_dx2.squeeze(-1) - f_collocation

    return residual.square().mean()


def boundary_loss(model, f_sensors):
    batch_size = len(f_sensors)

    x0 = torch.zeros(
        batch_size, 1, 1,
        device=DEVICE,
    )

    x1 = torch.ones(
        batch_size, 1, 1,
        device=DEVICE,
    )

    u0 = model(f_sensors, x0)
    u1 = model(f_sensors, x1)

    return u0.square().mean() + u1.square().mean()


@torch.no_grad()
def validation_mse(model):
    """
    Exact solutions are used only for validation/checkpoint selection.
    They are NOT used in the physics-informed training loss.
    """
    return evaluate(model, a_valid)["mse_mean"]


def train_physics():
    print("\n========== Physics-informed DeepONet ==========")

    model = DeepONet(M, 64).to(DEVICE)
    model.load_state_dict(INITIAL_STATE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=PHYS_LR,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=20,
        min_lr=1e-5,
    )

    checkpoint = BestCheckpoint(CHECKPOINT_WINDOW)

    history = {
        "total": [],
        "residual": [],
        "boundary": [],
        "validation": [],
        "learning_rate": [],
    }

    synchronize()
    start = time.perf_counter()

    for epoch in range(1, PHYS_EPOCHS + 1):
        model.train()

        total_sum = 0.0
        residual_sum = 0.0
        boundary_sum = 0.0
        n_seen = 0

        for (a_batch,) in physics_loader:
            f_sensors, x, f_collocation = physics_batch(a_batch)

            optimizer.zero_grad(set_to_none=True)

            loss_residual = physics_loss(
                model,
                f_sensors,
                x,
                f_collocation,
            )

            loss_boundary = boundary_loss(
                model,
                f_sensors,
            )

            loss = (
                loss_residual
                + BC_WEIGHT * loss_boundary
            )

            loss.backward()
            optimizer.step()

            batch_size = len(a_batch)

            total_sum += loss.item() * batch_size
            residual_sum += loss_residual.item() * batch_size
            boundary_sum += loss_boundary.item() * batch_size
            n_seen += batch_size

        train_total = total_sum / n_seen
        train_residual = residual_sum / n_seen
        train_boundary = boundary_sum / n_seen

        val_loss = validation_mse(model)

        scheduler.step(val_loss)

        history["total"].append(train_total)
        history["residual"].append(train_residual)
        history["boundary"].append(train_boundary)
        history["validation"].append(val_loss)
        history["learning_rate"].append(
            optimizer.param_groups[0]["lr"]
        )

        checkpoint.update(model, epoch, val_loss)

        if epoch == 1 or epoch % 25 == 0:
            print(
                f"Epoch {epoch:4d}/{PHYS_EPOCHS} | "
                f"total = {train_total:.4e} | "
                f"residual = {train_residual:.4e} | "
                f"boundary = {train_boundary:.4e} | "
                f"val MSE = {val_loss:.4e}"
            )

    synchronize()
    elapsed = time.perf_counter() - start

    checkpoint.restore(model)

    print(
        f"Best checkpoint: epoch {checkpoint.best_epoch}, "
        f"validation MSE = {checkpoint.best_loss:.4e}"
    )
    print(f"Training time: {elapsed:.2f} s")

    return model, history, elapsed, checkpoint.best_epoch


# ============================================================
# Generalization tests
# ============================================================

def make_generalization_sets():
    """
    Training distribution:
        5 Fourier modes, a_k ~ N(0,1)

    Tests:
        1. Same distribution (in-distribution).
        2. Higher frequencies 6-10.
        3. Higher frequencies 11-20.
        4. Larger amplitudes.
        5. Uniform instead of Gaussian coefficients.
    """
    sets = {}

    g = torch.Generator().manual_seed(1001)
    sets["in_distribution"] = torch.randn(
        N_TEST, 5, generator=g
    )

    g = torch.Generator().manual_seed(1002)
    a = torch.zeros(N_TEST, 10)
    a[:, 5:10] = torch.randn(N_TEST, 5, generator=g)
    sets["high_frequency_6_10"] = a

    g = torch.Generator().manual_seed(1003)
    a = torch.zeros(N_TEST, 20)
    a[:, 10:20] = torch.randn(N_TEST, 10, generator=g)
    sets["high_frequency_11_20"] = a

    g = torch.Generator().manual_seed(1004)
    sets["large_amplitudes"] = (
        3.0 * torch.randn(N_TEST, 5, generator=g)
    )

    g = torch.Generator().manual_seed(1005)
    sets["uniform_coefficients"] = (
        2.0 * torch.rand(N_TEST, 5, generator=g) - 1.0
    )

    return sets


# ============================================================
# Save results
# ============================================================

def save_json(filename, data):
    path = os.path.join(RESULTS_DIR, filename)

    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)


def save_metrics_csv(filename, metrics):
    path = os.path.join(RESULTS_DIR, filename)

    fields = [
        "model",
        "mse_mean",
        "mse_median",
        "relative_l2_mean",
        "relative_l2_median",
        "relative_l2_90",
        "training_time",
        "best_epoch",
    ]

    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        for row in metrics:
            writer.writerow(row)


def main():
    # --------------------------------------------------------
    # 1. Baseline: notebook configuration
    # --------------------------------------------------------

    baseline_model, baseline_history, baseline_time, baseline_epoch = (
        train_supervised(
            name="Baseline (notebook configuration)",
            epochs=BASELINE_EPOCHS,
            batch_size=BASELINE_BATCH,
            learning_rate=BASELINE_LR,
        )
    )

    # --------------------------------------------------------
    # 2. Improved supervised model
    # --------------------------------------------------------

    supervised_model, supervised_history, supervised_time, supervised_epoch = (
        train_supervised(
            name="Improved supervised",
            epochs=SUP_EPOCHS,
            batch_size=SUP_BATCH,
            learning_rate=SUP_LR,
        )
    )

    # --------------------------------------------------------
    # 3. Physics-informed model
    # --------------------------------------------------------

    physics_model, physics_history, physics_time, physics_epoch = (
        train_physics()
    )

    # --------------------------------------------------------
    # Baseline test metrics
    # --------------------------------------------------------

    baseline_metrics = evaluate(baseline_model, a_test)
    supervised_metrics = evaluate(supervised_model, a_test)
    physics_metrics = evaluate(physics_model, a_test)

    metrics_rows = [
        {
            "model": "baseline",
            **baseline_metrics,
            "training_time": baseline_time,
            "best_epoch": baseline_epoch,
        },
        {
            "model": "supervised",
            **supervised_metrics,
            "training_time": supervised_time,
            "best_epoch": supervised_epoch,
        },
        {
            "model": "physics_informed",
            **physics_metrics,
            "training_time": physics_time,
            "best_epoch": physics_epoch,
        },
    ]

    save_json("baseline_metrics.json", {
        row["model"]: row for row in metrics_rows
    })

    save_metrics_csv("baseline_metrics.csv", metrics_rows)

    # --------------------------------------------------------
    # Generalization
    # --------------------------------------------------------

    generalization_sets = make_generalization_sets()

    generalization_metrics = {}
    generalization_predictions = {}

    for set_name, a_generalization in generalization_sets.items():
        print(f"\nGeneralization set: {set_name}")

        generalization_metrics[set_name] = {
            "baseline": evaluate(
                baseline_model,
                a_generalization,
            ),
            "supervised": evaluate(
                supervised_model,
                a_generalization,
            ),
            "physics_informed": evaluate(
                physics_model,
                a_generalization,
            ),
        }

        # Save predictions and exact solutions for later plotting.
        generalization_predictions[f"{set_name}_coefficients"] = (
            a_generalization.numpy()
        )

        generalization_predictions[f"{set_name}_exact"] = (
            exact_solution(
                a_generalization,
                X_EVAL,
            ).numpy()
        )

        generalization_predictions[f"{set_name}_baseline"] = (
            predict(
                baseline_model,
                a_generalization,
                X_EVAL,
            ).numpy()
        )

        generalization_predictions[f"{set_name}_supervised"] = (
            predict(
                supervised_model,
                a_generalization,
                X_EVAL,
            ).numpy()
        )

        generalization_predictions[f"{set_name}_physics"] = (
            predict(
                physics_model,
                a_generalization,
                X_EVAL,
            ).numpy()
        )

    save_json(
        "generalization_metrics.json",
        generalization_metrics,
    )

    np.savez_compressed(
        os.path.join(
            RESULTS_DIR,
            "generalization_predictions.npz",
        ),
        **generalization_predictions,
    )

    # --------------------------------------------------------
    # Training histories
    # --------------------------------------------------------

    np.savez_compressed(
        os.path.join(RESULTS_DIR, "training_histories.npz"),

        baseline_train=np.asarray(
            baseline_history["train"]
        ),
        baseline_validation=np.asarray(
            baseline_history["validation"]
        ),

        supervised_train=np.asarray(
            supervised_history["train"]
        ),
        supervised_validation=np.asarray(
            supervised_history["validation"]
        ),
        supervised_lr=np.asarray(
            supervised_history["learning_rate"]
        ),

        physics_total=np.asarray(
            physics_history["total"]
        ),
        physics_residual=np.asarray(
            physics_history["residual"]
        ),
        physics_boundary=np.asarray(
            physics_history["boundary"]
        ),
        physics_validation=np.asarray(
            physics_history["validation"]
        ),
        physics_lr=np.asarray(
            physics_history["learning_rate"]
        ),
    )

    # --------------------------------------------------------
    # Representative in-distribution predictions
    # --------------------------------------------------------

    representative = {
        "x": X_EVAL.numpy(),
        "exact": exact_solution(a_test, X_EVAL).numpy(),
        "baseline": predict(
            baseline_model, a_test, X_EVAL
        ).numpy(),
        "supervised": predict(
            supervised_model, a_test, X_EVAL
        ).numpy(),
        "physics_informed": predict(
            physics_model, a_test, X_EVAL
        ).numpy(),
    }

    np.savez_compressed(
        os.path.join(RESULTS_DIR, "test_predictions.npz"),
        **representative,
    )

    # --------------------------------------------------------
    # Save model weights
    # --------------------------------------------------------

    torch.save(
        baseline_model.state_dict(),
        os.path.join(RESULTS_DIR, "baseline_model.pt"),
    )

    torch.save(
        supervised_model.state_dict(),
        os.path.join(RESULTS_DIR, "supervised_model.pt"),
    )

    torch.save(
        physics_model.state_dict(),
        os.path.join(RESULTS_DIR, "physics_model.pt"),
    )

    # --------------------------------------------------------
    # Configuration
    # --------------------------------------------------------

    config = {
        "device": str(DEVICE),
        "M": M,
        "Q_train": Q_TRAIN,
        "K_train": K_TRAIN,
        "N_train": N_TRAIN,
        "N_valid": N_VALID,
        "N_test": N_TEST,
        "baseline": {
            "epochs": BASELINE_EPOCHS,
            "batch_size": BASELINE_BATCH,
            "learning_rate": BASELINE_LR,
        },
        "supervised": {
            "epochs": SUP_EPOCHS,
            "batch_size": SUP_BATCH,
            "learning_rate": SUP_LR,
        },
        "physics_informed": {
            "epochs": PHYS_EPOCHS,
            "batch_size": PHYS_BATCH,
            "learning_rate": PHYS_LR,
            "collocation_points": N_COLLOCATION,
            "boundary_weight": BC_WEIGHT,
        },
        "checkpoint_window": CHECKPOINT_WINDOW,
    }

    save_json("config.json", config)

    print("\n========== Final test results ==========")

    for row in metrics_rows:
        print(f"\n{row['model']}")
        print(
            f"Mean relative L2: "
            f"{row['relative_l2_mean']:.4%}"
        )
        print(
            f"Median relative L2: "
            f"{row['relative_l2_median']:.4%}"
        )
        print(f"MSE: {row['mse_mean']:.6e}")
        print(f"Time: {row['training_time']:.2f} s")

    print(f"\nAll results saved in: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
