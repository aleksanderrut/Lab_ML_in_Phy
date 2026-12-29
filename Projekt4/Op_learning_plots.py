
import os
import json
import numpy as np
import matplotlib.pyplot as plt


RESULTS_DIR = "deeponet_results"
PLOT_DIR = os.path.join(RESULTS_DIR, "plots")

os.makedirs(PLOT_DIR, exist_ok=True)


# ============================================================
# Load data
# ============================================================

hist = np.load(
    os.path.join(RESULTS_DIR, "training_histories.npz")
)

pred = np.load(
    os.path.join(RESULTS_DIR, "test_predictions.npz")
)

generalization_pred = np.load(
    os.path.join(RESULTS_DIR, "generalization_predictions.npz")
)

with open(
    os.path.join(RESULTS_DIR, "baseline_metrics.json"),
    "r",
    encoding="utf-8",
) as file:
    metrics = json.load(file)

with open(
    os.path.join(RESULTS_DIR, "generalization_metrics.json"),
    "r",
    encoding="utf-8",
) as file:
    generalization_metrics = json.load(file)


# ============================================================
# Helper
# ============================================================

def save_plot(filename):
    plt.tight_layout()
    plt.savefig(
        os.path.join(PLOT_DIR, filename),
        dpi=200,
        bbox_inches="tight",
    )
    plt.close()


model_names = [
    "baseline",
    "supervised",
    "physics_informed",
]

model_labels = [
    "Baseline",
    "Improved supervised",
    "Physics-informed",
]


# ============================================================
# 1. Representative prediction
# ============================================================

x = pred["x"]
index = 1

plt.figure(figsize=(8, 4))

plt.plot(
    x,
    pred["exact"][index],
    label="Exact",
    linewidth=2,
)

plt.plot(
    x,
    pred["baseline"][index],
    "--",
    label="Baseline",
)

plt.plot(
    x,
    pred["supervised"][index],
    "--",
    label="Improved supervised",
)

plt.plot(
    x,
    pred["physics_informed"][index],
    "--",
    label="Physics-informed",
)

plt.xlabel("x")
plt.ylabel("u(x)")
plt.title("Representative test prediction")
plt.legend()
plt.grid(alpha=0.3)

save_plot("01_representative_prediction.png")


# ============================================================
# 2. Supervised training history
# ============================================================

plt.figure(figsize=(8, 4))

plt.semilogy(
    hist["baseline_train"],
    label="Baseline training",
)

plt.semilogy(
    hist["baseline_validation"],
    label="Baseline validation",
)

plt.semilogy(
    hist["supervised_train"],
    label="Improved training",
)

plt.semilogy(
    hist["supervised_validation"],
    label="Improved validation",
)

plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.title("Supervised training")
plt.legend()
plt.grid(alpha=0.3)

save_plot("02_supervised_training.png")


# ============================================================
# 3. Physics-informed training history
# ============================================================

plt.figure(figsize=(8, 4))

plt.semilogy(
    hist["physics_total"],
    label="Total loss",
)

plt.semilogy(
    hist["physics_residual"],
    label="Physics residual",
)

plt.semilogy(
    hist["physics_boundary"],
    label="Boundary loss",
)

plt.semilogy(
    hist["physics_validation"],
    label="Validation MSE",
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Physics-informed training")
plt.legend()
plt.grid(alpha=0.3)

save_plot("03_physics_training.png")


# ============================================================
# 4. Test MSE comparison
# ============================================================

mse = [
    metrics[name]["mse_mean"]
    for name in model_names
]

plt.figure(figsize=(7, 4))

plt.bar(model_labels, mse)

plt.ylabel("Mean test MSE")
plt.title("Test MSE comparison")
plt.yscale("log")
plt.xticks(rotation=15)
plt.grid(axis="y", alpha=0.3)

save_plot("04_test_mse.png")


# ============================================================
# 5. Relative L2 comparison
# ============================================================

relative_l2 = [
    metrics[name]["relative_l2_mean"]
    for name in model_names
]

plt.figure(figsize=(7, 4))

plt.bar(model_labels, relative_l2)

plt.ylabel("Mean relative L2 error")
plt.title("Relative L2 error on test set")
plt.xticks(rotation=15)
plt.grid(axis="y", alpha=0.3)

save_plot("05_relative_l2.png")


# ============================================================
# 6. Training time
# ============================================================

training_times = [
    metrics[name]["training_time"]
    for name in model_names
]

plt.figure(figsize=(7, 4))

plt.bar(model_labels, training_times)

plt.ylabel("Training time [s]")
plt.title("Training time comparison")
plt.xticks(rotation=15)
plt.grid(axis="y", alpha=0.3)

save_plot("06_training_time.png")


# ============================================================
# 7. Generalization: relative L2
# ============================================================

sets = list(generalization_metrics.keys())

x_positions = np.arange(len(sets))
width = 0.25

plt.figure(figsize=(11, 5))

for i, (name, label) in enumerate(
    zip(model_names, model_labels)
):
    values = [
        generalization_metrics[set_name][name][
            "relative_l2_mean"
        ]
        for set_name in sets
    ]

    plt.bar(
        x_positions + (i - 1) * width,
        values,
        width=width,
        label=label,
    )

plt.xticks(
    x_positions,
    sets,
    rotation=20,
    ha="right",
)

plt.ylabel("Mean relative L2 error")
plt.title("Generalization performance")
plt.yscale("log")
plt.legend()
plt.grid(axis="y", alpha=0.3)

save_plot("07_generalization_relative_l2.png")


# ============================================================
# 8. Generalization: MSE
# ============================================================

plt.figure(figsize=(11, 5))

for i, (name, label) in enumerate(
    zip(model_names, model_labels)
):
    values = [
        generalization_metrics[set_name][name][
            "mse_mean"
        ]
        for set_name in sets
    ]

    plt.bar(
        x_positions + (i - 1) * width,
        values,
        width=width,
        label=label,
    )

plt.xticks(
    x_positions,
    sets,
    rotation=20,
    ha="right",
)

plt.ylabel("Mean MSE")
plt.title("Generalization MSE")
plt.yscale("log")
plt.legend()
plt.grid(axis="y", alpha=0.3)

save_plot("08_generalization_mse.png")


# ============================================================
# 9. Generalization: example with high frequencies 6-10
# ============================================================

set_name = "high_frequency_6_10"
index = 0

x = pred["x"]

plt.figure(figsize=(8, 4))

plt.plot(
    x,
    generalization_pred[f"{set_name}_exact"][index],
    label="Exact",
    linewidth=2,
)

plt.plot(
    x,
    generalization_pred[f"{set_name}_baseline"][index],
    "--",
    label="Baseline",
)

plt.plot(
    x,
    generalization_pred[f"{set_name}_supervised"][index],
    "--",
    label="Improved supervised",
)

plt.plot(
    x,
    generalization_pred[f"{set_name}_physics"][index],
    "--",
    label="Physics-informed",
)

plt.xlabel("x")
plt.ylabel("u(x)")
plt.title("Generalization to higher frequencies (modes 6-10)")
plt.legend()
plt.grid(alpha=0.3)

save_plot("09_high_frequency_prediction.png")


# ============================================================
# 10. Generalization: modes 11-20
# ============================================================

set_name = "high_frequency_11_20"
index = 0

plt.figure(figsize=(8, 4))

plt.plot(
    x,
    generalization_pred[f"{set_name}_exact"][index],
    label="Exact",
    linewidth=2,
)

plt.plot(
    x,
    generalization_pred[f"{set_name}_baseline"][index],
    "--",
    label="Baseline",
)

plt.plot(
    x,
    generalization_pred[f"{set_name}_supervised"][index],
    "--",
    label="Improved supervised",
)

plt.plot(
    x,
    generalization_pred[f"{set_name}_physics"][index],
    "--",
    label="Physics-informed",
)

plt.xlabel("x")
plt.ylabel("u(x)")
plt.title("Generalization to higher frequencies (modes 11-20)")
plt.legend()
plt.grid(alpha=0.3)

save_plot("10_very_high_frequency_prediction.png")


# ============================================================
# 11. Generalization: larger amplitudes
# ============================================================

set_name = "large_amplitudes"
index = 0

plt.figure(figsize=(8, 4))

plt.plot(
    x,
    generalization_pred[f"{set_name}_exact"][index],
    label="Exact",
    linewidth=2,
)

plt.plot(
    x,
    generalization_pred[f"{set_name}_baseline"][index],
    "--",
    label="Baseline",
)

plt.plot(
    x,
    generalization_pred[f"{set_name}_supervised"][index],
    "--",
    label="Improved supervised",
)

plt.plot(
    x,
    generalization_pred[f"{set_name}_physics"][index],
    "--",
    label="Physics-informed",
)

plt.xlabel("x")
plt.ylabel("u(x)")
plt.title("Generalization to larger source amplitudes")
plt.legend()
plt.grid(alpha=0.3)

save_plot("11_large_amplitude_prediction.png")


# ============================================================
# 12. Summary printed to terminal
# ============================================================

print("\n========== Test metrics ==========")

for name, label in zip(model_names, model_labels):
    print(f"\n{label}")
    print(
        "Mean MSE:",
        f"{metrics[name]['mse_mean']:.6e}",
    )
    print(
        "Mean relative L2:",
        f"{metrics[name]['relative_l2_mean']:.4%}",
    )
    print(
        "Median relative L2:",
        f"{metrics[name]['relative_l2_median']:.4%}",
    )
    print(
        "90th percentile relative L2:",
        f"{metrics[name]['relative_l2_90']:.4%}",
    )
    print(
        "Training time:",
        f"{metrics[name]['training_time']:.2f} s",
    )


print("\n========== Generalization ==========")

for set_name in sets:
    print(f"\n{set_name}")

    for name, label in zip(model_names, model_labels):
        result = generalization_metrics[set_name][name]

        print(
            f"{label:22s} "
            f"relative L2 = {result['relative_l2_mean']:.4%}, "
            f"MSE = {result['mse_mean']:.6e}"
        )


print(f"\nPlots saved in: {PLOT_DIR}")
