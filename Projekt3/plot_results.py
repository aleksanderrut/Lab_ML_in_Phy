import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# PARAMETERS
DATA_DIR = Path(__file__).resolve().parent / 'hydrogen_results'
OUTPUT_DIR = Path(__file__).resolve().parent / 'figs'
MODELS = ['CNN1', 'CNN2', 'CNN3']
DPI = 250

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 13,
    'axes.labelsize': 14,
    'legend.fontsize': 12,
})


def load_results():
    with (DATA_DIR / 'results_CNN.csv').open(newline='', encoding='utf-8-sig') as f:
        return {row['architecture']: row for row in csv.DictReader(f)}


def save_figure(fig, filename):
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {OUTPUT_DIR / filename}')


# TRAINING HISTORY
# Loss and accuracy are saved in separate figures.
def plot_history(name, best_epoch):
    path = DATA_DIR / f'history_{name}.csv'
    data = np.genfromtxt(path, delimiter=',', names=True, ndmin=1)
    epoch = data['epoch']

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(epoch, data['train_loss'], color='#343B97', marker='o', markersize=4,
            linestyle='-', linewidth=1.5, label='Training')
    ax.plot(epoch, data['val_loss'], color='#EE9552', marker='s', markersize=4,
            linestyle='-', linewidth=1.5, label='Validation')
    ax.axvline(best_epoch, color='gray', linestyle='--', label='Best epoch')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Cross-entropy loss')
    ax.set_title(name)
    ax.legend()
    ax.grid(alpha=0.2)
    save_figure(fig, f'loss_{name}.png')

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(epoch, 100 * data['train_accuracy'], color='#343B97', marker='o', markersize=4,
            linestyle='-', linewidth=1.5, label='Training')
    ax.plot(epoch, 100 * data['val_accuracy'], color='#EE9552', marker='s', markersize=4,
            linestyle='-', linewidth=1.5, label='Validation')
    ax.axvline(best_epoch, color='gray', linestyle='--', label='Best epoch')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Accuracy [%]')
    ax.set_ylim(0, 100)
    ax.set_title(name)
    ax.legend()
    ax.grid(alpha=0.2)
    save_figure(fig, f'accuracy_{name}.png')


# CONFUSION MATRIX
# Rows: true (n,l). Columns: predicted n.
def plot_confusion_matrix(name, test_acc):
    path = DATA_DIR / f'confusion_n_l_{name}.csv'
    data = np.loadtxt(path, delimiter=',', skiprows=1, dtype=int, ndmin=2)
    states = data[:, :2]
    matrix = data[:, 2:]

    # Normalize each row separately.
    row_totals = matrix.sum(axis=1, keepdims=True)
    percentages = np.divide(100.0 * matrix, row_totals,
                            out=np.zeros_like(matrix, dtype=float), where=row_totals != 0)

    fig, ax = plt.subplots(figsize=(6, 8))
    im = ax.imshow(percentages, cmap='Blues', vmin=0, vmax=100, aspect='auto')
    ax.set_xticks(range(3), ['2', '3', '4'])
    ax.set_yticks(range(len(states)), [f'({n}, {l})' for n, l in states])
    ax.set_xlabel('Predicted $n$')
    ax.set_ylabel('True $(n,l)$')
    ax.set_title(f'{name} | Test accuracy: {100*test_acc:.2f}%')

    for i in range(len(states)):
        for j in range(3):
            value = percentages[i, j]
            label = f'{matrix[i, j]}\n({value:.1f}%)' if row_totals[i, 0] else 'N/A'
            ax.text(j, i, label, ha='center', va='center',
                    color='white' if value > 55 else 'black', fontsize=11)

    # Separate groups with different true n.
    for i in range(1, len(states)):
        if states[i, 0] != states[i - 1, 0]:
            ax.axhline(i - 0.5, color='black', linewidth=1.3)

    fig.colorbar(im, ax=ax, label='Fraction of row [%]')
    save_figure(fig, f'confusion_n_l_{name}.png')


# MODEL COMPARISON
# Test accuracy as a function of the number of trainable parameters.
def plot_parameter_efficiency(results):
    rows = sorted(results, key=lambda row: int(row['trainable_parameters']))
    params = [int(row['trainable_parameters']) for row in rows]
    accuracy = [100 * float(row['test_accuracy']) for row in rows]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(params, accuracy, 'o-', color='#343B97', label='CNN', markersize=7)

    for row, x, y in zip(rows, params, accuracy):
        offset = -14 if y > 94 else 8
        ax.annotate(row['architecture'], (x, y), xytext=(0, offset),
                    textcoords='offset points', ha='center')

    ax.set_xscale('log')
    ax.set_xlabel('Number of trainable parameters')
    ax.set_ylabel('Test accuracy [%]')
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.2, which='both')
    ax.legend()
    save_figure(fig, 'test_accuracy_vs_parameters.png')


# MAIN
# Missing models are skipped, so this script can be used during training.
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = load_results()
    completed = []

    for name in MODELS:
        if name not in results:
            print(f'Skipping {name}: no completed training results.')
            continue

        row = results[name]
        best_epoch = int(row['best_epoch'])
        test_acc = float(row['test_accuracy'])

        plot_history(name, best_epoch)
        plot_confusion_matrix(name, test_acc)
        completed.append(row)

    if completed:
        plot_parameter_efficiency(completed)


if __name__ == '__main__':
    main()
