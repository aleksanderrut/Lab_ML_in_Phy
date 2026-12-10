import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, LogFormatterMathtext, NullFormatter
import numpy as np

# PARAMETERS
DATA_DIR = Path(__file__).resolve().parent / 'hydrogen_results_50epok'
OUTPUT_DIR = Path(__file__).resolve().parent / 'figs_50epok'
MODELS = ['CNN1', 'CNN2', 'CNN3', 'C4CNN1', 'C4CNN2', 'C4CNN3', 'C4CNN4']
DPI = 250

# Y-axis limits for model comparison
Y_MIN = 90
Y_MAX = 105
Y_STEP = 5

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'mathtext.fontset': 'dejavusans',
    'font.size': 13,
    'axes.labelsize': 14,
    'axes.titlesize': 15,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12,
    'axes.titleweight': 'normal',
    'axes.labelweight': 'normal',
})


def load_results():
    results = {}
    for filename in ['results_CNN.csv', 'results_C4CNN.csv']:
        path = DATA_DIR / filename
        if not path.exists():
            continue
        with path.open(newline='', encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                results[row['architecture']] = row
    return results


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
    ax.set_ylabel('LOSS')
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
    ax.set_xticks(range(3), ['$2$', '$3$', '$4$'])
    ax.set_yticks(range(len(states)), [f'$({n}, {l})$' for n, l in states])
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


# CONFUSION MATRICES FOR FIXED n
# Rows: true (l,m). Columns: predicted n.
def plot_confusion_matrix_nlm(name):
    path = DATA_DIR / f'predictions_{name}.csv'
    data = np.genfromtxt(path, delimiter=',', names=True, ndmin=1)

    for n in (2, 3, 4):
        states = [(l, m) for l in range(n) for m in range(-l, l + 1)]
        matrix = np.zeros((len(states), 3), dtype=int)

        for i, (l, m) in enumerate(states):
            mask = (data['n'] == n) & (data['l'] == l) & (data['m'] == m)
            for j, predicted_n in enumerate((2, 3, 4)):
                matrix[i, j] = np.sum(data['predicted_n'][mask] == predicted_n)

        # Normalize each row separately.
        row_totals = matrix.sum(axis=1, keepdims=True)
        percentages = np.divide(100.0 * matrix, row_totals,
                                out=np.full(matrix.shape, np.nan), where=row_totals != 0)

        # Accuracy restricted to test images with true quantum number n.
        total = matrix.sum()
        class_acc = matrix[:, n - 2].sum() / total if total else np.nan

        fig, ax = plt.subplots(figsize=(6, max(4, 1.8 + 0.48 * len(states))))
        cmap = plt.get_cmap('Blues').copy()
        cmap.set_bad('#E5E5E5')
        im = ax.imshow(percentages, cmap=cmap, vmin=0, vmax=100, aspect='auto')
        ax.set_xticks(range(3), ['$2$', '$3$', '$4$'])
        ax.set_yticks(range(len(states)), [f'$({n}, {l}, {m})$' for l, m in states])
        ax.set_xlabel('Predicted $n$')
        ax.set_ylabel('True $(n,l,m)$')
        acc_text = f'{100*class_acc:.2f}%' if total else 'N/A'
        ax.set_title(f'{name} | True $n={n}$ | Accuracy: {acc_text}')

        for i in range(len(states)):
            for j in range(3):
                value = percentages[i, j]
                label = f'{matrix[i, j]}\n({value:.1f}%)' if row_totals[i, 0] else 'N/A'
                ax.text(j, i, label, ha='center', va='center',
                        color='white' if value > 55 else 'black', fontsize=11)

        # Separate groups with different true l.
        for i in range(1, len(states)):
            if states[i][0] != states[i - 1][0]:
                ax.axhline(i - 0.5, color='black', linewidth=1.3)

        fig.colorbar(im, ax=ax, label='Fraction of row [%]')
        save_figure(fig, f'confusion_nlm_n{n}_{name}.png')


# MODEL COMPARISON
# Test accuracy as a function of the number of trainable parameters.
def plot_parameter_efficiency(results):
    fig, ax = plt.subplots(figsize=(8, 5))

    cnn = [row for row in results if row['architecture'].startswith('CNN')]
    c4cnn = [row for row in results if row['architecture'].startswith('C4CNN')]

    for rows, color, marker, label in [
        (cnn, '#343B97', 'o', 'CNN'),
        (c4cnn, '#EE9552', 's', 'C4CNN')
    ]:
        if not rows:
            continue
        rows = sorted(rows, key=lambda row: int(row['trainable_parameters']))
        params = [int(row['trainable_parameters']) for row in rows]
        accuracy = [100 * float(row['test_accuracy']) for row in rows]

        ax.plot(params, accuracy, color=color, marker=marker, linestyle='-',
                linewidth=1.5, markersize=7, label=label)

        for row, x, y in zip(rows, params, accuracy):
            offset = -14 if y > 94 else 8
            ax.annotate(row['architecture'], (x, y), xytext=(0, offset),
                        textcoords='offset points', ha='center')

    ax.set_xscale('log')
    ax.set_xlim(1e4, 1e6)
    ax.xaxis.set_major_locator(LogLocator(base=10))
    ax.xaxis.set_major_formatter(LogFormatterMathtext(base=10))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel('Number of trainable parameters')
    ax.set_ylabel('Test accuracy [%]')
    ax.set_yticks(np.arange(Y_MIN, Y_MAX + 1e-9, Y_STEP))
    ax.set_ylim(Y_MIN, Y_MAX)
    ax.grid(which='major', alpha=0.3)
    ax.grid(which='minor', alpha=0.1, linestyle='--')
    ax.legend()
    save_figure(fig, 'test_accuracy_vs_parameters.png')


# BAR CHART: test accuracy for each completed model.
def plot_test_accuracy_bars(results):
    names = [row['architecture'] for row in results]
    accuracy = [100 * float(row['test_accuracy']) for row in results]
    colors = ['#EE9552' if name.startswith('C4CNN') else '#343B97'
              for name in names]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(names, accuracy, color=colors, width=0.65)

    for bar, value in zip(bars, accuracy):
        ax.text(bar.get_x() + bar.get_width() / 2, value / 2,
                f'{value:.2f}%', ha='center', va='center',
                fontsize=12, fontweight='bold', color='white')

    ax.set_xlabel('Model')
    ax.set_ylabel('Test accuracy [%]')
    ax.set_ylim(0, 100)
    ax.set_yticks(np.arange(0, 101, 10))
    ax.tick_params(axis='x', labelrotation=25)
    ax.set_axisbelow(True)
    ax.grid(axis='y', alpha=0.2)
    save_figure(fig, 'test_accuracy_bar.png')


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
        plot_confusion_matrix_nlm(name)
        completed.append(row)

    if completed:
        plot_parameter_efficiency(completed)
        plot_test_accuracy_bars(completed)


if __name__ == '__main__':
    main()
