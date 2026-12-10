import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image


def translate(x, v):
    return x.roll((v[0], v[1]), dims=(-2, -1))


def rotate(x, r):
    return x.rot90(r, dims=(-2, -1))


# PARAMETRY I WCZYTANIE OBRAZU
image_path = Path(r"C:\Users\aleks\Desktop\PWR\uczenie maszynowe w fizyce\Lab_2\Projekt3\imag_floder\imag_sq.jpg")
DPI = 300
SHOW_PLOTS = False  # True: wyswietlenie wszystkich rysunkow na koncu

v_list = [(0, 90), (60, 0), (60, 90), (-60, -90)]
r_list = [0, 1, 2, 3]


# funkcja nakładajacą konwolucje
def convolution(x, kernel, periodic):
    p = kernel.shape[-1] // 2
    if periodic:
        return torch.conv2d(F.pad(x, (p, p, p, p), mode='circular'), kernel, bias=None, padding=0)
    return torch.conv2d(x, kernel, bias=None, padding=p)


# Zlozenie warstw: Conv, Conv -> Conv lub Conv -> ReLU.
def apply_layers(x, kernel, periodic, layers):
    x = convolution(x, kernel, periodic)
    if layers == 'conv_conv':
        x = convolution(x, kernel, periodic)
    elif layers == 'conv_relu':
        x = F.relu(x)
    elif layers != 'conv':
        raise ValueError(f'Unknown layer configuration: {layers}')
    return x


def save_figure(fig, path):
    fig.savefig(path, dpi=DPI, bbox_inches='tight', pad_inches=0.15)
    if not SHOW_PLOTS:
        plt.close(fig)


def plot_kernel(kernel, name, folder):
    values = kernel[0, 0].numpy()
    np.savetxt(folder / 'kernel.txt', values, fmt='%.9g')
    fig, ax = plt.subplots(figsize=(5, 5), constrained_layout=True)
    klim = max(np.abs(values).max(), 1e-6)
    im = ax.imshow(values, cmap='RdBu_r', vmin=-klim, vmax=klim)
    ax.set_title(name, fontsize=16)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            value = values[i, j]
            ax.text(j, i, f'{value:.2f}', ha='center', va='center',
                    fontsize=12, color='white' if abs(value) > .65*klim else 'black')
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(im, ax=ax, shrink=.85)
    save_figure(fig, folder / 'kernel.png')


def plot_equivariance(x, kernel, name, folder, mode, layers='conv'):
    folder.mkdir(parents=True, exist_ok=True)
    plot_kernel(kernel, name, folder)

    # Translacje periodyczne; dla obrotow standardowe zero padding.
    if mode == 'translation':
        transform = translate
        parameters = v_list
        periodic = True
        labels = [f'v = {v}' for v in parameters]
        if layers == 'conv':
            row_titles = [r'Original image and convolution',
                          r'Translated convolution: $g.\psi(x)$',
                          r'Translated images: $g.x$',
                          r'Convolution of translated images: $\psi(g.x)$']
        else:
            row_titles = [r'Original image and network output',
                          r'Translated network output: $g.\psi(x)$',
                          r'Translated images: $g.x$',
                          r'Network output for translated images: $\psi(g.x)$']
    else:
        transform = rotate
        parameters = r_list
        periodic = False
        labels = [f'{90*r}°' for r in parameters]
        row_titles = [r'Original image and convolution',
                      r'Rotated convolution: $g.\psi(x)$',
                      r'Rotated images: $g.x$',
                      r'Convolution of rotated images: $\psi(g.x)$']

    # Wyjscie sieci dla oryginalnego obrazu i cztery transformacje.
    psi_x = apply_layers(x, kernel, periodic, layers)
    results = []
    for parameter, label in zip(parameters, labels):
        # Glowne obliczenia: transformacja obrazu, przejscie przez warstwy,
        # transformacja wyjscia sieci, porownanie wynikow.
        # =====================================================================
        gx = transform(x, parameter)
        psi_gx = apply_layers(gx, kernel, periodic, layers)
        g_psi_x = transform(psi_x, parameter)
        difference = g_psi_x - psi_gx
        max_error = difference.abs().max().item()
        # =====================================================================
        # Tolerancja uwzglednia bledy zaokraglen Float32 dla filtra 5x5.
        equivariant = torch.allclose(g_psi_x, psi_gx, atol=1e-5, rtol=1e-5)
        print(f'{mode}, {name}, {label}: max error = {max_error:.6e}, '
              f'equivariant = {equivariant}')
        results.append((gx, g_psi_x, psi_gx, difference, max_error))

    # Wspolne skale dla wszystkich map konwolucji i wszystkich roznic.
    lim = max(1e-6, psi_x.abs().max().item(), max(item[2].abs().max().item() for item in results))
    dlim = max(1e-6, max(item[4] for item in results))

    # =====================================================================
    fig = plt.figure(figsize=(16, 16))
    fig.suptitle(f'{mode.capitalize()} equivariance — {name}', fontsize=21, fontweight='bold', y=.987)

    # Zmniejszony odstep pod tytulem; odstepy miedzy obrazami pozostaja.
    gs = fig.add_gridspec(4, 1, left=.055, right=.94, bottom=.035, top=.965, hspace=.17)
    axes = []
    caxes = []

    for r, title in enumerate(row_titles):
        row = gs[r].subgridspec(2, 1, height_ratios=[.10, 1], hspace=.20)
        title_ax = fig.add_subplot(row[0])
        title_ax.axis('off')
        title_ax.text(.5, .5, title, ha='center', va='center', fontsize=17, fontweight='bold')

        if r == 0:
            # Dwa obrazy tej samej wielkosci co pozostale, na srodku.
            inner = row[1].subgridspec(1, 6, width_ratios=[.70, 1, .045, 1, .045, .70], wspace=.30)
            ax_x = fig.add_subplot(inner[1])
            ax_psi = fig.add_subplot(inner[3])
            im_x = ax_x.imshow(x[0, 0].numpy(), cmap='gray', vmin=0, vmax=1)
            im_psi = ax_psi.imshow(psi_x[0, 0].numpy(), cmap='RdBu_r', vmin=-lim, vmax=lim)
            ax_x.set_title(r'$x$', fontsize=14)
            ax_psi.set_title(r'$\psi(x)$', fontsize=14)
            fig.colorbar(im_x, cax=fig.add_subplot(inner[2]))
            fig.colorbar(im_psi, cax=fig.add_subplot(inner[4]))
            for ax in (ax_x, ax_psi):
                ax.set_xticks([])
                ax.set_yticks([])
        else:
            inner = row[1].subgridspec(1, 5, width_ratios=[1, 1, 1, 1, .045], wspace=.25)
            axes.append([fig.add_subplot(inner[i]) for i in range(4)])
            caxes.append(fig.add_subplot(inner[4]))

    for i, (gx, g_psi_x, psi_gx, difference, max_error) in enumerate(results):
        im1 = axes[0][i].imshow(g_psi_x[0, 0].numpy(), cmap='RdBu_r', vmin=-lim, vmax=lim)
        im2 = axes[1][i].imshow(gx[0, 0].numpy(), cmap='gray', vmin=0, vmax=1)
        im3 = axes[2][i].imshow(psi_gx[0, 0].numpy(), cmap='RdBu_r', vmin=-lim, vmax=lim)
        for r in range(3):
            axes[r][i].set_title(labels[i], fontsize=13)
            axes[r][i].set_xticks([])
            axes[r][i].set_yticks([])

    for im, cax in zip((im1, im2, im3), caxes):
        fig.colorbar(im, cax=cax)
    save_figure(fig, folder / '01_results.png')

    # =====================================================================
    fig_diff, axes_diff = plt.subplots(2, 2, figsize=(9, 8),
                                      constrained_layout=True)
    fig_diff.suptitle(r'Difference $g.\psi(x)-\psi(g.x)$' + f' — {name}',
                       fontsize=16)
    for i, item in enumerate(results):
        difference, max_error = item[3], item[4]
        ax = axes_diff.flat[i]
        im_diff = ax.imshow(difference[0, 0].numpy(), cmap='RdBu_r',
                             vmin=-dlim, vmax=dlim)
        ax.set_title(f'{labels[i]}\nMax error = {max_error:.2e}')
        ax.set_xticks([])
        ax.set_yticks([])
    fig_diff.colorbar(im_diff, ax=axes_diff.ravel().tolist(), shrink=.85)
    save_figure(fig_diff, folder / '02_differences.png')


def main():
    with Image.open(image_path) as image:
        x = torch.from_numpy(np.array(image.convert('L'), dtype=np.float32) / 255.0)
    x = x[None, None, ...]

    # Losowy kernel
    torch.manual_seed(67)
    np.random.seed(67)
    kernel_random = torch.randn(1, 1, 5, 5)

    # kernel do szukania krawedzi
    kernel_edges = torch.tensor([[[[0., 0., -1., 0., 0.],
                                   [0., -1., -2., -1., 0.],
                                   [-1., -2., 16., -2., -1.],
                                   [0., -1., -2., -1., 0.],
                                   [0., 0., -1., 0., 0.]]]], dtype=torch.float32)

    # Zawsze uzywam dwoch tych samych kerneli
    output_dir = Path(r"C:\Users\aleks\Desktop\PWR\uczenie maszynowe w fizyce\Lab_2\Projekt3\results")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. TRANSLATION EQUIVARIANCE
    plot_equivariance(x, kernel_random, 'Random 5x5', output_dir / 'translation_random', mode='translation')
    plot_equivariance(x, kernel_edges, 'Edge 5x5', output_dir / 'translation_edge', mode='translation')

    # 1a. TRANSLATION EQUIVARIANCE: CONV -> CONV
    # Obie warstwy wykorzystuja ten sam kernel i circular padding.
    plot_equivariance(x, kernel_random, 'Conv -> Conv (Random 5x5)',
                      output_dir / 'translation_conv_conv_random', mode='translation', layers='conv_conv')
    plot_equivariance(x, kernel_edges, 'Conv -> Conv (Edge 5x5)',
                      output_dir / 'translation_conv_conv_edge', mode='translation', layers='conv_conv')

    # 1b. TRANSLATION EQUIVARIANCE: CONV -> RELU
    plot_equivariance(x, kernel_random, 'Conv -> ReLU (Random 5x5)',
                      output_dir / 'translation_conv_relu_random', mode='translation', layers='conv_relu')
    plot_equivariance(x, kernel_edges, 'Conv -> ReLU (Edge 5x5)',
                      output_dir / 'translation_conv_relu_edge', mode='translation', layers='conv_relu')

    # 2. ROTATION EQUIVARIANCE
    plot_equivariance(x, kernel_random, 'Random 5x5', output_dir / 'rotation_random', mode='rotation')
    plot_equivariance(x, kernel_edges, 'Edge (symmetric) 5x5', output_dir / 'rotation_edge', mode='rotation')

    if SHOW_PLOTS:
        plt.show()


if __name__ == '__main__':
    main()
