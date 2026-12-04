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


# Wczytanie obrazu
image_path = Path(r"C:\Users\aleks\Desktop\PWR\uczenie maszynowe w fizyce\Lab_2\Projekt3\imag_floder\imag_sq.webp")

with Image.open(image_path) as image:
    x = torch.from_numpy(np.array(image.convert('L'), dtype=np.float32) / 255.0)
x = x[None, None, ...]

torch.manual_seed(67)
np.random.seed(67)

filter3x3 = torch.randn(1, 1, 3, 3)

# =============================================================================
# 1. TRANSLATION EQUIVARIANCE
# =============================================================================
v = (60, 90)
gx = translate(x, v)

# Circular padding: zgodny z periodyczna translacja torch.roll.
psi_x = torch.conv2d(F.pad(x, (1, 1, 1, 1), mode='circular'),
                     filter3x3, bias=None, padding=0)
psi_gx = torch.conv2d(F.pad(gx, (1, 1, 1, 1), mode='circular'),
                      filter3x3, bias=None, padding=0)
g_psi_x = translate(psi_x, v)
difference = g_psi_x - psi_gx

print('1. Translation equivariance')
print('Circular padding: max error =', difference.abs().max().item())
print('Equivariant:', torch.allclose(g_psi_x, psi_gx, atol=1e-6, rtol=1e-5))

# Porownanie ze standardowym zero padding z notebooka.
psi_x_zero = torch.conv2d(x, filter3x3, bias=None, padding=1)
psi_gx_zero = torch.conv2d(gx, filter3x3, bias=None, padding=1)
difference_zero = translate(psi_x_zero, v) - psi_gx_zero
print('Zero padding: max error =', difference_zero.abs().max().item())

fig, axes = plt.subplots(2, 3, figsize=(12, 8), constrained_layout=True)
fig.suptitle(f'Translation equivariance: v = {v}')
lim = max(psi_x.abs().max().item(), psi_gx.abs().max().item(), 1e-6)
axes[0, 0].imshow(x[0, 0].numpy(), cmap='gray', vmin=0, vmax=1)
axes[0, 0].set_title(r'Original image $x$')
axes[1, 0].imshow(gx[0, 0].numpy(), cmap='gray', vmin=0, vmax=1)
axes[1, 0].set_title(r'Translated image $g.x$')
axes[0, 1].imshow(g_psi_x[0, 0].numpy(), cmap='RdBu_r', vmin=-lim, vmax=lim)
axes[0, 1].set_title(r'$g.\psi(x)$')
axes[1, 1].imshow(psi_gx[0, 0].numpy(), cmap='RdBu_r', vmin=-lim, vmax=lim)
axes[1, 1].set_title(r'$\psi(g.x)$')
for ax, diff, title in [(axes[0, 2], difference, 'Circular padding'),
                        (axes[1, 2], difference_zero, 'Zero padding')]:
    dlim = max(diff.abs().max().item(), 1e-6)
    im = ax.imshow(diff[0, 0].numpy(), cmap='RdBu_r', vmin=-dlim, vmax=dlim)
    ax.set_title(title + '\n' + r'$g.\psi(x)-\psi(g.x)$')
    fig.colorbar(im, ax=ax, shrink=0.8)

# =============================================================================
# 2. ROTATION EQUIVARIANCE
# =============================================================================

# Filtr symetryczny: konstrukcja bezposrednio z notebooka.
filter_symmetric = torch.empty((1, 1, 3, 3))
filter_symmetric[0, 0, 1, 1] = np.random.randn()
mask = torch.ones(3, 3, dtype=torch.bool)
mask[1, 1] = 0
filter_symmetric[0, 0, mask] = np.random.randn()

print('\n2. Rotation equivariance')

for kernel, name in [(filter3x3, 'Random filter'),
                     (filter_symmetric, 'Rotationally symmetric filter')]:
    plt.figure(figsize=(4, 4))
    plt.imshow(kernel[0, 0].numpy(), cmap='RdBu_r')
    plt.title(name)
    plt.colorbar()
    plt.tight_layout()

    # Standardowa konwolucja z zero padding, jak w notebooku.
    psi_x = torch.conv2d(x, kernel, bias=None, padding=1)
    lim = max(psi_x.abs().max().item(), 1e-6)
    fig, axes = plt.subplots(4, 4, figsize=(12, 12), constrained_layout=True)
    fig.suptitle(name + ': rotation equivariance')

    for r in range(4):
        gx = rotate(x, r)
        psi_gx = torch.conv2d(gx, kernel, bias=None, padding=1)
        g_psi_x = rotate(psi_x, r)
        difference = g_psi_x - psi_gx

        max_error = difference.abs().max().item()
        equivariant = torch.allclose(g_psi_x, psi_gx, atol=1e-6, rtol=1e-5)
        print(f'{name}, {90*r} deg: max error = {max_error:.6e}, equivariant = {equivariant}')

        axes[r, 0].imshow(gx[0, 0].numpy(), cmap='gray', vmin=0, vmax=1)
        axes[r, 0].set_ylabel(f'{90*r} deg')
        axes[r, 1].imshow(g_psi_x[0, 0].numpy(), cmap='RdBu_r', vmin=-lim, vmax=lim)
        axes[r, 2].imshow(psi_gx[0, 0].numpy(), cmap='RdBu_r', vmin=-lim, vmax=lim)
        dlim = max(max_error, 1e-6)
        im = axes[r, 3].imshow(difference[0, 0].numpy(), cmap='RdBu_r', vmin=-dlim, vmax=dlim)
        fig.colorbar(im, ax=axes[r, 3], shrink=0.7)

    for ax, title in zip(axes[0], [r'$g.x$', r'$g.\psi(x)$', r'$\psi(g.x)$', r'$g.\psi(x)-\psi(g.x)$']):
        ax.set_title(title)

plt.show()
