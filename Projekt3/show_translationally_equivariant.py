import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

def translate(x, v):
    return x.roll((v[0], v[1]), dims=(-2, -1))

torch.manual_seed(67)

# Random 3 x 3 filter (the same for both images)
filter3x3 = torch.randn(1, 1, 3, 3)

plt.figure(figsize=(4, 4))
plt.imshow(filter3x3[0, 0].numpy(), cmap='RdBu_r')
plt.title('Filter')
plt.colorbar()
plt.tight_layout()

# Generate our own two images
S = 32
xs = torch.linspace(-5, 5, steps=S)
xg, yg = torch.meshgrid(xs, xs, indexing='xy')

# Image 1: two Gaussian peaks with different widths and amplitudes
image1 = torch.exp(-((xg + 2)**2 + (yg - 1)**2) / 2)
image1 += 0.6 * torch.exp(-((xg - 2)**2 + (yg + 2)**2) / 0.8)

# Image 2: asymmetric geometric shapes (rectangle and circle)
image2 = ((torch.abs(xg + 2) < 1) & (torch.abs(yg) < 3)).float()
image2 += 0.6 * (((xg - 2)**2 + (yg - 2)**2) < 2).float()

images = [image1, image2]
v = (2, 3)  # shift by 2 rows and 3 columns (periodic b.c.)

for i, image in enumerate(images, start=1):
    x = image[None, None, ...]  # (batch, channel, height, width)
    gx = translate(x, v)
    
    # Test equivariance with periodic boundary conditions.
    # Circular padding is consistent with the periodic translation (roll).
    psi_x = torch.conv2d(F.pad(x, (1, 1, 1, 1), mode='circular'),
                         filter3x3, bias=None, padding=0)
    psi_gx = torch.conv2d(F.pad(gx, (1, 1, 1, 1), mode='circular'),
                          filter3x3, bias=None, padding=0)
    g_psi_x = translate(psi_x, v)

    difference = g_psi_x - psi_gx
    max_error = torch.max(torch.abs(difference)).item()
    equivariant = torch.allclose(g_psi_x, psi_gx, atol=1e-6, rtol=1e-5)

    print(f'Image {i}:')
    print(f'  Circular padding: max error = {max_error:.6e}')
    print(f'  Translationally equivariant: {equivariant}')
    assert equivariant, 'Equivariance test failed for circular padding.'

    # Compare with the standard zero padding used in the notebook.
    psi_x_zero = torch.conv2d(x, filter3x3, bias=None, padding=1)
    psi_gx_zero = torch.conv2d(gx, filter3x3, bias=None, padding=1)
    g_psi_x_zero = translate(psi_x_zero, v)
    difference_zero = g_psi_x_zero - psi_gx_zero
    print(f'  Zero padding: max error = {difference_zero.abs().max().item():.6e}')
    print()

    # Use the same color scale for comparable images / feature maps.
    input_min = min(x.min().item(), gx.min().item())
    input_max = max(x.max().item(), gx.max().item())
    output_max = max(psi_x.abs().max().item(),
                     psi_gx.abs().max().item(),
                     g_psi_x.abs().max().item())

    fig, axes = plt.subplots(2, 3, figsize=(12, 8), constrained_layout=True)
    fig.suptitle(f'Image {i}: translational equivariance, v = {v}')

    panels = [
        (x, r'Original image $x$', 'viridis', input_min, input_max),
        (psi_x, r'$\psi(x)$', 'RdBu_r', -output_max, output_max),
        (g_psi_x, r'$T_v\psi(x)$', 'RdBu_r', -output_max, output_max),
        (gx, r'Translated image $T_vx$', 'viridis', input_min, input_max),
        (psi_gx, r'$\psi(T_vx)$', 'RdBu_r', -output_max, output_max),
        (difference, r'$T_v\psi(x)-\psi(T_vx)$', 'RdBu_r', -1e-6, 1e-6),
    ]

    for ax, (data, title, cmap, vmin, vmax) in zip(axes.flat, panels):
        im = ax.imshow(data[0, 0].numpy(), cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, shrink=0.8)

    # Show the boundary artifacts caused by zero padding separately.
    fig_zero, ax = plt.subplots(figsize=(5, 4), constrained_layout=True)
    lim = max(difference_zero.abs().max().item(), 1e-6)
    im = ax.imshow(difference_zero[0, 0].numpy(), cmap='RdBu_r',
                   vmin=-lim, vmax=lim)
    ax.set_title(f'Image {i}: difference with zero padding')
    fig_zero.colorbar(im, ax=ax)

plt.show()
