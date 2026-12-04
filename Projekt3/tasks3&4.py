import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torchvision.transforms as transforms

# ============================================================
# ROTATION
# ============================================================

def rotate(x, r):
    """
    Rotates tensor spatially by r * 90 degrees.
    The last two dimensions correspond to spatial coordinates.
    """
    return torch.rot90(x, r, dims=(-2, -1))


# ============================================================
# LIFTING CONVOLUTION
# ============================================================

class LiftingConv2d(torch.nn.Module):

    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int, padding: int = 0):

        super(LiftingConv2d, self).__init__()

        self.kernel_size = kernel_size
        self.stride = 1
        self.dilation = 1
        self.padding = padding
        self.out_channels = out_channels
        self.in_channels = in_channels

        # Learnable filters
        randn_t = torch.randn(
            self.out_channels,
            self.in_channels,
            self.kernel_size,
            self.kernel_size
        )

        self.weight = torch.nn.Parameter(
            randn_t / np.sqrt(self.out_channels * self.in_channels),
            requires_grad=True
        )

        # Bias shared over the 4 rotations
        self.bias = torch.nn.Parameter(
            torch.zeros(self.out_channels),
            requires_grad=True
        )

    def build_filter(self):

        # Generate 4 rotated versions of each filter
        _filter = torch.stack(
            [rotate(self.weight, r) for r in range(4)],
            dim=1
        )

        # Copy bias for each rotation
        _bias = torch.stack(
            [self.bias for r in range(4)],
            dim=1
        )

        return _filter, _bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        _filter, _bias = self.build_filter()

        assert _bias.shape == (self.out_channels, 4)
        assert _filter.shape == (
            self.out_channels, 4, self.in_channels,
            self.kernel_size, self.kernel_size
        )

        _filter = _filter.reshape(
            self.out_channels * 4,
            self.in_channels,
            self.kernel_size,
            self.kernel_size
        )

        _bias = _bias.reshape(self.out_channels * 4)

        out = torch.conv2d(
            x,
            _filter,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            bias=_bias
        )

        return out.view(
            -1, self.out_channels, 4,
            out.shape[-2], out.shape[-1]
        )


# ============================================================
# GROUP CONVOLUTION
# ============================================================

class GroupConv2d(torch.nn.Module):

    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int, padding: int = 0):

        super(GroupConv2d, self).__init__()

        self.kernel_size = kernel_size
        self.stride = 1
        self.dilation = 1
        self.padding = padding
        self.out_channels = out_channels
        self.in_channels = in_channels

        # Learnable filters
        randn_t = torch.randn(
            self.out_channels,
            self.in_channels,
            4,
            self.kernel_size,
            self.kernel_size
        )

        self.weight = torch.nn.Parameter(
            randn_t / np.sqrt(self.out_channels * self.in_channels),
            requires_grad=True
        )

        # Bias shared over the 4 rotations
        self.bias = torch.nn.Parameter(
            torch.zeros(self.out_channels),
            requires_grad=True
        )

    def build_filter(self):

        # Generate rotated filters with cyclic permutation
        _filter = torch.stack(
            [
                rotate(self.weight, r).roll(r, dims=-3)
                for r in range(4)
            ],
            dim=1
        )

        # Copy bias for each rotation
        _bias = torch.stack(
            [self.bias for r in range(4)],
            dim=1
        )

        return _filter, _bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        _filter, _bias = self.build_filter()

        assert _bias.shape == (self.out_channels, 4)
        assert _filter.shape == (
            self.out_channels, 4, self.in_channels,
            4, self.kernel_size, self.kernel_size
        )

        _filter = _filter.reshape(
            self.out_channels * 4,
            self.in_channels * 4,
            self.kernel_size,
            self.kernel_size
        )

        _bias = _bias.reshape(self.out_channels * 4)

        # Reshape input to use conv2d
        x = x.view(
            x.shape[0],
            self.in_channels * 4,
            x.shape[-2],
            x.shape[-1]
        )

        out = torch.conv2d(
            x,
            _filter,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            bias=_bias
        )

        return out.view(
            -1, self.out_channels, 4,
            out.shape[-2], out.shape[-1]
        )


# ============================================================
# C4 CNN
# ============================================================

class C4CNN(torch.nn.Module):

    def __init__(self, n_classes=10):

        super(C4CNN, self).__init__()

        in_channels = 1
        channels = [8, 16, 32, 64, 128]
        kernel_size = 3

        self.lifting = LiftingConv2d(
            in_channels=in_channels,
            out_channels=channels[0],
            kernel_size=kernel_size,
            padding=1
        )

        self.hidden_layers = torch.nn.ModuleList(
            [
                torch.nn.Sequential(
                    GroupConv2d(
                        in_channels=channels[nc],
                        out_channels=channels[nc+1],
                        kernel_size=kernel_size,
                        padding=1
                    ),
                    torch.nn.MaxPool3d(
                        kernel_size=(1, 3, 3),
                        stride=(1, 2, 2),
                        padding=(0, 1, 1)
                    ),
                    torch.nn.ReLU()
                )
                for nc in range(len(channels[:-1]) - 1)
            ]
        )

        self.output_layer = torch.nn.Sequential(
            GroupConv2d(
                in_channels=channels[-2],
                out_channels=channels[-1],
                kernel_size=kernel_size,
                padding=1
            ),
            torch.nn.MaxPool3d(
                kernel_size=(4, 3, 3),
                stride=(1, 1, 1),
                padding=(0, 0, 0)
            ),
            torch.nn.ReLU()
        )

    def forward(self, x):

        x = self.lifting(x)

        for layer in self.hidden_layers:
            x = layer(x)

        return self.output_layer(x)


# ============================================================
# 1. CREATE NETWORK
# ============================================================

net = C4CNN()
net.eval()

# ============================================================
# 2. VISUALIZATION OF LIFTING FILTERS
# ============================================================

_filter, _bias = net.lifting.build_filter()

print("\nLiftingConv2d:")
print("Learnable weights:", net.lifting.weight.shape)
print("Generated filters:", _filter.shape)

fig, axes = plt.subplots(
    8, 4,
    figsize=(10, 16),
    constrained_layout=True
)

vmax = _filter.abs().max().item()
vmin = -vmax

for i in range(8):
    for r in range(4):

        im = axes[i, r].imshow(
            _filter[i, r, 0].detach().numpy(),
            cmap='RdBu_r',
            vmin=vmin,
            vmax=vmax
        )

        axes[i, r].set_title(
            f'Filter {i}, rotation {r * 90}°',
            fontsize=9,
            pad=5
        )

        axes[i, r].axis('off')

fig.colorbar(
    im,
    ax=axes,
    shrink=0.7,
    label='Weight value'
)

fig.suptitle(
    "LiftingConv2d – rotated filters",
    fontsize=14
)

plt.show()


# ============================================================
# 3. VISUALIZATION OF GROUP CONVOLUTION FILTERS
# ============================================================

_filter, _bias = net.hidden_layers[0][0].build_filter()

print("\nGroupConv2d:")
print("Learnable weights:", net.hidden_layers[0][0].weight.shape)
print("Generated filters:", _filter.shape)

# Select one input and one output channel
out_channel = 0
in_channel = 0

fig, axes = plt.subplots(
    4, 4,
    figsize=(10, 10),
    constrained_layout=True
)

vmax = _filter.abs().max().item()
vmin = -vmax

for r_out in range(4):
    for r_in in range(4):

        im = axes[r_out, r_in].imshow(
            _filter[
                out_channel,
                r_out,
                in_channel,
                r_in
            ].detach().numpy(),
            cmap='RdBu_r',
            vmin=vmin,
            vmax=vmax
        )

        axes[r_out, r_in].set_title(
            f'Out: {r_out * 90}°, In: {r_in * 90}°',
            fontsize=9,
            pad=5
        )

        axes[r_out, r_in].axis('off')

fig.colorbar(
    im,
    ax=axes,
    shrink=0.8,
    label='Weight value'
)

fig.suptitle(
    "GroupConv2d – generated filters",
    fontsize=14
)

plt.show()


# ============================================================
# 4. EQUIVARIANCE TEST – LIFTING CONVOLUTION
# ============================================================

batchsize = 5
S = 33

x = torch.randn(batchsize, 1, S, S)
gx = rotate(x, 1)

with torch.no_grad():

    psi_x = net.lifting(x)
    psi_gx = net.lifting(gx)

    expected_psi_gx = rotate(psi_x, 1).roll(1, dims=-3)

print("\nLiftingConv2d equivariance test:")
print("Output shape:", psi_x.shape)

print(
    "Maximum difference:",
    torch.max(torch.abs(psi_gx - expected_psi_gx)).item()
)


# ============================================================
# 5. EQUIVARIANCE TEST – GROUP CONVOLUTION
# ============================================================

layer = net.hidden_layers[0][0]
layer.eval()

# ------------------------------------------------------------
# TEST 1: GroupConv2d applied to LiftingConv2d output
# ------------------------------------------------------------

with torch.no_grad():

    # Original and rotated inputs
    y = layer(psi_x)
    gy = layer(psi_gx)

    # Expected transformed output
    expected_gy = rotate(y, 1).roll(1, dims=-3)

    difference = torch.abs(gy - expected_gy)

print("TEST 1: GroupConv2d after LiftingConv2d")
print("Output shape:", y.shape)
print("Maximum difference:", difference.max().item())
print("Mean difference:", difference.mean().item())


# ------------------------------------------------------------
# TEST 2: GroupConv2d on independent random input
# ------------------------------------------------------------

in_channels = layer.in_channels

image_path = r"Projekt3\imag_floder\imag_sq.jpg"

image = Image.open(image_path).convert('L')

transform = transforms.ToTensor()
image_tensor = transform(image)

x_test = image_tensor.unsqueeze(0).unsqueeze(2)
x_test = x_test.repeat(1, layer.in_channels, 4, 1, 1)

print("Input shape:", x_test.shape)

# Apply group transformation
gx_test = rotate(x_test, 1).roll(1, dims=-3)

with torch.no_grad():

    # Compute outputs
    y_test = layer(x_test)
    gy_test = layer(gx_test)

    # Expected transformed output
    expected_gy_test = rotate(y_test, 1).roll(1, dims=-3)

    difference_test = torch.abs(gy_test - expected_gy_test)

print("\nTEST 2: GroupConv2d on independent random input")
print("Output shape:", y_test.shape)
print("Maximum difference:", difference_test.max().item())
print("Mean difference:", difference_test.mean().item())


# ------------------------------------------------------------
# VISUALIZATION
# ------------------------------------------------------------

fig, axes = plt.subplots(4, 4, figsize=(12, 12))

# ============================================================
# Row 1: Original input
# ============================================================
for r in range(4):
    axes[0, r].imshow(
        x_test[0, 0, r].detach().numpy(),
        cmap='gray'
    )
    axes[0, r].set_title(f'x_test, orientation {r * 90}°')
    axes[0, r].axis('off')

# ============================================================
# Row 2: Transformed input
# ============================================================
for r in range(4):
    axes[1, r].imshow(
        gx_test[0, 0, r].detach().numpy(),
        cmap='gray'
    )
    axes[1, r].set_title(f'gx_test, orientation {r * 90}°')
    axes[1, r].axis('off')

# ============================================================
# Row 3: Output for original input
# ============================================================
for r in range(4):
    axes[2, r].imshow(
        y_test[0, 0, r].detach().numpy(),
        cmap='jet'
    )
    axes[2, r].set_title(f'y_test, orientation {r * 90}°')
    axes[2, r].axis('off')

# ============================================================
# Row 4: Output for transformed input
# ============================================================
for r in range(4):
    axes[3, r].imshow(
        gy_test[0, 0, r].detach().numpy(),
        cmap='jet'
    )
    axes[3, r].set_title(f'gy_test, orientation {r * 90}°')
    axes[3, r].axis('off')

plt.suptitle("GroupConv2d equivariance test", fontsize=14)
plt.tight_layout()
plt.show()

# ============================================================
# 6. VISUALIZATION OF LIFTING OUTPUT
# ============================================================

fig, axes = plt.subplots(1, 4, figsize=(16, 4))

for i in range(4):

    axes[i].imshow(
        psi_x[0, 0, i].detach().numpy(),
        cmap='jet'
    )

    axes[i].set_title(f'Rotation {i * 90}°')
    axes[i].axis('off')

fig.suptitle(r'$\Psi(x)$')
plt.tight_layout()
plt.show()


fig, axes = plt.subplots(1, 4, figsize=(16, 4))

for i in range(4):

    axes[i].imshow(
        psi_gx[0, 0, i].detach().numpy(),
        cmap='jet'
    )

    axes[i].set_title(f'Rotation {i * 90}°')
    axes[i].axis('off')

fig.suptitle(r'$\Psi(g.x)$')
plt.tight_layout()
plt.show()


# ============================================================
# 7. FULL CNN OUTPUT
# ============================================================

with torch.no_grad():

    y = net(x)
    gy = net(gx)

print("\nFull C4CNN:")
print("Output shape:", y.shape)

print(
    "Maximum difference between outputs:",
    torch.max(torch.abs(y - gy)).item()
)


# ============================================================
# 8. VISUALIZATION OF FULL CNN OUTPUT
# ============================================================

plt.figure(figsize=(6, 5))

plt.imshow(y[0, 33].detach().numpy(), cmap='jet')
plt.title(r'$\Psi(x)$')
plt.colorbar()
plt.show()

plt.figure(figsize=(6, 5))

plt.imshow(gy[0, 33].detach().numpy(), cmap='jet')
plt.title(r'$\Psi(g.x)$')
plt.colorbar()
plt.show()