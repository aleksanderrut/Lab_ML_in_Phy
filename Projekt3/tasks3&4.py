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

# # ============================================================
# # 2. VISUALIZATION OF LIFTING FILTERS
# # ============================================================

# _filter, _bias = net.lifting.build_filter()

# print("\nLiftingConv2d:")
# print("Learnable weights:", net.lifting.weight.shape)
# print("Generated filters:", _filter.shape)

# fig, axes = plt.subplots(
#     8, 4,
#     figsize=(10, 16),
#     constrained_layout=True
# )

# vmax = _filter.abs().max().item()
# vmin = -vmax

# for i in range(8):
#     for r in range(4):

#         im = axes[i, r].imshow(
#             _filter[i, r, 0].detach().numpy(),
#             cmap='RdBu_r',
#             vmin=vmin,
#             vmax=vmax
#         )

#         axes[i, r].set_title(
#             f'Filter {i}, rotation {r * 90}°',
#             fontsize=9,
#             pad=5
#         )

#         axes[i, r].axis('off')

# fig.colorbar(
#     im,
#     ax=axes,
#     shrink=0.7,
#     label='Weight value'
# )

# fig.suptitle(
#     "LiftingConv2d – rotated filters",
#     fontsize=14
# )

# plt.show()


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
            f'RT^{r_out}, In: {r_in * 90}°',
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


# # ============================================================
# # GROUP CONVOLUTION – EQUIVARIANCE TEST
# # ============================================================

# layer = net.hidden_layers[0][0]
# layer.eval()

# # ------------------------------------------------------------
# # 1. Load image and extract 4 different fragments
# # ------------------------------------------------------------

# image_path = r"Projekt3\imag_floder\imag_sq.jpg"

# image = Image.open(image_path).convert('L')
# image_tensor = transforms.ToTensor()(image)

# # Image dimensions
# _, H, W = image_tensor.shape

# # Divide image into 4 different fragments
# h, w = H // 2, W // 2

# fragments = [
#     image_tensor[:, :h, :w],       # Top-left
#     image_tensor[:, :h, w:],       # Top-right
#     image_tensor[:, h:, :w],       # Bottom-left
#     image_tensor[:, h:, w:]        # Bottom-right
# ]

# # Make all fragments have the same size
# fragments = [
#     torch.nn.functional.interpolate(
#         fragment.unsqueeze(0),
#         size=(h, w),
#         mode='bilinear',
#         align_corners=False
#     ).squeeze(0)
#     for fragment in fragments
# ]

# # Stack fragments as orientation channels
# # Shape: (1, 4, h, w)

# x = torch.stack(fragments, dim=1)

# # Add feature-channel dimension
# # Shape: (1, 1, 4, h, w)

# x = x.unsqueeze(1)

# # Repeat over feature channels
# # Shape: (1, layer.in_channels, 4, h, w)

# x = x.repeat(1, layer.in_channels, 1, 1, 1)

# print("Input shape:", x.shape)


# # ------------------------------------------------------------
# # 2. Create transformed input
# # ------------------------------------------------------------

# gx = rotate(x, 1).roll(1, dims=-3)

# print("Transformed input shape:", gx.shape)


# # ------------------------------------------------------------
# # 3. Apply GroupConv2d
# # ------------------------------------------------------------

# with torch.no_grad():

#     # Original input
#     y = layer(x)

#     # Transformed input
#     gy = layer(gx)

#     # Transform original output
#     expected_gy = rotate(y, 1).roll(1, dims=-3)

#     # Difference
#     difference = torch.abs(gy - expected_gy)


# print("\nGroupConv2d equivariance test:")
# print("Input shape:", x.shape)
# print("Output shape:", y.shape)
# print("Maximum difference:", difference.max().item())
# print("Mean difference:", difference.mean().item())


# # ------------------------------------------------------------
# # 4. VISUALIZATION – 5 ROWS x 4 CHANNELS
# # ------------------------------------------------------------

# fig, axes = plt.subplots(
#     5, 4,
#     figsize=(16, 20)
# )

# row_titles = [
#     "Input x",
#     "Transformed input gx",
#     "C(x)",
#     "C(gx)",
#     "gC(x)"
# ]

# data = [x, gx, y, gy, expected_gy]

# for row in range(5):

#     for col in range(4):

#         axes[row, col].imshow(
#             data[row][0, 0, col].detach().cpu().numpy(),
#             cmap='gray' if row < 2 else 'jet'
#         )

#         axes[row, col].set_title(
#             f"Channel {col+1}",
#             fontsize=11,
#             pad=8
#         )

#         axes[row, col].axis('off')

#     axes[row, 0].annotate(
#         row_titles[row],
#         xy=(-0.15, 0.5),
#         xycoords='axes fraction',
#         ha='right',
#         va='center',
#         fontsize=11
#     )

# plt.subplots_adjust(
#     left=0.18,
#     right=0.98,
#     top=0.97,
#     bottom=0.02,
#     hspace=0.35,
#     wspace=0.08
# )

# plt.show()


# # ============================================================
# # LIFTING CONVOLUTION – EQUIVARIANCE TEST
# # FOUR DIFFERENT 5x5 KERNELS
# # ============================================================

# import torch
# import numpy as np
# import matplotlib.pyplot as plt
# from PIL import Image
# from torchvision import transforms

# # ------------------------------------------------------------
# # 1. Load image
# # ------------------------------------------------------------

# image_path = r"Projekt3\imag_floder\imag_sq.jpg"

# image = Image.open(image_path).convert('L')
# image_tensor = transforms.ToTensor()(image)

# x = image_tensor.unsqueeze(0)
# Rx = rotate(x, 1)

# print("Input shape:", x.shape)
# print("Rotated input shape:", Rx.shape)


# # ------------------------------------------------------------
# # 2. Define four different 5x5 kernels
# # ------------------------------------------------------------

# kernels = torch.tensor([

#     # 1. Vertical edges
#     [
#         [-1., -2.,  0.,  2.,  1.],
#         [-2., -4.,  0.,  4.,  2.],
#         [-3., -6.,  0.,  6.,  3.],
#         [-2., -4.,  0.,  4.,  2.],
#         [-1., -2.,  0.,  2.,  1.]
#     ],

#     # 2. Horizontal edges
#     [
#         [-1., -2., -3., -2., -1.],
#         [-2., -4., -6., -4., -2.],
#         [ 0.,  0.,  0.,  0.,  0.],
#         [ 2.,  4.,  6.,  4.,  2.],
#         [ 1.,  2.,  3.,  2.,  1.]
#     ],

#     # 3. Diagonal edges – direction 1
#     [
#         [-5., -4., -3., -2., -1.],
#         [-4., -3., -2., -1.,  0.],
#         [-3., -2.,  0.,  2.,  3.],
#         [-2., -1.,  2.,  3.,  4.],
#         [-1.,  0.,  3.,  4.,  5.]
#     ],

#     # 4. Diagonal edges – opposite direction
#     [
#         [-1.,  0.,  3.,  4.,  5.],
#         [-2., -1.,  2.,  3.,  4.],
#         [-3., -2.,  0.,  2.,  3.],
#         [-4., -3., -2., -1.,  0.],
#         [-5., -4., -3., -2., -1.]
#     ]

# ], dtype=torch.float32)


# # ------------------------------------------------------------
# # 3. Create LiftingConv2d with four filters
# # ------------------------------------------------------------

# layer = LiftingConv2d(
#     in_channels=1,
#     out_channels=4,
#     kernel_size=5,
#     padding=2
# )

# with torch.no_grad():
#     layer.weight.copy_(kernels.unsqueeze(1))
#     layer.bias.zero_()

# layer.eval()


# # ------------------------------------------------------------
# # 4. Apply LiftingConv2d
# # ------------------------------------------------------------

# with torch.no_grad():

#     y = layer(x)
#     Ry = layer(Rx)

#     expected_Ry = rotate(y, 1).roll(1, dims=-3)

#     difference = torch.abs(Ry - expected_Ry)


# print("\nLiftingConv2d equivariance test:")
# print("Output shape:", y.shape)
# print("Maximum difference:", difference.max().item())
# print("Mean difference:", difference.mean().item())


# # ------------------------------------------------------------
# # 5. Display input images
# # ------------------------------------------------------------

# fig, axes = plt.subplots(1, 2, figsize=(9, 4))

# axes[0].imshow(x[0, 0].cpu().numpy(), cmap='gray')
# axes[0].set_title("Original image", pad=12)

# axes[1].imshow(Rx[0, 0].cpu().numpy(), cmap='gray')
# axes[1].set_title("Rotated image (90°)", pad=12)

# for ax in axes:
#     ax.axis('off')

# fig.suptitle("Input images", fontsize=15, y=1.03)
# plt.tight_layout()
# plt.show()


# # ------------------------------------------------------------
# # 6. VISUALIZATION – 3 ROWS x 4 COLUMNS
# # ------------------------------------------------------------

# fig, axes = plt.subplots(3, 4, figsize=(17, 12))

# row_titles = ["Input images", "C(x)", "C(Rx)"]

# # ------------------------------------------------------------
# # Row 1: Input images
# # ------------------------------------------------------------

# axes[0, 0].imshow(x[0, 0].cpu().numpy(), cmap='gray')
# axes[0, 0].set_title("Original image", fontsize=11, pad=10)

# axes[0, 1].imshow(Rx[0, 0].cpu().numpy(), cmap='gray')
# axes[0, 1].set_title("Rotated image", fontsize=11, pad=10)

# axes[0, 2].axis('off')
# axes[0, 3].axis('off')


# # ------------------------------------------------------------
# # Common color scale
# # ------------------------------------------------------------

# all_data = torch.cat([
#     y.flatten(),
#     Ry.flatten()
# ])

# vmax = all_data.abs().max().item()
# vmin = -vmax


# # ------------------------------------------------------------
# # Rows 2 and 3: ALL FOUR ORIENTATIONS
# # ------------------------------------------------------------

# for col in range(4):

#     # C(x) – four orientations of the FIRST filter
#     im1 = axes[1, col].imshow(
#         y[0, 0, col].detach().cpu().numpy(),
#         cmap='jet',
#         vmin=vmin,
#         vmax=vmax
#     )

#     axes[1, col].set_title(
#         f"Orientation {col * 90}°",
#         fontsize=11,
#         pad=10
#     )

#     # C(Rx) – same filter, same four orientations
#     im2 = axes[2, col].imshow(
#         Ry[0, 0, col].detach().cpu().numpy(),
#         cmap='jet',
#         vmin=vmin,
#         vmax=vmax
#     )

#     axes[2, col].set_title(
#         f"Orientation {col * 90}°",
#         fontsize=11,
#         pad=10
#     )


# # ------------------------------------------------------------
# # Row labels
# # ------------------------------------------------------------

# for row, title in enumerate(row_titles):

#     axes[row, 0].annotate(
#         title,
#         xy=(-0.18, 0.5),
#         xycoords='axes fraction',
#         ha='right',
#         va='center',
#         fontsize=12,
#         fontweight='bold'
#     )


# # ------------------------------------------------------------
# # Colorbars
# # ------------------------------------------------------------

# for row in [1, 2]:

#     for col in range(4):

#         fig.colorbar(
#             axes[row, col].images[0],
#             ax=axes[row, col],
#             fraction=0.046,
#             pad=0.04
#         )


# # ------------------------------------------------------------
# # Final layout
# # ------------------------------------------------------------

# for ax in axes.flat:
#     ax.axis('off')

# fig.suptitle(
#     "Lifting Convolution – Rototranslation Equivariance",
#     fontsize=16,
#     y=0.98
# )

# plt.subplots_adjust(
#     left=0.17,
#     right=0.94,
#     top=0.90,
#     bottom=0.04,
#     hspace=0.40,
#     wspace=0.35
# )

# plt.show()