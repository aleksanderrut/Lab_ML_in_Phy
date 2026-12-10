from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

dataset = "train"
i = 900

path = Path(__file__).resolve().parent / "hydrogen_dataset" / f"{dataset}.npz"

data = np.load(path)

X = data["X"]
y = data["y"]
q = data["q"]

image = X[i, 0]
n, l, m, a0, k = q[i]

plt.figure(figsize=(6, 5))
plt.imshow(image, cmap="seismic", origin="lower", extent=[-1, 1, -1, 1], vmin=-1, vmax=1)
plt.colorbar(label=r"$\mathrm{Re}(\psi)$")
plt.title(f"n = {int(n)}, l = {int(l)}, m = {int(m)}\n" f"a0 = {a0:.4f}, rotation = {int(k)*90}°")

plt.xlabel("y")
plt.ylabel("z")
plt.tight_layout()
plt.show()