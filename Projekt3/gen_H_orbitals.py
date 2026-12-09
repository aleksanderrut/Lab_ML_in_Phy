import argparse
from pathlib import Path
import numpy as np
from scipy.special import factorial, assoc_laguerre
from scipy.special import sph_harm_y

def spherical_harmonic(l, m, theta, phi):
    return sph_harm_y(l, m, theta, phi)

# Prametry
N_CLASSES = 3
N_TRAIN = 1000
N_VAL = 500
N_TEST = 500
A0_MIN = 0.02
A0_MAX = 0.10

# Otbitale z notebooka
def hydrogen_wavefunction(n, l, m, r, theta, phi, a0=1.0):
    rho = r * 2 / n / a0
    term1 = np.sqrt((2 / n / a0)**3 * factorial(n - l - 1)/ factorial(n + l) / n / 2)
    term2 = rho**l
    term3 = np.exp(-rho / 2)
    term4 = assoc_laguerre(rho, n - l - 1, 2 * l + 1)
    R_nl = term1 * term2 * term3 * term4

    Y_lm = spherical_harmonic(l, m, theta, phi)
    return R_nl * Y_lm

# Generowanie siatki dla obrazów
def make_grid(image_size):
    ys = np.linspace(-1., 1., num=image_size)
    yg, zg = np.meshgrid(ys, ys)

    r = np.sqrt(yg**2 + zg**2)
    theta = np.arctan2(yg, zg)
    phi = np.zeros_like(theta)

    return r, theta, phi

# GGnerowanie zbioru danych
def generate_dataset(n_images, grid, rng):
    r, theta, phi = grid
    # Balanced classes: counts differ by at most one image.
    labels = np.tile(np.arange(N_CLASSES), (n_images + 2) // 3)[:n_images]
    rng.shuffle(labels)

    images = np.empty((n_images, 1, *r.shape), dtype=np.float32)
    # Columns: n, l, m, a0, number of 90-degree rotations.
    quantum_numbers = np.empty((n_images, 5), dtype=np.float64)

    for i, label in enumerate(labels):
        n = int(label) + 2
        l = int(rng.integers(0, n))
        m = int(rng.integers(-l, l + 1))
        rand_a = rng.uniform(A0_MIN, A0_MAX)
        rand_k = int(rng.integers(0, 4))

        psi = hydrogen_wavefunction(n, l, m, r, theta, phi, rand_a)
        # Same real-part, rotation and normalization as in the notebook.
        image = np.real(psi)
        image = np.rot90(image, k=rand_k).copy()
        image /= np.max(np.abs(image)) + 1e-8

        images[i, 0] = image
        quantum_numbers[i] = [n, l, m, rand_a, rand_k]

    return images, labels.astype(np.int64), quantum_numbers

# =============================================================================
def main():
    image_size = 201
    seed = 67
    output_dir = Path(__file__).resolve().parent / "hydrogen_dataset"
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    grid = make_grid(image_size)
    splits = [("train", N_TRAIN), ("val", N_VAL), ("test", N_TEST)]

    for name, size in splits:
        X, y, q = generate_dataset(size, grid, rng)
        filename = output_dir / f"{name}.npz"
        np.savez_compressed(filename, X=X, y=y, q=q, seed=seed, image_size=image_size)
        print(f"Saved: {filename}")

if __name__ == "__main__":
    main()