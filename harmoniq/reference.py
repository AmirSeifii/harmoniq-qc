"""Harmoniq in plain numpy: plain PCA against PCA of the augmented density matrix (the hw1 batches)."""
import numpy as np
from core import make_batch, density_matrix, window, augment, mse, harmoniq_mse

n, K = 4, 3
BATCHES = [("m4_a", 4, 101), ("m4_b", 4, 102), ("m8_a", 8, 201), ("m8_b", 8, 202)]
lam = window(1)

for name, m, seed in BATCHES:
    Q, Qn, p = make_batch(n, m, seed)
    rho = density_matrix(Qn, p)
    print(f"{name}: rank(rho)={np.linalg.matrix_rank(rho)}  noisy={mse(Q, Qn):.4f}  "
          f"pca={harmoniq_mse(rho, Q, Qn, K):.4f}  harmoniq={harmoniq_mse(augment(rho, lam), Q, Qn, K):.4f}")
