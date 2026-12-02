"""Harmoniq in numpy: the paper's data, the density matrix, the augmentation channel and PCA denoising."""
import numpy as np


def generate_clean_data(n, seed=42):
    """The paper's signals: 2d random combinations of 12 time-frequency shifted periodic Gaussians."""
    d = 2**n
    pos = np.arange(d)
    s = np.sqrt(d)
    g = np.zeros(d)
    for shift in range(-3, 4):
        g += np.exp(-np.pi * (pos / s + shift * s) ** 2)
    g /= np.linalg.norm(g)
    first = np.array([[1, 1], [1, 2], [2, 2], [2, 1]])
    coords = np.vstack([first, first + [d // 4, d // 4], first + [d - d // 4, d // 16]])
    atoms = [np.exp(2j * np.pi * z * pos / d) * np.roll(g, x) for x, z in coords]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(2 * d):
        c = rng.standard_normal(len(atoms))
        c /= np.linalg.norm(c)
        out.append(sum(ck * a for ck, a in zip(c, atoms)))
    return np.array(out)


def center_normalize(F):
    """Subtract the mean signal, normalise each row. Returns (states, norms before normalising)."""
    F_centered = F - np.mean(F, axis=0)
    norms = np.linalg.norm(F_centered, axis=1)
    return F_centered / norms[:, np.newaxis], norms


def make_batch(n, m, seed, sigma=0.1, data_seed=42):
    """Clean states Q, noisy states Qn and weights p for one batch (same random calls as the hw1 run)."""
    clean = generate_clean_data(n, data_seed)
    rng = np.random.default_rng(seed)
    noisy_all = clean + rng.normal(0, sigma, clean.shape) + 1j * rng.normal(0, sigma, clean.shape)
    idx = rng.choice(len(clean), size=m, replace=False)
    Q, _ = center_normalize(clean[idx])
    Qn, norms = center_normalize(noisy_all[idx])
    return Q, Qn, norms**2 / np.sum(norms**2)


def density_matrix(Qn, p):
    """rho = sum_i p_i |q_i><q_i|, which is the covariance matrix divided by its trace."""
    return sum(p_i * np.outer(q_i, q_i.conj()) for p_i, q_i in zip(p, Qn))


def W(x, z, d):
    """Time-frequency shift X^x Z^z on d = 2^n basis states."""
    omega = np.exp(2j * np.pi / d)
    return np.roll(np.eye(d), x, axis=0) @ np.diag(omega ** (z * np.arange(d)))


def window(radius=1):
    """The paper's Gaussian window on (2r+1) x (2r+1) shifts, width r/2, normalised to sum 1."""
    width = radius / 2
    lam = {(x, z): np.exp(-(x**2 + z**2) / (2 * width**2))
           for x in range(-radius, radius + 1) for z in range(-radius, radius + 1)}
    total = sum(lam.values())
    return {k: v / total for k, v in lam.items()}


def window_radius(n):
    """Window size n for odd n and n-1 for even n, as in the paper."""
    return (n if n % 2 else n - 1) // 2


def augment(rho, lam):
    """P_lambda(rho) = sum lambda(x,z) W rho W^dagger."""
    d = rho.shape[0]
    return sum(w * W(x, z, d) @ rho @ W(x, z, d).conj().T for (x, z), w in lam.items())


def top_eigvecs(rho, K):
    """The K eigenvectors with the largest eigenvalues (eigh sorts ascending)."""
    return np.linalg.eigh((rho + rho.conj().T) / 2)[1][:, -K:]


def denoise(Qn, V):
    """Project every noisy state onto the span of V."""
    P = V @ V.conj().T
    return np.array([P @ q for q in Qn])


def mse(A, B):
    return np.mean(np.sum(np.abs(A - B) ** 2, axis=1))


def harmoniq_mse(rho, Q, Qn, K=3):
    """Denoising error when PCA is done on rho."""
    return mse(Q, denoise(Qn, top_eigvecs(rho, K)))


def angle_deg(A, B, K=3):
    """Largest principal angle between the top-K subspaces of A and B."""
    s = np.linalg.svd(top_eigvecs(B, K).conj().T @ top_eigvecs(A, K), compute_uv=False)
    return np.degrees(np.arccos(np.clip(s.min(), -1, 1)))
