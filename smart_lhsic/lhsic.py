import numpy as np

from .core import _rff_compute_numba, covariance_numba, _lhsic_batch
from .utils import auto_sigma


def lhsic(x, y, seed=0, k=128, sigma="auto"):
    if k <= 0:
        raise ValueError("k must be positive")

    x = np.ascontiguousarray(x, dtype=np.float32).flatten()
    y = np.ascontiguousarray(y, dtype=np.float32).flatten()

    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y must have same length")

    eps = 1e-12

    mx = float(np.mean(x))
    my = float(np.mean(y))

    x_std = float(np.std(x) + eps)
    y_std = float(np.std(y) + eps)

    cov_xy = float(np.mean((x - mx) * (y - my)))
    corr2 = (cov_xy / (x_std * y_std)) ** 2

    sigma_x = auto_sigma(x) if sigma == "auto" else float(sigma)
    sigma_y = auto_sigma(y) if sigma == "auto" else float(sigma)

    sigma_x = max(sigma_x, 1e-6)
    sigma_y = max(sigma_y, 1e-6)

    rng = np.random.default_rng(seed)

    w_x = rng.normal(0.0, 1.0 / sigma_x, size=k).astype(np.float32)
    b_x = rng.uniform(0, 2 * np.pi, size=k).astype(np.float32)

    w_y = rng.normal(0.0, 1.0 / sigma_y, size=k).astype(np.float32)
    b_y = rng.uniform(0, 2 * np.pi, size=k).astype(np.float32)

    fx = np.empty((len(x), k), dtype=np.float32)
    fy = np.empty((len(y), k), dtype=np.float32)

    _rff_compute_numba(x, w_x, b_x, fx)
    _rff_compute_numba(y, w_y, b_y, fy)

    hsic = covariance_numba(fx, fy) ** 2

    return float(hsic * (1.0 + corr2))


def lhsic_features(X, y, seed=0, k=128, sigma="auto"):
    if k <= 0:
        raise ValueError("k must be positive")

    X = np.ascontiguousarray(X, dtype=np.float32)
    y = np.ascontiguousarray(y, dtype=np.float32).flatten()

    n_samples, n_features = X.shape

    if y.shape[0] != n_samples:
        raise ValueError("X and y must have same number of samples")

    eps = 1e-12

    y_mean = float(np.mean(y))
    y_std = float(np.std(y) + eps)

    sigma_y = auto_sigma(y) if sigma == "auto" else float(sigma)
    sigma_y = max(sigma_y, 1e-6)

    rng = np.random.default_rng(seed + 999)

    w_y = rng.normal(0.0, 1.0 / sigma_y, size=k).astype(np.float32)
    b_y = rng.uniform(0, 2 * np.pi, size=k).astype(np.float32)

    fy = np.empty((n_samples, k), dtype=np.float32)
    _rff_compute_numba(y, w_y, b_y, fy)

    sigmas = np.zeros(n_features, dtype=np.float32)

    if sigma == "auto":
        for j in range(n_features):
            s = auto_sigma(X[:, j])
            sigmas[j] = max(s, 1e-6)
    else:
        sigmas[:] = float(sigma)

    W = np.zeros((n_features, k), dtype=np.float32)
    B = np.zeros((n_features, k), dtype=np.float32)

    for j in range(n_features):
        W[j] = rng.normal(0.0, 1.0 / sigmas[j], size=k)
        B[j] = rng.uniform(0, 2 * np.pi, size=k)

    return _lhsic_batch(X, y, fy, W, B, y_mean, y_std)
