import numpy as np

from .core import _rff_compute_numba, covariance_numba, _lhsic_batch
from .utils import auto_sigma


def lhsic(x, y, seed=0, k=128, sigma="auto"):
    if k <= 0:
        raise ValueError("k must be positive")

    x = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
    y = np.ascontiguousarray(y, dtype=np.float32).reshape(-1)

    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y must have same length")

    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Inputs contain NaN or Inf values")

    eps = 1e-12

    mx = float(np.mean(x))
    my = float(np.mean(y))

    x_std = float(max(np.std(x), eps))
    y_std = float(max(np.std(y), eps))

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

    n = x.shape[0]

    fx = np.empty((n, k), dtype=np.float32)
    fy = np.empty((n, k), dtype=np.float32)

    _rff_compute_numba(x, w_x, b_x, fx)
    _rff_compute_numba(y, w_y, b_y, fy)

    hsic = covariance_numba(fx, fy) ** 2

    return float(hsic * (1.0 + corr2))


def lhsic_features(X, y, seed=0, k=128, sigma="auto"):
    if k <= 0:
        raise ValueError("k must be positive")

    X = np.ascontiguousarray(X, dtype=np.float32)
    y = np.ascontiguousarray(y, dtype=np.float32).reshape(-1)

    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Inputs contain NaN or Inf values")

    n_samples, n_features = X.shape

    if y.shape[0] != n_samples:
        raise ValueError("X and y must have same number of samples")

    eps = 1e-12

    y_mean = float(np.mean(y))
    y_std = float(max(np.std(y), eps))

    sigma_y = auto_sigma(y) if sigma == "auto" else float(sigma)
    sigma_y = max(sigma_y, 1e-6)

    rng = np.random.default_rng(seed + 999)

    w_y = rng.normal(0.0, 1.0 / sigma_y, size=k).astype(np.float32)
    b_y = rng.uniform(0, 2 * np.pi, size=k).astype(np.float32)

    fy = np.empty((n_samples, k), dtype=np.float32)
    _rff_compute_numba(y, w_y, b_y, fy)

    fy_T = np.ascontiguousarray(fy.T)

    sigmas = np.empty(n_features, dtype=np.float32)

    if sigma == "auto":
        for j in range(n_features):
            col = np.ascontiguousarray(X[:, j])
            s = auto_sigma(col)
            sigmas[j] = max(s, 1e-6)
    else:
        sigmas[:] = float(sigma)

    W = rng.normal(
        0.0, 1.0, size=(n_features, k)
    ).astype(np.float32)
    W /= sigmas[:, None]

    B = rng.uniform(
        0, 2 * np.pi, size=(n_features, k)
    ).astype(np.float32)

    return _lhsic_batch(X, y, fy_T, W, B, y_mean, y_std)
