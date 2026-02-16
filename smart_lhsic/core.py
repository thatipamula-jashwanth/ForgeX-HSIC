import numpy as np
from numba import njit, prange


@njit(fastmath=True)
def _rff_compute_numba(x, w, b, out):
    n = x.shape[0]
    k = w.shape[0]
    scale = np.sqrt(2.0 / k)

    for i in range(n):
        xi = x[i]
        for j in range(k):
            out[i, j] = scale * np.cos(xi * w[j] + b[j])


@njit(fastmath=True)
def covariance_numba(fx, fy):
    n, k = fx.shape
    cov = 0.0

    for j in range(k):
        mean_fx = 0.0
        mean_fy = 0.0

        for i in range(n):
            mean_fx += fx[i, j]
            mean_fy += fy[i, j]

        mean_fx /= n
        mean_fy /= n

        c = 0.0
        for i in range(n):
            c += (fx[i, j] - mean_fx) * (fy[i, j] - mean_fy)

        cov += c / n

    return cov / k


@njit(parallel=True, fastmath=True)
def _lhsic_batch(X, y, fy, W, B, y_mean, y_std):
    n_samples, n_features = X.shape
    k = W.shape[1]

    weights = np.zeros(n_features, dtype=np.float32)
    eps = 1e-12

    safe_y_std = y_std if y_std > eps else eps

    for j in prange(n_features):

        # Thread-private buffer
        fx = np.empty((n_samples, k), dtype=np.float32)

        xj = X[:, j]

        # mean
        x_mean = 0.0
        for i in range(n_samples):
            x_mean += xj[i]
        x_mean /= n_samples

        # variance
        var = 0.0
        for i in range(n_samples):
            d = xj[i] - x_mean
            var += d * d

        x_std = np.sqrt(var / n_samples)

        if x_std < eps:
            weights[j] = 0.0
            continue

        # correlation
        cov_xy = 0.0
        for i in range(n_samples):
            cov_xy += (xj[i] - x_mean) * (y[i] - y_mean)

        cov_xy /= n_samples

        corr = cov_xy / (x_std * safe_y_std)
        corr2 = corr * corr

        # RFF
        _rff_compute_numba(xj, W[j], B[j], fx)

        # HSIC
        hsic = covariance_numba(fx, fy)
        hsic2 = hsic * hsic

        weights[j] = hsic2 * (1.0 + corr2)

    return weights
