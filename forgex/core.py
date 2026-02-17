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
def _rff_column_compute(x, wj, bj, scale, out_col):
    n = x.shape[0]
    for i in range(n):
        out_col[i] = scale * np.cos(x[i] * wj + bj)


@njit(fastmath=True)
def covariance_columnwise_numba(
    fy_T,
    fy_means,
    x,
    w_row,
    b_row,
    scale,
    fx_col,
):
    k, n = fy_T.shape
    cov_total = 0.0

    for j in range(k):

        _rff_column_compute(x, w_row[j], b_row[j], scale, fx_col)

        mean_fx = 0.0
        for i in range(n):
            mean_fx += fx_col[i]
        mean_fx /= n

        mean_fy = fy_means[j]
        fy_col = fy_T[j]

        c = 0.0
        for i in range(n):
            c += (fx_col[i] - mean_fx) * (fy_col[i] - mean_fy)

        cov_total += c / n

    return cov_total / k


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
def _lhsic_batch(X, y, fy_T, W, B, y_mean, y_std):

    n_samples, n_features = X.shape
    k = W.shape[1]

    weights = np.zeros(n_features, dtype=np.float32)

    eps = 1e-12
    safe_y_std = y_std if y_std > eps else eps

    y_centered = np.empty(n_samples, dtype=np.float32)
    for i in range(n_samples):
        y_centered[i] = y[i] - y_mean

    fy_means = np.zeros(k, dtype=np.float32)
    for j in range(k):
        s = 0.0
        col = fy_T[j]
        for i in range(n_samples):
            s += col[i]
        fy_means[j] = s / n_samples

    scale = np.sqrt(2.0 / k)

    for j in prange(n_features):

        xj = X[:, j]

        fx_col = np.empty(n_samples, dtype=np.float32)

        mean = 0.0
        m2 = 0.0
        count = 0.0

        for i in range(n_samples):
            count += 1.0
            delta = xj[i] - mean
            mean += delta / count
            delta2 = xj[i] - mean
            m2 += delta * delta2

        var = m2 / n_samples
        x_std = np.sqrt(var)

        if x_std < eps:
            weights[j] = 0.0
            continue

        cov_xy = 0.0
        for i in range(n_samples):
            cov_xy += (xj[i] - mean) * y_centered[i]

        cov_xy /= n_samples

        corr = cov_xy / (x_std * safe_y_std)
        corr2 = corr * corr

        hsic = covariance_columnwise_numba(
            fy_T,
            fy_means,
            xj,
            W[j],
            B[j],
            scale,
            fx_col,
        )

        hsic2 = hsic * hsic

        weights[j] = hsic2 * (1.0 + corr2)

    return weights
