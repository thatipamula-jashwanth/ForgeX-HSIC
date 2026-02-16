import numpy as np


def to_float32_array(X):
    try:
        from scipy import sparse
        if sparse.issparse(X):
            X = X.toarray()
    except Exception:
        pass

    if hasattr(X, "values"):
        X = X.values

    X = np.asarray(X)

    if not np.issubdtype(X.dtype, np.number):
        raise ValueError("Input must be numeric.")

    X = X.astype(np.float32, copy=False)
    return np.ascontiguousarray(X)


def ensure_vector(x):
    x = to_float32_array(x)

    if x.ndim == 2 and x.shape[1] == 1:
        x = x.reshape(-1)
    elif x.ndim != 1:
        raise ValueError("Vector input must be 1D or column vector.")

    return x


def ensure_matrix(X):
    X = to_float32_array(X)

    if X.ndim == 1:
        X = X.reshape(-1, 1)

    if X.ndim != 2:
        raise ValueError("Input must be 2D.")

    return X


def handle_nan(X, strategy="error"):
    if np.isinf(X).any():
        raise ValueError("Input contains infinite values.")

    if not np.isnan(X).any():
        return X

    if strategy == "error":
        raise ValueError("NaN values detected.")

    if strategy == "zero":
        return np.nan_to_num(X, nan=0.0)

    if strategy == "mean":
        col_mean = np.nanmean(X, axis=0)

        if np.isnan(col_mean).any():
            raise ValueError(
                "Column contains only NaNs; cannot compute mean."
            )

        X = X.copy()
        inds = np.where(np.isnan(X))
        X[inds] = col_mean[inds[1]]
        return X

    raise ValueError("Unknown NaN strategy.")
