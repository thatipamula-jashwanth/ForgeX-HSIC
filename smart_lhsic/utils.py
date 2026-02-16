import numpy as np


def auto_sigma(x):
    x = np.asarray(x, dtype=np.float32).reshape(-1)

    if x.size == 0:
        raise ValueError("auto_sigma received empty input.")

    if not np.isfinite(x).all():
        raise ValueError("Input contains non-finite values.")

    med = np.median(x)
    diffs = np.abs(x - med)

    mad = np.median(diffs)
    sigma = 1.4826 * mad

    return float(max(sigma, 1e-6))
