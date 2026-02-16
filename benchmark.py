import time
import warnings
import numpy as np
import pandas as pd
import psutil
import os

from sklearn.feature_selection import f_regression, mutual_info_regression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMRegressor

from smart_lhsic.lhsic import lhsic_features

warnings.filterwarnings("ignore")

TOP_K = 100
RANDOM_STATE = 42
SCALES = [50_000, 100_000]


def memory_usage_mb():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024


def make_synthetic_regression(
    n_samples,
    n_features=200,
    linear_features=20,
    nonlinear_features=20,
    interaction_pairs=10,
    noise_level=0.5,
    random_state=42,
):
    rng = np.random.default_rng(random_state)

    X = rng.normal(size=(n_samples, n_features)).astype(np.float32)
    y = np.zeros(n_samples, dtype=np.float32)

    lin_idx = rng.choice(n_features, linear_features, replace=False)
    weights = rng.uniform(1, 3, size=linear_features)

    for i, w in zip(lin_idx, weights):
        y += w * X[:, i]

    nonlin_idx = rng.choice(
        n_features, nonlinear_features, replace=False
    )

    for i in nonlin_idx:
        y += 2.0 * np.sin(X[:, i])
        y += 0.5 * X[:, i] ** 2

    for _ in range(interaction_pairs):
        a, b = rng.choice(n_features, 2, replace=False)
        y += 1.5 * X[:, a] * X[:, b]

    for _ in range(10):
        src, dst = rng.choice(n_features, 2, replace=False)
        X[:, dst] = X[:, src] + 0.1 * rng.normal(size=n_samples)

    y += noise_level * rng.normal(size=n_samples)

    return X.astype(np.float32), y.astype(np.float32)


def run_scale_benchmark(X_full, y_full, n_samples):

    results = {"samples": n_samples}

    mem_before = memory_usage_mb()

    if n_samples <= len(X_full):
        idx = np.random.choice(len(X_full), n_samples, replace=False)
    else:
        idx = np.random.choice(len(X_full), n_samples, replace=True)

    X = X_full[idx]
    y = y_full[idx]

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_te = scaler.transform(X_te)

    # -------- Baseline model --------
    t0 = time.time()
    clf = LGBMRegressor(random_state=RANDOM_STATE, verbose=-1)
    clf.fit(X_tr, y_tr)
    preds = clf.predict(X_te)

    results["baseline_rmse"] = np.sqrt(
        mean_squared_error(y_te, preds)
    )
    results["time_model"] = time.time() - t0

    # -------- Pearson --------
    t0 = time.time()

    y_centered = y_tr - y_tr.mean()
    X_centered = X_tr - X_tr.mean(axis=0)

    corr = np.abs(
        (X_centered.T @ y_centered)
        / (
            np.sqrt((X_centered**2).sum(axis=0))
            * np.sqrt((y_centered**2).sum())
        )
    )

    r_corr = np.argsort(np.nan_to_num(corr))[::-1]
    results["time_pearson"] = time.time() - t0

    # -------- ANOVA --------
    t0 = time.time()

    f_vals, _ = f_regression(X_tr, y_tr)
    r_f = np.argsort(np.nan_to_num(f_vals))[::-1]

    results["time_anova"] = time.time() - t0

    # -------- Mutual Info --------
    t0 = time.time()

    mi = mutual_info_regression(
        X_tr, y_tr, random_state=RANDOM_STATE
    )
    r_mi = np.argsort(np.nan_to_num(mi))[::-1]

    results["time_mi"] = time.time() - t0

    # -------- HSIC --------
    t0 = time.time()

    lhsic_scores = lhsic_features(X_tr, y_tr)
    r_lhsic = np.argsort(np.nan_to_num(lhsic_scores))[::-1]

    results["time_lhsic"] = time.time() - t0

    # -------- Evaluation --------
    def evaluate(indices):
        clf = LGBMRegressor(random_state=RANDOM_STATE, verbose=-1)
        clf.fit(X_tr[:, indices], y_tr)
        preds = clf.predict(X_te[:, indices])
        return np.sqrt(mean_squared_error(y_te, preds))

    results["pearson_rmse"] = evaluate(r_corr[:TOP_K])
    results["anova_rmse"] = evaluate(r_f[:TOP_K])
    results["mi_rmse"] = evaluate(r_mi[:TOP_K])
    results["lhsic_rmse"] = evaluate(r_lhsic[:TOP_K])

    mem_after = memory_usage_mb()
    results["memory_mb"] = mem_after - mem_before

    return results


print("Generating synthetic dataset (500k samples)...")

X_full, y_full = make_synthetic_regression(500_000)

all_results = []

for n in SCALES:
    print(f"\nRunning scaling test: {n} samples")

    try:
        res = run_scale_benchmark(X_full, y_full, n)
        all_results.append(res)
    except Exception as e:
        print("Skipped scale:", e)

df = pd.DataFrame(all_results)

print("\nScaling Benchmark Results:")
print(df)
