import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from .lhsic import lhsic_features
from .preprocessing import ensure_matrix, ensure_vector, handle_nan


class HSICSelector(BaseEstimator, TransformerMixin):

    def __init__(
        self,
        k_features=None,
        threshold=None,
        percentile=None,
        seed=0,
        k=128,
        sigma="auto",
        nan_strategy="error",
    ):
        self.k_features = k_features
        self.threshold = threshold
        self.percentile = percentile
        self.seed = seed
        self.k = k
        self.sigma = sigma
        self.nan_strategy = nan_strategy

    def fit(self, X, y):
        X = ensure_matrix(X)
        y = ensure_vector(y)

        X = handle_nan(X, self.nan_strategy)

        if np.isnan(y).any():
            raise ValueError("Target y contains NaN values.")

        if X.shape[1] == 0:
            raise ValueError("X contains zero features.")

        self.n_features_in_ = X.shape[1]

        if hasattr(X, "columns"):
            self.feature_names_in_ = np.array(X.columns)

        self.weights_ = lhsic_features(
            X,
            y,
            seed=self.seed,
            k=self.k,
            sigma=self.sigma,
        )

        self.mask_ = self._build_mask(self.weights_)
        self.indices_ = np.flatnonzero(self.mask_)

        if self.indices_.size == 0:
            raise ValueError("No features selected.")

        return self

    def transform(self, X):
        check_is_fitted(self, "mask_")

        X = ensure_matrix(X)
        X = handle_nan(X, self.nan_strategy)

        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                "Feature count mismatch between fit and transform."
            )

        return X[:, self.mask_]

    def fit_transform(self, X, y):
        self.fit(X, y)
        return self.transform(X)

    def _build_mask(self, weights):
        n_features = len(weights)

        modes = sum(
            v is not None
            for v in (
                self.k_features,
                self.threshold,
                self.percentile,
            )
        )

        if modes > 1:
            raise ValueError(
                "Use only one of k_features, threshold or percentile."
            )

        if self.k_features is not None:
            if self.k_features <= 0:
                raise ValueError("k_features must be positive.")

            if self.k_features > n_features:
                raise ValueError("k_features exceeds feature count.")

            idx = np.argpartition(
                weights, -self.k_features
            )[-self.k_features:]

            mask = np.zeros(n_features, dtype=bool)
            mask[idx] = True
            return mask

        if self.threshold is not None:
            return weights >= self.threshold

        if self.percentile is not None:
            if not (0 < self.percentile <= 100):
                raise ValueError("percentile must be in (0, 100].")

            cutoff = np.percentile(weights, 100 - self.percentile)
            return weights >= cutoff

        return np.ones(n_features, dtype=bool)

    def get_support(self):
        check_is_fitted(self, "mask_")
        return self.mask_

    def get_support_indices(self):
        check_is_fitted(self, "mask_")
        return self.indices_
