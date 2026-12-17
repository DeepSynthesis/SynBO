"""Per-objective Yeo-Johnson output transformation with standardization."""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.preprocessing import PowerTransformer, StandardScaler


class OutcomeStandardizer:
    """Apply per-objective Yeo-Johnson power transform + standardization.

    Falls back to linear Z-score standardization when fewer than 6 observations
    are available, or when a column is constant or numerically ill-conditioned.
    """

    def __init__(self, min_samples: int = 6):
        self.min_samples = int(min_samples)
        self._transformers: list[PowerTransformer | StandardScaler | None] = []

    def fit_transform(self, raw_y: np.ndarray) -> np.ndarray:
        arr = np.asarray(raw_y, dtype=np.float64)
        squeeze_1d = arr.ndim == 1
        if squeeze_1d:
            arr = arr[:, None]
        n, m = arr.shape
        out = np.empty((n, m), dtype=np.float64)
        self._transformers = []

        for j in range(m):
            col = arr[:, j : j + 1]
            if np.ptp(col) <= 1e-12:
                scaler = StandardScaler().fit(col)
                out[:, j] = 0.0
                self._transformers.append(scaler)
                continue
            if n < self.min_samples:
                scaler = StandardScaler()
                out[:, j] = scaler.fit_transform(col).ravel()
                self._transformers.append(scaler)
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    pt = PowerTransformer(method="yeo-johnson", standardize=True)
                    z = pt.fit_transform(col).ravel()
                if not np.isfinite(z).all():
                    raise ValueError("Non-finite Yeo-Johnson output")
                out[:, j] = z
                self._transformers.append(pt)
            except Exception:
                scaler = StandardScaler()
                out[:, j] = scaler.fit_transform(col).ravel()
                self._transformers.append(scaler)

        return out[:, 0] if squeeze_1d else out

    def inverse_transform(self, scaled_y: np.ndarray) -> np.ndarray:
        arr = np.asarray(scaled_y, dtype=np.float64)
        squeeze_1d = arr.ndim == 1
        if squeeze_1d:
            arr = arr[:, None]
        out = np.empty_like(arr, dtype=np.float64)
        for j, transformer in enumerate(self._transformers):
            col = arr[:, j : j + 1]
            out[:, j] = transformer.inverse_transform(col).ravel()
        return out[:, 0] if squeeze_1d else out

    def inverse_std(self, scaled_mean: np.ndarray, scaled_std: np.ndarray) -> np.ndarray:
        mean_arr = np.asarray(scaled_mean, dtype=np.float64)
        std_arr = np.asarray(scaled_std, dtype=np.float64)
        squeeze_1d = mean_arr.ndim == 1
        if squeeze_1d:
            mean_arr = mean_arr[:, None]
            std_arr = std_arr[:, None]
        out = np.empty_like(std_arr, dtype=np.float64)
        eps = 1e-4
        for j, transformer in enumerate(self._transformers):
            if isinstance(transformer, StandardScaler):
                out[:, j] = std_arr[:, j] * float(transformer.scale_[0])
            else:
                mu = mean_arr[:, j : j + 1]
                hi = transformer.inverse_transform(mu + eps).ravel()
                lo = transformer.inverse_transform(mu - eps).ravel()
                jac = np.abs((hi - lo) / (2.0 * eps))
                out[:, j] = std_arr[:, j] * jac
        return out[:, 0] if squeeze_1d else out


def standardize_outcomes(raw_y: np.ndarray, *, min_samples: int = 6) -> np.ndarray:
    """Transform objective matrix with per-objective Yeo-Johnson standardization."""
    return OutcomeStandardizer(min_samples=min_samples).fit_transform(raw_y)
