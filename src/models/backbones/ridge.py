from __future__ import annotations

from pathlib import Path

import numpy as np


def make_tabular_features(x: np.ndarray, mask: np.ndarray, time_delta: np.ndarray | None = None) -> np.ndarray:
    xm = x * mask
    denom = mask.sum(axis=1).clip(min=1.0)
    last = np.zeros((x.shape[0], x.shape[2]), dtype=x.dtype)
    for t in range(x.shape[1]):
        valid = mask[:, t] > 0
        last = np.where(valid, x[:, t], last)
    mean = xm.sum(axis=1) / denom
    delta = last - x[:, 0]
    missing = 1.0 - mask.mean(axis=1)
    slope = delta / max(x.shape[1] - 1, 1)
    parts = [x.reshape(x.shape[0], -1), last, mean, slope, delta, missing]
    if time_delta is not None:
        parts.extend([time_delta.mean(axis=1), time_delta[:, -1]])
    return np.concatenate(parts, axis=1)


class RidgeWrapper:
    model_name = "ridge"

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.model = None

    def fit(self, features: np.ndarray, y: np.ndarray):
        from sklearn.linear_model import Ridge

        self.model = Ridge(alpha=self.alpha)
        self.model.fit(features, y)
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("RidgeWrapper.predict called before fit")
        return self.model.predict(features)

    def save(self, path: str | Path) -> None:
        import joblib

        joblib.dump(self.model, path)

